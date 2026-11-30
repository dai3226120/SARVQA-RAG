import os
import sys

# 路径注入必须早于任何项目内 import：utils/tools/rag/model 都在项目根目录，
# 而 streamlit run / python agent/mainagent_internVL_wof.py 都只会把 agent 目录放进 sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)  # 项目根目录（agent 的父目录）
for p in (current_dir, root_dir):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import base64
# 导入LangChain 相关模块
from langchain.agents import create_agent
from deepagents import create_deep_agent
from langchain_community.chat_models import ChatTongyi
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage
# 导入项目内的模块
from model.factory import chat_model, embed_model, huggingface_embed_model, step1_agent_model, internvl2_8b_model, internvl3_5_8b_model
from utils.prompt_loader import load_system_prompts
from tools.agent_tools import rag_knowledge_context,get_weather,get_user_location, get_user_id, rag_rscsv, to_openai_tools, rag_rscsv_service
from tools.middleware import monitor_tool,log_before_model,report_prompt_switch
from utils.logger_handler import logger
from utils.request_state import ThreadLocalRequestState
from agent.rag_switches import limit_qa, mask_locations, strip_answers

class MainAgent(ThreadLocalRequestState):
    def __init__(self, model=None, vision_model=None, tools=None):
        """两步式 agent：agent 收集 RAG 信息（文本）→ vision_model 多模态回答

        wof 变体（without system prompt）：与 mainagent_internVL 完全一致，
        唯一区别是第二步 InternVL 视觉轮不发送 SystemMessage。

        Args:
            model: 收集 RAG 的 agent 模型（None 时默认 step1_agent_model；2026-09-28 起为 qwen3.8-27B）
            vision_model: 最终视觉回答模型（None 时默认 internvl3_5_8b_model）
        """
        self._init_request_state()   # per-request 状态放线程局部（并发复用同一实例）
        # 阶段0 知识库检索（rag_knowledge_context，不做 LLM 总结）+ 隶属度切片检索（rag_rscsv）
        self.tools = tools if tools is not None else [rag_knowledge_context, rag_rscsv]

        self.agent = create_agent(
            model=model if model is not None else step1_agent_model,
            tools=self.tools,
            system_prompt=load_system_prompts(),
            middleware=[log_before_model, monitor_tool]
        )

        # 2. internvl 作为多模态视觉最终回答模型
        self.vision_model = vision_model if vision_model is not None else internvl3_5_8b_model

    def _build_agent_messages(self, query: str, history=None) -> list:
        """构造 agent（文本）输入消息：历史文本 + 当前问题"""
        messages = []
        for h in history or []:
            content = h.get("content", "")
            if h.get("role") == "user":
                messages.append(HumanMessage(content=content))
            else:
                messages.append(AIMessage(content=content))
        messages.append(HumanMessage(content=query))
        return messages

    def get_last_trace(self):
        """获取最后一次 RAG 检索的过程记录（RetrievalTrace 或 None）"""
        return rag_rscsv_service.get_last_trace()

    # 多模态输入版本
    _RAG_MARKER = "\n\n以下是检索到的相关背景信息：\n"

    def _stream_vision_with_fallback(self, vision_messages):
        """视觉调用：上下文超限（400 maximum context length）时砍半检索背景重试。

        2026-10-09 加：InternVL3.5 端点 max_model_len=8192，个别行的检索背景令请求
        超限，旧实现直接写"视觉模型出错"占位行（判题计错）。现对超长行优雅降级——
        按检索背景标记切开 user 文本，背景逐次减半（1/2 → 1/4 → 全撤），最多重试 3 次；
        正常行第一次即成功，与旧行为完全一致。
        """
        def shrink(factor):
            msgs = []
            for m in vision_messages:
                if isinstance(m, HumanMessage) and isinstance(m.content, list):
                    parts = []
                    for item in m.content:
                        if (isinstance(item, dict) and item.get("type") == "text"
                                and self._RAG_MARKER in item.get("text", "")):
                            head, _, tail = item["text"].partition(self._RAG_MARKER)
                            keep = tail[: max(1, int(len(tail) * factor))] if factor > 0 else ""
                            parts.append({**item, "text": head + (self._RAG_MARKER + keep if keep else "")})
                        else:
                            parts.append(item)
                    msgs.append(HumanMessage(content=parts))
                else:
                    msgs.append(m)
            return msgs

        attempts = [vision_messages] + [shrink(f) for f in (0.5, 0.25, 0.0)]
        for idx, msgs in enumerate(attempts):
            started = False
            try:
                for chunk in self.vision_model.stream(msgs):
                    started = True
                    yield chunk
                return
            except Exception as e:
                s = str(e).lower()
                if started or idx == len(attempts) - 1 \
                        or ("context length" not in s and "maximum context" not in s):
                    raise

    def execute_stream(self, query: str, image_file=None, history=None):
        # 准备最终视觉模型要用的多模态内容（包含图片）
        multi_modal_content = [{"type": "text", "text": query}]
        if image_file is not None:
            try:
                if hasattr(image_file, "seek"):
                    image_file.seek(0)
                image_bytes = image_file.read()
                image_type = getattr(image_file, "type", "image/jpeg") or "image/jpeg"
                base64_image = base64.b64encode(image_bytes).decode("utf-8")
                multi_modal_content.append(
                    {"type": "image_url", "image_url": {"url": f"data:{image_type};base64,{base64_image}"}}
                )
            except Exception as e:
                logger.error(f"[MainAgent] 读取图像数据失败: {e}", exc_info=True)
                yield "无法读取上传图像，请重试。"
                return

        # ----- 第一步：用 doubao-1-5-lite agent 收集 RAG 信息（仅文本） -----
        try:
            # agent 只收文本，避免浪费视觉推理
            agent_input = {"messages": self._build_agent_messages(query, history)}
            # 使用 invoke 获取完整消息历史
            # 2026-10-12 护栏（从 mainagent_vlm 移植）：病理行会陷入无限工具循环（消息数 +2/轮），
            # cell 永不完成并持续烧 qwen38——recursion_limit=1000 只终止真正的无限循环
            # （该行以 GraphRecursionError 计失败行，cell 得以完成）。
            result = self.agent.invoke(agent_input, config={"recursion_limit": 1000})
            messages = result["messages"]
        except Exception as e:
            logger.error(f"[MainAgent] Agent 调用失败: {e}", exc_info=True)
            yield f"执行出错：{str(e)}"
            return

        # 提取所有工具返回的文本
        rag_parts = []
        for msg in messages:
            if isinstance(msg, ToolMessage):
                content = msg.content
                if isinstance(content, list):
                    # 有些工具可能返回分段内容，统一转为字符串
                    text = " ".join(str(part) for part in content)
                else:
                    text = str(content)
                # 剥离 rag_rscsv 内置的 [RAG Retrieval Reference] 知识库段（与独立知识库工具输出重复），只留切片主体
                if text.startswith("[RAG Retrieval Reference]"):
                    marker = "\n\n==============================\n\n"
                    text = text.split(marker, 1)[1] if marker in text else text
                rag_parts.append(text)
        rag_context = "\n\n".join(rag_parts)

        # 2026-10-12 三开关（装配层：视觉模型只看到这层文本，与 mainagent_vlm._collect_rag 同层）
        if rag_context:
            if os.environ.get("RAG_MASK_LOCATIONS") == "1":
                rag_context = mask_locations(rag_context)
            if os.environ.get("RAG_Q_ONLY") == "1":
                rag_context = strip_answers(rag_context)
            if os.environ.get("RAG_SKIP_SLICE") == "1":
                rag_context = limit_qa(rag_context, 0)

        # 保存到实例属性供 get_rag_output() 使用
        self._last_rag_context = rag_context

        # ----- 第二步：用 internvl 多模态模型生成最终答案 -----
        # wof 变体：system prompt 为空 → 不发送 SystemMessage，
        # InternVL 只收到图片 + 问题 + 检索背景（对照 mainagent_internVL 的 system 效果）
        system_text = ""

        # 检索背景注入 user 消息末尾（模型对末尾指令遵循度更高），而不是塞进 system
        if rag_context:
            query_text = f"{query}\n\n以下是检索到的相关背景信息：\n{rag_context}"
        else:
            query_text = query

        vision_messages = [
            HumanMessage(content=[{"type": "text", "text": query_text}, *multi_modal_content[1:]])
        ]
        if system_text:
            vision_messages.insert(0, SystemMessage(content=system_text))

        try:
            for chunk in self._stream_vision_with_fallback(vision_messages):
                # 处理不同chunk的content类型
                if hasattr(chunk, "content") and chunk.content:
                    if isinstance(chunk.content, str):
                        yield chunk.content
                    elif isinstance(chunk.content, list):
                        # 极少数模型可能返回list，按文本拼接
                        yield "".join([item.get("text", "") for item in chunk.content if isinstance(item, dict)])
        except Exception as e:
            logger.error(f"[MainAgent] 视觉模型生成失败: {e}", exc_info=True)
            yield f"视觉模型出错：{str(e)}"

    def get_tool_hit_stats(self):
        """获取工具调用命中率统计，返回隶属度命中率"""
        from rag.services.membership_service import MembershipHybridService
        stats = MembershipHybridService.get_membership_stats_static()
        return {"rag_rscsv": stats["hit_rate"]}

    def get_rag_output(self) -> str:
        """获取最后一次 RAG 工具调用的累积输出文本"""
        # internVL 变体在 execute_stream 内部生成 rag_context，
        # 通过 _last_rag_context 属性暴露即可
        return getattr(self, '_last_rag_context', '')

if __name__=="__main__":
    agent = MainAgent()

    # 匹配隶属度库
    # image_path = "C:\\dataset\\SAR-TEXT\\SAR-TEXT-data\\Image\\SEN12\\ROIs1158_spring_s1_10_p124.png"
    image_path = "C:\\dataset\\SAR-TEXT\\SAR-TEXT-data\\Image\\QXSLAB_SAROPT\\7756.png"
    # image_path = ""
    # query = "What is the scale of human development relative to the natural landscape?"
    query = "Is there evidence of water bodies, like ponds or streams, in this landscape?"
    image_file = None

    try:
        # 尝试打开图片
        if image_path:
            image_file = open(image_path, "rb")

        for chunk in agent.execute_stream(query, image_file=image_file):
            print(chunk, end="", flush=True)

    except FileNotFoundError:
        print(f"⚠️ 告警：图片文件 {image_path} 不存在，将仅使用文本进行查询...\n")
        try:
            for chunk in agent.execute_stream(query, image_file=None):
                print(chunk, end="", flush=True)
        except Exception as e:
             print(f"\n纯文本模式执行出错：{e}")

    except Exception as e:
        print(f"\n执行出错：{e}")

    finally:
        # 如果文件被成功打开过，确保关闭它
        if image_file and not getattr(image_file, "closed", True):
            image_file.close()
        print()  # 结束后换行

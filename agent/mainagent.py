import os
import sys

# 路径注入必须早于任何项目内 import：utils/tools/rag/model 都在项目根目录，
# 而 streamlit run / python agent/mainagent.py 都只会把 agent 目录放进 sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)  # 项目根目录（agent 的父目录）
for p in (current_dir, root_dir):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import base64
import re
# 导入LangChain 相关模块
from langchain.agents import create_agent
from deepagents import create_deep_agent
from langchain_community.chat_models import ChatTongyi
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
# 导入项目内的模块
from model.factory import chat_model, embed_model, huggingface_embed_model, doubao_seed_20_mini_model, internvl2_8b_model, internvl3_5_8b_model
from utils.prompt_loader import load_system_prompts_wof
from tools.agent_tools import rag_knowledge_context,get_weather,get_user_location, get_user_id, rag_rscsv, to_openai_tools, rag_rscsv_service
from tools.middleware import monitor_tool,log_before_model,report_prompt_switch,calculate_hit_rate
from utils.logger_handler import logger
from utils.request_state import ThreadLocalRequestState

# ============ 2026-10-12 注入三开关（共享实现在 agent/rag_switches.py）============
# doubao 族=单轮 ReAct：答案模型带图直接在循环里读工具原文 → 唯一有效过滤层是**工具返回时**
# （2026-10-12 Where-100 实测：装配层两臂 18%/22% 无效；工具层 mask 19%→30%、skip 19%→40%）
from agent.rag_switches import (
    limit_qa as _limit_qa,
    mask_locations as _mask_locations,
    strip_answers as _strip_answers,
    wrap_tools_with_switches,
)

class MainAgent(ThreadLocalRequestState):
    def __init__(self, model=None, tools=None):
        """Args:
            model: 聊天模型实例（None 时用默认 doubao_seed_20_mini_model）
            tools: 工具列表（None 时用默认 [rag_knowledge_context, rag_rscsv]，知识库+隶属度混合）
        """
        self._init_request_state()   # per-request 状态放线程局部（并发复用同一实例）
        self.tools = tools if tools is not None else [rag_knowledge_context, rag_rscsv]
        # 2026-10-12：三开关在**工具层**生效（legacy 单轮 ReAct 的唯一有效过滤层）；
        # 仅在任一开关开启时包装，默认零改变。只包切片工具（rag_rscsv*），知识库工具不动。
        self.tools = wrap_tools_with_switches(self.tools)
        self.model = model
        self.rag_output = ""  # 累积 RAG 工具输出文本
        self.last_slice_ids = []

        self.agent = create_agent(
            model=self.model if self.model is not None else doubao_seed_20_mini_model,
            tools=self.tools,
            system_prompt=load_system_prompts_wof(),  # 2026-10-12 用户拍板：G1 口径改用 wof 版系统（去掉刚性文体约束第4条整条；实测 48/49→59，p=0.035）
            middleware=[log_before_model, monitor_tool]
        )

    def rebuild_agent(self, model):
        """切换模型：只重建 agent 图，Chroma 存储不重建（省时）"""
        self.model = model
        self.agent = create_agent(
            model=model,
            tools=self.tools,
            system_prompt=load_system_prompts_wof(),  # 2026-10-12 用户拍板：G1 口径改用 wof 版系统（去掉刚性文体约束第4条整条；实测 48/49→59，p=0.035）
            middleware=[log_before_model, monitor_tool]
        )

    def _build_messages(self, query: str, image_file=None, history=None) -> list:
        """构造输入消息：历史文本（纯文本）+ 最新一轮（含可选图片）"""
        messages = []
        for h in history or []:
            content = h.get("content", "")
            if h.get("role") == "user":
                messages.append(HumanMessage(content=content))
            else:
                messages.append(AIMessage(content=content))

        content = [{"type": "text", "text": query}]
        if image_file is not None:
            try:
                if hasattr(image_file, "seek"):
                    image_file.seek(0)
                image_bytes = image_file.read()
                image_type = getattr(image_file, "type", "image/jpeg") or "image/jpeg"
                base64_image = base64.b64encode(image_bytes).decode("utf-8")
                content.append(
                    {"type": "image_url", "image_url": {"url": f"data:{image_type};base64,{base64_image}"}}
                )
            except Exception as e:
                logger.error(f"[MainAgent] 读取图像数据失败: {e}", exc_info=True)
                raise ValueError("无法读取上传图像，请重试。")
        messages.append(HumanMessage(content=content))
        return messages

    def get_last_trace(self):
        """获取最后一次 RAG 检索的过程记录（RetrievalTrace 或 None）"""
        return rag_rscsv_service.get_last_trace()

    # 多模态输入版本
    def execute_stream(self, query: str, image_file=None, history=None):
        """流式执行 agent 问答

        Args:
            query: 本轮问题
            image_file: 当前图片（file-like，可带 .type 属性）
            history: 之前轮次 [{"role": "user"|"assistant", "content": str}, ...]
        """
        try:
            input_dict = {"messages": self._build_messages(query, image_file, history)}
        except ValueError as e:
            yield str(e)
            return
        yielded_ai_text_len = 0
        self.rag_output = ""  # 重置 RAG 输出
        rag_parts = []

        try:
            for chunk in self.agent.stream(input_dict, stream_mode="values"):
                if "messages" not in chunk or not chunk["messages"]:
                    continue
                
                messages = chunk["messages"]
                last_msg = messages[-1]

                # 调试日志
                print(f"\n[DEBUG] Message type: {last_msg.type}", file=sys.stderr)
                if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                    print(f"[DEBUG] Tool calls: {last_msg.tool_calls}", file=sys.stderr)
                if hasattr(last_msg, "name") and last_msg.name:
                    print(f"[DEBUG] Tool response: {last_msg.name}", file=sys.stderr)

                # 从工具返回消息中提取切片ID（检索工具输出含 SLICE_IDS 标记时生效）
                if last_msg.type == "tool" and hasattr(last_msg, "content"):
                    tool_content = last_msg.content if isinstance(last_msg.content, str) else str(last_msg.content)
                    match = re.search(r'<!-- SLICE_IDS: (.*?) -->', tool_content)
                    if match:
                        ids_str = match.group(1).strip()
                        if ids_str:
                            self.last_slice_ids = ids_str.split(',')
                            print(f"[DEBUG] Extracted slice_ids: {self.last_slice_ids}", file=sys.stderr)

                # 捕获 RAG 工具输出
                if last_msg.type == "tool" and hasattr(last_msg, "content"):
                    tc = last_msg.content
                    if isinstance(tc, list):
                        text = " ".join(str(part) for part in tc)
                    else:
                        text = str(tc)
                    # 剥离 rag_rscsv 内置的 [RAG Retrieval Reference] 知识库段（与独立知识库工具输出重复），只留切片主体
                    if text.startswith("[RAG Retrieval Reference]"):
                        marker = "\n\n==============================\n\n"
                        text = text.split(marker, 1)[1] if marker in text else text
                    rag_parts.append(text)

                if last_msg.type == "ai" and last_msg.content:
                    # 只有没有tool_calls时才是最终回答
                    if not getattr(last_msg, "tool_calls", None):
                        full_content = last_msg.content
                        
                        current_text = ""
                        if isinstance(full_content, str):
                            current_text = full_content
                        elif isinstance(full_content, list):
                            current_text = "".join([
                                item.get("text", "") for item in full_content 
                                if isinstance(item, dict) and item.get("type") == "text"
                            ])
                        
                        if len(current_text) > yielded_ai_text_len:
                            new_chunk = current_text[yielded_ai_text_len:]
                            yield new_chunk
                            yielded_ai_text_len = len(current_text)
        except Exception as e:
            logger.error(f"[MainAgent] 模型调用失败: {e}", exc_info=True)
            yield f"执行出错：{str(e)}"
            return
        finally:
            _joined = "\n\n".join(rag_parts) if rag_parts else ""
            # 2026-10-12 三开关（与 mainagent_vlm 同款；env 门控，默认全关）
            if _joined:
                if os.environ.get("RAG_MASK_LOCATIONS") == "1":
                    _joined = _mask_locations(_joined)
                if os.environ.get("RAG_Q_ONLY") == "1":
                    _joined = _strip_answers(_joined)
                if os.environ.get("RAG_SKIP_SLICE") == "1":
                    _joined = _limit_qa(_joined, 0)
            self.rag_output = _joined

    def get_rag_output(self) -> str:
        """获取最后一次 RAG 工具调用的累积输出文本"""
        return getattr(self, 'rag_output', '')

    def get_tool_hit_stats(self):
        """获取工具调用命中率统计，返回隶属度命中率"""
        from rag.services.membership_service import MembershipHybridService
        stats = MembershipHybridService.get_membership_stats_static()
        return {"rag_rscsv": stats["hit_rate"]}

if __name__=="__main__":
    agent = MainAgent()

    # 匹配隶属度库
    # image_path = "C:\\dataset\\SAR-TEXT\\SAR-TEXT-data\\Image\\SEN12\\ROIs1158_spring_s1_10_p124.png"
    image_path = "C:\\dataset\\SAR-TEXT\\SAR-TEXT-data\\Image\\QXSLAB_SAROPT\\7756.png"
    # image_path = "C:\\dataset\\SAR-TEXT\\SAR-TEXT-data\\Image\\whu-sar-opt\\NH49E010014_2_3.tif"
    # image_path = "C:\\dataset\\SAR-TEXT\\SAR-TEXT-data\\Image\\whu-sar-opt\\NH49E010014_2_3.tif"
    # image_path = ""
    # query = "What is the scale of human development relative to the natural landscape?"
    query = "Is there evidence of water bodies, like ponds or streams, in this landscape?"
    # query = "How does the SAR image depict the transition between forested and non-forested areas?"
    # query = "How does the urban area appear in this SAR image, and what distinguishes it from the surrounding landscape?"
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
"""
MainAgent 客户端
通过动态导入 agent/mainagent*.py 模块驱动真正的 Agent（ReAct + 工具调用）预测流程
"""

import os
import sys
import re
import time
import importlib
import threading

from config import data_config, path_config, prompt_config, ModelType
from utils.thread_lock import lock
from utils.print_utils import safe_print, format_elapsed_time
from benchmark.core.metrics import retrieval_metrics, compute_information_metrics


# ====================== 视觉模型 agent 变体矩阵（单一事实源）======================
# 2026-09-19：视觉模型补齐 5 变体矩阵 + 后端化 RAG(_backend) + 纯文本对照臂(llm-direct/llm-rag)。
# 40+ 个变体不再一个变体一个文件，而是走 **配置档驱动的通用实现**：
#   agent/mainagent_vlm.py  视觉模型变体（profile 表决定模型/packing/截断预算）
#   agent/mainagent_llm.py  纯文本对照臂（doubao-1.5-lite，不看图）
# 下面这张矩阵是"新增了哪些 MODEL_KEY / 各自结果目录是哪个 model_type"的唯一来源，
# AGENT_MODULES 与 benchmark/main_eval.py 的 _MODEL_REGISTRY 都由它生成，避免三处手抄漂移。

# 变体后缀（与 agent/mainagent_vlm.py 的 VARIANT_SUFFIXES 一致）
# ⚠️ _post = 后置加工：视觉模型先仅凭图出答案，再由 doubao-1.5-lite 结合检索结果润色
#    （2026-09-20 新增，专治 SAR-GPT/TinyGPT-V 这类上下文装不下 RAG 的小模型）
# ⚠️ 顺序与 agent/mainagent_vlm.py 的 VARIANT_SUFFIXES 一致：长的在前
VLM_VARIANT_SUFFIXES = ("", "_knowledge", "_rscsv", "_wof", "_wok", "_backend", "_post",
                        "_post_knowledge", "_post_wof", "_post_wok", "_post_rscsv")

# (MODEL_KEY 的模型段, 结果目录 model_type)
# ⚠️ "internVL" 是历史写法（= InternVL3.5-8B），其 base/_knowledge/_rscsv/_wof/_wok 五个 key
#    继续走各自的专用模块（LEGACY_AGENT_KEYS），本矩阵只为它新增 _backend。
VLM_AGENT_MODELS = (
    ("internvl2_5-8b", ModelType.INTERNVL2_5_8B),
    ("internvl3-8b", ModelType.INTERNVL3_8B),
    ("internVL", ModelType.INTERNVL),
    ("imagerag", ModelType.IMAGERAG),
    ("geochat", ModelType.GEOCHAT),
    ("skyeyegpt", ModelType.SKYEYEGPT),
    ("minigptv2", ModelType.MINIGPTV2),   # MiniGPT-v2 官方 stage3（SkyEyeGPT 基座对照；上下文不足 → 走 _post）
    ("tinygptv", ModelType.AGENT_TINYGPTV),   # tinygptv 的 agent 结果与历史 agent-text-tinygptv 同目录
    ("sargpt", ModelType.SARGPT),
    # 2026 年论文模型（docs/paper-analysis 调研后可部署的 2 个）
    ("rs-hyre-r1", ModelType.RSHYRE),         # RS-HyRe-R1（Qwen2.5-VL-3B，端点 8910）
    ("uhr-bat", ModelType.UHRBAT),            # UHR-BAT（LongVA-7B 自定义架构，端点 8913）
    ("geovista", ModelType.GEOVISTA),         # GeoVista-7B（Qwen2.5-VL-7B，端点 8914，gated）
    # 基座对照（2026-09-22 用户要求，用于隔离"论文训练"的净增益）
    ("qwen25vl-3b", ModelType.QWEN25VL_3B),   # Qwen2.5-VL-3B-Instruct（RS-HyRe-R1 基座）
    ("qwen25vl-7b", ModelType.QWEN25VL_7B),   # Qwen2.5-VL-7B-Instruct（GeoVista-7B 基座）
    ("longva-7b", ModelType.LONGVA_7B),       # LongVA-7B（UHR-BAT 基座）
    # 2026-09-23 通用大模型对照（用户要求与 Doubao 同列；端点 8890，256K 上下文）
    ("qwen38-27b", ModelType.QWEN38_27B),     # Qwen3.8-27B（多模态；2026-10-03 起思考开启）
    # 2026-10-03 用户要求加入：DeepSeek 公网 API（多模态、推理模型、1M 上下文）
    ("deepseek-flash", ModelType.DEEPSEEK_FLASH),
)

# 历史 key：继续由专用模块驱动，**行为一字不改**（保证与历史结果可比）
LEGACY_AGENT_KEYS = frozenset({
    "agent-text-internVL", "agent-text-internVL_knowledge", "agent-text-internVL_rscsv",
    "agent-text-internVL_wof", "agent-text-internVL_wok",
    "agent-text-tinygptv", "agent-text-tinygptv_rscsv",
})

VLM_AGENT_VARIANTS = tuple(
    (key, model_type)
    for model, model_type in VLM_AGENT_MODELS
    for key in (f"agent-text-{model}{suffix}" for suffix in VLM_VARIANT_SUFFIXES)
    if key not in LEGACY_AGENT_KEYS
)
VLM_AGENT_VARIANT_KEYS = tuple(key for key, _ in VLM_AGENT_VARIANTS)

# 纯文本对照臂：doubao-1.5-lite 直接作答（不看图），唯一差异是有无检索
LLM_TEXT_VARIANTS = (
    ("llm-direct", ModelType.LLM_TEXT),   # 不检索 → "不通过 RAG 直接用语言模型"
    ("llm-rag", ModelType.LLM_TEXT),      # 有检索 → 量化 RAG 对语言模型本身的增益
)
LLM_TEXT_KEYS = tuple(key for key, _ in LLM_TEXT_VARIANTS)


class MainAgentClient:
    """MainAgent 客户端，支持 mainagent / mainagent_rscsv / mainagent_internVL / mainagent_internVL_rscsv / mainagent_internVL_knowledge 等变体"""

    # 支持的 Agent 模块映射
    AGENT_MODULES = {
        "mainagent": "agent.mainagent",
        "mainagent_knowledge": "agent.mainagent_knowledge",
        "mainagent_internVL": "agent.mainagent_internVL",
        "mainagent_internVL_knowledge": "agent.mainagent_internVL_knowledge",
        "mainagent_rscsv": "agent.mainagent_rscsv",
        "mainagent_wof": "agent.mainagent_wof",          # 同 mainagent，但 system prompt 为空（-Format）
        "mainagent_wok": "agent.mainagent_wok",          # 同 mainagent，但去掉知识库检索（-Prior）
        "mainagent_internVL_rscsv": "agent.mainagent_internVL_rscsv",
        "mainagent_internVL_wof": "agent.mainagent_internVL_wof",      # 同 mainagent_internVL，但 InternVL 视觉轮无 system prompt
        "mainagent_internVL_wok": "agent.mainagent_internVL_wok",      # 同 mainagent_internVL，但去掉知识库检索（仅隶属度切片）
        "mainagent_tinygptv": "agent.mainagent_tinygptv",            # TinyGPT-V 变体
        "mainagent_tinygptv_rscsv": "agent.mainagent_tinygptv_rscsv",  # TinyGPT-V RSCSV 变体
        # ---- 通用实现（由下方矩阵生成，键名 = benchmark MODEL_KEY）----
        **{key: "agent.mainagent_vlm" for key in VLM_AGENT_VARIANT_KEYS},
        **{key: "agent.mainagent_llm" for key in LLM_TEXT_KEYS},
    }

    def __init__(self, agent_module_name="mainagent"):
        """
        初始化 MainAgent 客户端

        参数:
            agent_module_name: "mainagent" / "mainagent_internVL" / "mainagent_rscsv" / "mainagent_internVL_rscsv"
        """
        self.agent_module_name = agent_module_name
        self.agent = None
        self._initialized = False
        self.call_count = 0
        self.success_count = 0
        self.total_latency = 0.0
        self._rscsv_service_class = None
        self._tool_latency_tracker_class = None
        self._thread_local = threading.local()
        self._module_path = self.AGENT_MODULES.get(agent_module_name, f"agent.{agent_module_name}")
        # 真实检索耗时统计（基于 RetrievalTrace，线程安全累计；
        # 替代 ToolLatencyTracker 全局无锁累加——并发下统计失真）
        self._retrieval_lock = threading.Lock()
        self._retrieval_total = 0.0
        self._retrieval_count = 0

    def _record_retrieval_latency(self, retrieval_latency: float):
        """线程安全累计单次调用检索耗时（秒）"""
        with self._retrieval_lock:
            self._retrieval_total += retrieval_latency
            self._retrieval_count += 1

    def _init_agent(self):
        """初始化 Agent 实例（线程安全）"""
        if self._initialized:
            return

        init_messages = []
        exception = None

        with lock:
            if not self._initialized:
                init_messages.append(f"[INIT] 初始化 {self.agent_module_name} Agent 实例...")

                try:
                    current_dir = os.path.dirname(os.path.abspath(__file__))
                    parent_dir = os.path.dirname(current_dir)  # benchmark/

                    # 记录哪些路径原本在 sys.path 中，临时移除避免与 Agent 包冲突
                    was_current_in_path = current_dir in sys.path
                    was_parent_in_path = parent_dir in sys.path
                    cached_modules = {}

                    if was_current_in_path:
                        sys.path.remove(current_dir)
                    if was_parent_in_path:
                        sys.path.remove(parent_dir)

                    # 清除 benchmark/utils.py 的模块缓存，让 Agent 能导入自己的 utils/ 包
                    benchmark_utils_keys = [key for key in sys.modules.keys()
                                            if key.startswith('utils') or key.startswith('config')]
                    for mod_name in benchmark_utils_keys:
                        cached_modules[mod_name] = sys.modules.pop(mod_name, None)

                    if path_config.AGENT_ROOT_DIR not in sys.path:
                        sys.path.insert(0, path_config.AGENT_ROOT_DIR)

                    init_messages.append(f"   - Agent 根目录: {path_config.AGENT_ROOT_DIR}")
                    init_messages.append(f"   - 模块路径: {self._module_path}")

                    agent_module = importlib.import_module(self._module_path)

                    # 变体钩子：通用模块（mainagent_vlm / mainagent_llm）用 configure(variant_name)
                    # 把变体名绑定成一个具体的 MainAgent 子类并**返回**它（返回的是类，不是改模块全局，
                    # 这样同一进程里跑多个变体不会互相覆盖）。老模块没有 configure
                    # → 保持"无参构造模块自带 MainAgent"的原契约不变。
                    configure = getattr(agent_module, "configure", None)
                    if callable(configure):
                        init_messages.append(f"   - 变体钩子: configure({self.agent_module_name!r})")
                        MainAgent = configure(self.agent_module_name)
                        if MainAgent is None:   # 模块若选择自管全局状态，则回退到模块属性
                            MainAgent = getattr(agent_module, "MainAgent")
                    else:
                        MainAgent = getattr(agent_module, "MainAgent")

                    init_messages.append("   - 正在创建 Agent 实例...")

                    # 重置隶属度统计
                    from rag.services.membership_service import MembershipHybridService
                    self._rscsv_service_class = MembershipHybridService
                    if hasattr(MembershipHybridService, 'reset_membership_stats'):
                        MembershipHybridService.reset_membership_stats()

                    # 获取工具耗时追踪器类引用
                    from tools.middleware import ToolLatencyTracker
                    self._tool_latency_tracker_class = ToolLatencyTracker
                    ToolLatencyTracker.reset_global()

                    self.agent = MainAgent()
                    self._initialized = True
                    init_messages.append(f"[OK] {self.agent_module_name} Agent 初始化成功")

                except ImportError as e:
                    init_messages.append(f"[ERROR] 导入 Agent 模块失败: {e}")
                    exception = e
                finally:
                    if was_current_in_path and current_dir not in sys.path:
                        sys.path.insert(0, current_dir)
                    if was_parent_in_path and parent_dir not in sys.path:
                        sys.path.insert(0, parent_dir)
                    sys.modules.update(cached_modules)

        for msg in init_messages:
            safe_print(msg)

        if exception:
            raise exception

    def call(self, image_path, question, prompt_template=None):
        """
        调用 MainAgent 进行预测

        参数:
            image_path: 图像文件路径
            question: 问题文本
            prompt_template: 提示词模板（可选，默认使用 Agent 提示词）

        返回:
            str: 过滤后的纯答案
        """
        call_start_time = time.time()
        self.call_count += 1
        image_name = os.path.basename(image_path)

        if not os.path.exists(image_path):
            safe_print(f"[WARN] 图像文件不存在: {image_name}")
            return "Image file not found"

        try:
            self._init_agent()

            if self._tool_latency_tracker_class:
                self._tool_latency_tracker_class.reset_session()

            # 问题包装模板用 DEFAULT_PROMPT（"Question: {question}"）：
            # agent_prompt.txt 已专用于 InternVL 视觉轮 system，不再承担问题包装职责
            template = prompt_template or prompt_config.DEFAULT_PROMPT
            formatted_prompt = template.format(question=question)

            safe_print(f"[CALL] 调用 Agent [{self.call_count}] | 图像: {image_name}")

            # TIFF→PNG 定向转码（仅 IMAGE_TRANSCODE_TIFF=1，如 DeepSeek 行；见 utils/image_utils）
            from utils.image_utils import prepare_image_for_api
            image_path = prepare_image_for_api(image_path)

            with open(image_path, 'rb') as image_file:
                response_chunks = []
                for chunk in self.agent.execute_stream(query=formatted_prompt, image_file=image_file):
                    response_chunks.append(chunk)
                full_response = ''.join(response_chunks).strip()

            call_latency = time.time() - call_start_time
            self.total_latency += call_latency
            self.success_count += 1

            # 检索耗时优先取 RetrievalTrace（真实检索时间，毫秒→秒）；
            # 无 trace 时回退 ToolLatencyTracker 会话值
            retrieval_latency = 0.0
            trace = getattr(self.agent, "get_last_trace", lambda: None)()
            if trace:
                trace_total = (
                    trace.get("total_latency", 0)
                    if isinstance(trace, dict)
                    else getattr(trace, "total_latency", 0)
                )
                retrieval_latency = float(trace_total or 0) / 1000.0
            if retrieval_latency <= 0 and self._tool_latency_tracker_class:
                retrieval_latency = self._tool_latency_tracker_class.get_session_retrieval_latency()
            self._thread_local.last_retrieval_latency = retrieval_latency
            self._record_retrieval_latency(retrieval_latency)

            safe_print(f"[OK] Agent 调用成功 [{self.call_count}] | 耗时: {call_latency:.2f}秒 | 检索耗时: {retrieval_latency:.4f}秒")

            # 获取 RAG 检索结果，与格式化后的问题拼接后计算 IG/ID
            rag_output = self.agent.get_rag_output() if hasattr(self.agent, 'get_rag_output') else ''
            if rag_output:
                full_prompt = formatted_prompt + "\n\n" + rag_output
            else:
                full_prompt = formatted_prompt
            ig_value, id_value = compute_information_metrics(question, full_prompt)
            retrieval_metrics.add_ig_id(ig_value, id_value)
            retrieval_metrics.update_from_response(full_response)

            # 保存到线程本地变量，供 predictor 获取
            self._thread_local.last_ig = ig_value
            self._thread_local.last_id = id_value

            filtered_answer = self._filter_tool_logs(full_response)
            return filtered_answer

        except Exception as e:
            call_latency = time.time() - call_start_time
            error_msg = f"Error: {str(e)}"

            retrieval_latency = 0.0
            if self._tool_latency_tracker_class:
                retrieval_latency = self._tool_latency_tracker_class.get_session_retrieval_latency()
            self._thread_local.last_retrieval_latency = retrieval_latency

            safe_print(f"[ERROR] Agent 调用失败 [{self.call_count}] | 图像: {image_name} | 耗时: {call_latency:.2f}秒 | 检索耗时: {retrieval_latency:.4f}秒 | 错误: {error_msg}")
            return error_msg

    def get_stats(self):
        """获取调用统计信息"""
        avg_latency = self.total_latency / self.call_count if self.call_count > 0 else 0.0
        success_rate = self.success_count / self.call_count * 100 if self.call_count > 0 else 0.0
        return {
            "call_count": self.call_count,
            "success_count": self.success_count,
            "failed_count": self.call_count - self.success_count,
            "success_rate": success_rate,
            "total_latency": self.total_latency,
            "avg_latency": avg_latency
        }

    def print_stats(self):
        """打印调用统计信息"""
        stats = self.get_stats()
        safe_print("")
        safe_print("=" * 60)
        safe_print(f"Agent 调用统计 - {self.agent_module_name}")
        safe_print("=" * 60)
        safe_print(f"   - 总调用次数: {stats['call_count']}")
        safe_print(f"   - 成功次数: {stats['success_count']}")
        safe_print(f"   - 失败次数: {stats['failed_count']}")
        safe_print(f"   - 成功率: {stats['success_rate']:.2f}%")
        safe_print(f"   - 总耗时: {self.total_latency:.2f}秒")
        safe_print(f"   - 平均耗时: {stats['avg_latency']:.2f}秒/次")

        latency_stats = self.get_retrieval_latency_stats()
        if latency_stats["call_count"] > 0:
            safe_print("-" * 60)
            safe_print(f"检索工具统计:")
            safe_print(f"   - 调用次数: {latency_stats['call_count']}")
            safe_print(f"   - 总耗时: {latency_stats['total_latency']:.4f}秒")
            safe_print(f"   - 平均耗时: {latency_stats['avg_latency']:.4f}秒/次")

        # ⚠️ 修复：此处原为 self.get_rag_rscsv_membership_hit_rate()，但该方法在本类
        # （及其基类链）上**从未定义** → print_stats() 每次必抛 AttributeError，
        # 而它是在评测流水线末尾调用的，导致整份统计报告丢失。
        # 改用实际存在的 get_rag_rscsv_membership_stats()，其返回
        # {total_calls, hit_calls, hit_rate}，可区分"从未执行"与"命中率恰为 0"。
        membership_stats = self.get_rag_rscsv_membership_stats()
        if membership_stats:
            total_calls = membership_stats.get("total_calls", 0)
            hit_calls = membership_stats.get("hit_calls", 0)
            hit_rate = membership_stats.get("hit_rate", 0.0)
            safe_print("-" * 60)
            safe_print(f"隶属度统计:")
            safe_print(f"   - rag_rscsv 调用次数: {total_calls}")
            safe_print(f"   - rag_rscsv 命中次数: {hit_calls}")
            if total_calls > 0:
                safe_print(f"   - rag_rscsv 隶属度命中率: {hit_rate:.2%}")
            else:
                safe_print("   - rag_rscsv 隶属度命中率: N/A（本次未执行隶属度检索）")

        safe_print("=" * 60)

    def _filter_tool_logs(self, full_response):
        """过滤工具调用日志，只保留纯回答内容"""
        FILTER_PREFIXES = [
            "rag_rscsv", "rag_summarize",
            "【匹配隶属度缓存】", "综合隶属度得分=",
            "q: ", "a: "
        ]

        filtered_lines = []
        for line in full_response.split('\n'):
            line = line.strip()
            if any(prefix in line.lower() for prefix in FILTER_PREFIXES):
                continue
            if not line:
                continue
            filtered_lines.append(line)

        pure_answer = ' '.join(filtered_lines).strip()

        if not pure_answer:
            parts = re.split(r'【|】|\(|\)|：|:', full_response)
            pure_answer = parts[-1].strip() if parts else full_response

        pure_answer = pure_answer.replace("--- [Tool Output:", "").replace("] ---", "")
        pure_answer = pure_answer.replace("---------------------------", "")
        # 200 词截断（历史遗留护栏）。2026-10-10 查明：它对**无格式约束**的 wof 格
        # 静默腰斩长答案（≈200 词 ≈ 1300-1500 字符，与各模型"截断墙"完全吻合）。
        # 现改为环境变量门控：默认 200 保持向后兼容；重跑长答案格时传
        # AGENT_ANSWER_WORD_CAP=0 关闭截断（或传正整数自定义上限）。
        _word_cap = int(os.environ.get("AGENT_ANSWER_WORD_CAP", "200"))
        if _word_cap > 0:
            pure_answer = ' '.join(pure_answer.split()[:_word_cap])

        return pure_answer

    def get_tool_hit_stats(self):
        """获取工具命中率统计"""
        if self.agent:
            return self.agent.get_tool_hit_stats()
        return {}

    def get_rag_rscsv_membership_stats(self):
        """获取 rag_rscsv 的隶属度检索统计（总调用次数/命中次数/命中率）

        与 get_rag_rscsv_membership_hit_rate 不同：当隶属度检索从未执行
        （total_calls == 0）时返回的是 0 统计而非 0.0 命中率，两者可区分。
        """
        if self._rscsv_service_class:
            try:
                return self._rscsv_service_class.get_membership_stats_static()
            except Exception as e:
                safe_print(f"[WARN] 获取隶属度统计失败: {e}")
                return None
        return None

    def get_last_retrieval_latency(self):
        """获取当前线程最后一次调用的检索耗时"""
        return getattr(self._thread_local, 'last_retrieval_latency', 0.0)

    def get_retrieval_latency_stats(self):
        """获取真实检索耗时统计（基于 RetrievalTrace，线程安全累计）"""
        with self._retrieval_lock:
            total = self._retrieval_total
            count = self._retrieval_count
        return {
            "total_latency": total,
            "call_count": count,
            "avg_latency": total / count if count > 0 else 0.0,
        }

    def get_last_ig_id(self):
        """获取当前线程最后一次调用的 IG/ID（由 agent RAG 输出计算）"""
        return (
            getattr(self._thread_local, 'last_ig', None),
            getattr(self._thread_local, 'last_id', None)
        )

    def reset_retrieval_latency_stats(self):
        """重置全局检索耗时统计"""
        if self._tool_latency_tracker_class:
            self._tool_latency_tracker_class.reset_global()

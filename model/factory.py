import os
import threading
# Windows 下 pyarrow(pandas 间接依赖) 先加载会导致 ortools DLL 加载失败(WinError 127)。
# 各入口脚本已在 pandas 之前导入 k_means_constrained；此处再兜底一次，
# 保证本模块(权重加载源头)导入时 ortools 扩展 DLL 已在进程内。
try:
    import k_means_constrained  # noqa: F401
except ImportError:
    pass  # 无该依赖时跳过（仅失去顺序保护）
from abc import ABC, abstractmethod


class _ThreadSafeEmbeddings:
    """线程安全包装：GPU 嵌入推理本质串行，并发调用会导致严重退化
    （实测 6 并发下单调用 15~25ms → 110ms），加全局锁让调用排队而非退化。"""

    def __init__(self, inner):
        self._inner = inner
        self._lock = threading.Lock()

    def embed_query(self, text):
        with self._lock:
            return self._inner.embed_query(text)

    def embed_documents(self, texts):
        with self._lock:
            return self._inner.embed_documents(texts)

    def __getattr__(self, name):
        return getattr(self._inner, name)
from typing import Optional
from langchain_core.embeddings import Embeddings
from langchain_community.chat_models.tongyi import BaseChatModel
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_huggingface import HuggingFaceEmbeddings  # HuggingFace嵌入模型
from langchain_openai import ChatOpenAI
from utils.config_handler import model_conf
from utils.endpoint_health import filter_alive


# ⚠️ 2026-09-28 关键的兼容性补丁：显式传 httpx2 的 http_client
#
# 环境里 `openai` 是 3.6.0（要求 httpx2<3），而 `langchain_openai` 是 1.2.1
# （要求 openai<3.0.0）——版本约束互相冲突（2026-09-01 安装 code-graph-rag 时
# 被升上来的）。openai 3.x 用 **httpx2**（httpx 2.x 改名共存），langchain 却用
# **旧 httpx 0.28.1** 自建 client，两个包各定义一套 SyncByteStream，于是
#     httpx2/_client.py → httpx/_transports/default.py
#     assert isinstance(request.stream, SyncByteStream)   ← 必假
# 每次 ChatOpenAI 调用都抛 APIConnectionError: Connection error.，
# 症状是**整任务 5000 行全部写出错占位**，且报错完全不指向真因（表现为"连不上端点"，
# 而端点实测健康）。
#
# 处置：不降级/升级任何包（动这个环境风险大，见 memory 里 code-graph-rag 的教训），
# 只在**构造处**显式传一个 httpx2 的 client，绕开 langchain 自建的那条路。
# 实测：不传 → 必失败；传 → 单发正常、并发 32 也正常。
def httpx2_client(timeout: float = 180.0):
    """给 ChatOpenAI 用的 http_client（httpx2）。拿不到 httpx2 时返回 None（退回原行为）。"""
    try:
        import httpx2
    except ImportError:
        return None
    return httpx2.Client(timeout=httpx2.Timeout(timeout))


# 抽象基类：模型工厂的父类，定义统一接口
# 所有具体模型工厂必须实现 generate 方法
class BaseModelFactory(ABC):
    @abstractmethod
    def generate(self) -> Optional[Embeddings | BaseChatModel]:
        """
        生成并返回模型实例
        返回值可以是 Embeddings（嵌入模型）或 BaseChatModel（聊天模型）
        """
        pass


# 聊天模型工厂：用于创建通义千问聊天模型
class ChatModelFactory(BaseModelFactory):
    def generate(self) -> Optional[Embeddings | BaseChatModel]:
        """
        生成通义千问聊天模型实例
        从配置文件读取模型名称
        """
        return ChatTongyi(model=model_conf['chat_model_name'])


# 嵌入模型工厂：用于创建 DashScope 嵌入模型
class EmbeddingsFactory(BaseModelFactory):
    def generate(self) -> Optional[Embeddings | BaseChatModel]:
        """
        生成 DashScope 嵌入模型实例
        从配置文件读取模型名称
        """
        return DashScopeEmbeddings(model=model_conf['embedding_model_name'])


# HuggingFace 嵌入模型工厂：用于创建 HuggingFace 嵌入模型
class HuggingFaceEmbeddingsFactory(BaseModelFactory):
    def generate(self) -> Optional[Embeddings | BaseChatModel]:
        """
        生成 HuggingFace 嵌入模型实例
        从配置文件读取模型名称；推理设备优先取配置（huggingface_embedding_device），
        未配置或为 auto 时自动检测 CUDA——有 GPU 用 GPU 推理，否则回落 CPU
        """
        device = model_conf.get('huggingface_embedding_device', 'auto')
        if device == 'auto':
            import torch
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        return HuggingFaceEmbeddings(
            model_name=model_conf['huggingface_embedding_model_name'],
            model_kwargs={"device": device},
        )


# 图像识别模型工厂：用于创建 Doubao Seed 模型
class DoubaoSeed20MiniModelFactory(BaseModelFactory):
    def generate(self) -> Optional[Embeddings | BaseChatModel]:
        """
        生成 Doubao Seed 模型实例
        API key 和 temperature 优先从环境变量读取，兼容 .env 配置
        thinking 参数通过 extra_body 注入，兼容 OpenAI client
        """
        return ChatOpenAI(
            model_name=model_conf['doubao-seed-2-0-mini_model_name'],
            api_key=os.environ.get('DOUBAO_SEED_API_KEY') or model_conf.get('doubao_seed_api_key', ''),
            base_url=model_conf['doubao_seed_api_endpoint'],
            temperature=float(os.environ.get('DOUBAO_SEED_TEMPERATURE') or model_conf.get('doubao_seed_temperature', 0.7)),
            # 2026-10-03：思考开启后需显式给足预算（否则 reasoning 吃光 content）
            max_tokens=int(model_conf.get('doubao_seed_max_tokens', 2048)),
            # 请求超时：API 挂起时终止等待（否则单条挂起会冻结整个 as_completed 流水线）
            timeout=120,
            max_retries=1,
            # ⚠️ 必传：不传会因 httpx/httpx2 跨包断言，每次调用抛 APIConnectionError
            # （2026-10-16 用 mainapp 实测复现 + A/B 验证；见 httpx2_client 注释）
            http_client=httpx2_client(120),
            extra_body={"thinking": {"type": model_conf['doubao_seed_thinking_mode']}},
        )


# Doubao 1.5 Lite 模型工厂：用于 LLM 语义判断（替代原原生 requests 调用）
class DoubaoLiteModelFactory(BaseModelFactory):
    def generate(self) -> Optional[Embeddings | BaseChatModel]:
        """
        生成 Doubao 1.5 Lite 模型实例
        用于语义匹配判断等轻量级 LLM 任务
        API key 优先从环境变量读取，兼容 .env 配置
        """
        return ChatOpenAI(
            model_name=model_conf['doubao-1-5-lite_model_name'],
            api_key=os.environ.get('DOUBAO_SEED_API_KEY') or model_conf.get('doubao_seed_api_key', ''),
            # 注意：ChatOpenAI 会自动追加 /chat/completions，必须用不带后缀的 api/v3 端点
            # （doubao_seed_full_endpoint 带后缀会导致路径重复，服务端持续返回 500）
            base_url=model_conf['doubao_seed_api_endpoint'],
            temperature=float(os.environ.get('DOUBAO_SEED_TEMPERATURE') or model_conf.get('doubao_1_5_lite_temperature', 0.7)),
            timeout=model_conf.get('doubao_1_5_lite_timeout', 30),
            # ⚠️ 必传，理由同 httpx2_client 注释（2026-10-16 补齐 ARK 分支）
            http_client=httpx2_client(model_conf.get('doubao_1_5_lite_timeout', 30)),
            extra_body={"thinking": {"type": model_conf.get('doubao_1_5_lite_thinking_mode', 'disabled')}},
        )


# 步骤一 agent / 文字加工 / 隶属度判断 用的纯文本 LLM
#
# ⚠️ 2026-09-28 用户决定：**默认切到 10.200.32.5 的 Qwen3.8-27B**。
#   原因：ARK 账号于 2026-09-28 01:11 欠费停服（HTTP 403），步骤一走 ARK 导致
#   42 个 agent 任务的预测全部写出错占位行，agent 链路完全停摆。
#   用户明确选择「换到 qwen38，接受吞吐下降」以彻底摆脱 ARK 依赖。
#
#   代价（2026-09-27 实测）：8890 要同时承担「整个矩阵的步骤一 + 全部判题 + qwen38 自身测试」，
#   实测容量仅 ~120 req/min（并发 32 才达到；并发 8/16 只有 ~60），而 agent 每行要约
#   3~4 次步骤一调用 → 矩阵吞吐从 250 行/分 降到 ~80 行/分。ARK 原本可扛 67 req/s，差 30 倍。
#
#   STEP1_AGENT_MODEL=qwen38（当前默认）→ 走 8890，不依赖 ARK
#   STEP1_AGENT_MODEL=doubao           → 回退 ARK（需账号可用）
class Step1AgentModelFactory(BaseModelFactory):
    """步骤一工具调用 agent / 文字加工 用的纯文本模型，可由环境变量切换。"""

    def generate(self) -> Optional[Embeddings | BaseChatModel]:
        which = os.environ.get("STEP1_AGENT_MODEL", "qwen38").strip().lower()
        if which in ("doubao", "ark", "seed"):
            return ChatOpenAI(
                model_name=model_conf['doubao-1-5-lite_model_name'],
                api_key=os.environ.get('DOUBAO_SEED_API_KEY') or model_conf.get('doubao_seed_api_key', ''),
                base_url=model_conf['doubao_seed_api_endpoint'],
                temperature=float(model_conf.get('doubao_1_5_lite_temperature', 0.7)),
                timeout=model_conf.get('doubao_1_5_lite_timeout', 30),
                max_retries=1,
                # ⚠️ 必传，理由同 httpx2_client 注释（2026-10-16 补齐 ARK 分支；
                #    STEP1_AGENT_MODEL=doubao 时这条就是 app 的检索编排模型，缺它会每轮都失败）
                http_client=httpx2_client(model_conf.get('doubao_1_5_lite_timeout', 30)),
                extra_body={"thinking": {"type": model_conf.get('doubao_1_5_lite_thinking_mode', 'disabled')}},
            )
        # 默认：10.200.32.5 的 Qwen3.8-27B（vLLM，OpenAI 兼容）。
        # 可配多个实例端点（env STEP1_AGENT_ENDPOINTS 优先，其次 model.yml 的
        # qwen38-27b_api_endpoints）→ 轮询以提吞吐；只用单实例时行为与原来完全一致。
        eps = os.environ.get("STEP1_AGENT_ENDPOINTS", "").strip()
        if eps:
            endpoints = [e.strip().rstrip('/') for e in eps.split(",") if e.strip()]
        else:
            endpoints = model_conf.get('qwen38-27b_api_endpoints') \
                or [model_conf['qwen38-27b_api_endpoint']]
            endpoints = [str(e).rstrip('/') for e in endpoints]
        # 踢掉还没起好的实例（vLLM 加载 27B 要 5~15 分钟，配置里先写上也不会误撞）
        endpoints = filter_alive(endpoints, label="Step1Agent")
        models = []
        for ep in endpoints:
            to = int(os.environ.get("STEP1_AGENT_TIMEOUT", 180))
            models.append(ChatOpenAI(
                model_name=model_conf['qwen38-27b_model_name'],
                api_key=os.environ.get('QWEN38_27B_API_KEY') or model_conf.get('qwen38-27b_api_key', 'EMPTY'),
                base_url=ep,
                temperature=float(os.environ.get(
                    "STEP1_AGENT_TEMPERATURE", model_conf.get('step1_agent_temperature', 0.7))),
                timeout=to,
                max_retries=1,
                max_tokens=int(os.environ.get("STEP1_AGENT_MAX_TOKENS", 1024)),
                # ⚠️ 必须传：不传会因 httpx/httpx2 跨包断言而**每次调用都失败**（见 httpx2_client 注释）
                http_client=httpx2_client(to),
                # 不关思考：Qwen3.x 的思考会吃光 max_tokens；
                # 但关闭思考会让工具调用能力下降 —— 这里按项目既有做法关闭（qwen38-27b_no_thinking: true）
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            ))
        if len(models) == 1:
            return models[0]
        print(f"[Step1Agent] 启用多实例轮询：{endpoints}")
        return _RoundRobinChat(models, name="step1")


class _LBState:
    """多实例负载均衡的共享状态（在根包装与其全部派生包装之间共享）。"""

    def __init__(self, n):
        self.lock = threading.Lock()
        self.inflight = [0] * n
        self.rr = 0


class _RoundRobinChat:
    """把同一模型的多份部署实例做**自适应**负载均衡，用于提升吞吐。

    为什么不是朴素轮询（2026-09-28 实测）：8890 是别人部署的实例、长期满载
    （单请求 6~15s），8908 是本项目新起的、空闲（0.5s）。等权轮询会把一半流量
    喂给慢实例，整体吞吐被它拖住——实测并发 16 与 32 都是 2.42 req/s 的平台期。
    改成「在飞请求数最少者优先」后，快实例自然多吃流量，慢实例只做溢出。

    ⚠️ 只显式包装 invoke/stream/batch/bind/bind_tools（本项目 agent 链路只用这些入口），
    其余属性一律透传给第一个实例，保证与单实例行为一致。
    ⚠️ 出错时自动换下一个实例重试；对「所有实例都会失败」的请求会多花往返（可接受，
    远好于整行判为占位）。
    """

    def __init__(self, models, name="", state=None):
        self._models = list(models)
        self._name = name
        # ⚠️ 负载均衡状态必须在**所有派生包装之间共享**。LangChain 的 agent 会在
        # **每次模型调用**时调 `request.model.bind_tools(...)` 现造一个新包装
        # （实测单次 agent 调用里出现 2 次构造），如果每个新包装自己从 _rr=0 起，
        # 轮询指针永远回零 → **每次调用都选第一个实例**，第二个实例一次都用不上。
        # 症状极具迷惑性：功能全对，只是吞吐少一半，且不报任何错。
        self._lb = state if state is not None else _LBState(len(self._models))

    def _acquire(self, offset=0):
        """选在飞请求最少的实例并 +1，返回其下标（并列时按轮询打破）。"""
        with self._lb.lock:
            n = len(self._models)
            best = min(range(n),
                       key=lambda i: (self._lb.inflight[i], (i - self._lb.rr + offset) % n))
            self._lb.inflight[best] += 1
            self._lb.rr = (best + 1) % n
            return best

    def _release(self, idx):
        with self._lb.lock:
            self._lb.inflight[idx] = max(0, self._lb.inflight[idx] - 1)

    def _order(self):
        """返回尝试顺序：首选已计入在飞，其余按当前在飞数升序作为故障转移候选。"""
        first = self._acquire()
        with self._lb.lock:
            rest = sorted((i for i in range(len(self._models)) if i != first),
                          key=lambda i: self._lb.inflight[i])
        return [first] + rest

    def invoke(self, *args, **kwargs):
        order = self._order()
        try:
            for k, i in enumerate(order):
                try:
                    return self._models[i].invoke(*args, **kwargs)
                except Exception as e:  # noqa: BLE001 — 任何异常都换实例再试一次
                    if k == len(order) - 1:
                        raise
                    print(f"[负载均衡 {self._name}] 实例 {i} 失败 {type(e).__name__}: "
                          f"{str(e)[:100]} → 换实例重试")
        finally:
            self._release(order[0])

    def stream(self, *args, **kwargs):
        return self._stream_with_failover(self._order(), args, kwargs)

    def _stream_with_failover(self, order, args, kwargs):
        """流式只在**首个 chunk 之前**允许换实例——已经吐了内容就无法重来。"""
        try:
            for k, i in enumerate(order):
                emitted = False
                try:
                    for chunk in self._models[i].stream(*args, **kwargs):
                        emitted = True
                        yield chunk
                    return
                except Exception as e:  # noqa: BLE001
                    if emitted or k == len(order) - 1:
                        raise
                    print(f"[负载均衡 stream] 实例 {i} 失败 {type(e).__name__}: "
                          f"{str(e)[:100]} → 换实例重试")
        finally:
            self._release(order[0])

    def batch(self, *args, **kwargs):
        i = self._acquire()
        try:
            return self._models[i].batch(*args, **kwargs)
        finally:
            self._release(i)

    def _map(self, method, *args, **kwargs):
        """把某个「返回新 Runnable」的方法映射到所有实例上，并重新包一层。

        ⚠️ 必须把 `state=self._lb` 传下去，否则派生包装各自从零开始轮询，
        等于每次都只用第一个实例（见 __init__ 里的说明）。
        """
        return _RoundRobinChat([getattr(m, method)(*args, **kwargs) for m in self._models],
                               self._name, state=self._lb)

    def bind(self, **kwargs):
        return self._map("bind", **kwargs)

    def bind_tools(self, *args, **kwargs):
        return self._map("bind_tools", *args, **kwargs)

    def __getattr__(self, name):
        """⚠️ 这里是最容易踩的坑：不能简单地把未定义属性转发给 `_models[0]`。

        LangChain 的 agent 编排会在构造/每次调用时套一层 `with_config` / `with_retry` /
        `with_types` 之类的组合器。如果把它们原样转发给第一个实例，返回的就是**只绑第一个实例**
        的 Runnable，包装被悄悄丢掉 —— 实测 `create_agent` 下 10 次调用全部打到 8890、
        8908 一次没用上（表面完全正常，只是吞吐少一半，**不报任何错**）。

        故：对「所有实例都返回 Runnable」的方法，逐个套用后**重新包一层**；
        其余（如 get_num_tokens 这类纯查询）取第一个实例的结果。
        """
        if name.startswith("_"):
            # 下划线开头的一律不转发：否则 __init__ 之前的属性访问会无限递归
            raise AttributeError(name)
        attr = getattr(self._models[0], name)
        if not callable(attr):
            return attr

        def _proxy(*args, **kwargs):
            results = [getattr(m, name)(*args, **kwargs) for m in self._models]
            if results and all(hasattr(r, "invoke") for r in results):
                return _RoundRobinChat(results, self._name)
            return results[0]
        return _proxy

    def __repr__(self):
        return f"<AdaptiveLB {self._name} ×{len(self._models)}>"


# DeepSeek V4 Flash 模型工厂：两步式 agent 第一步的工具调用 agent（纯文本收 RAG）
class DeepSeekV4FlashModelFactory(BaseModelFactory):
    def generate(self) -> Optional[Embeddings | BaseChatModel]:
        """
        生成 DeepSeek V4 Flash 模型实例（OpenAI 兼容）
        上下文 1M / 输出最大 384K；API key 优先从环境变量读取，兼容 .env 配置
        """
        return ChatOpenAI(
            model_name=model_conf['deepseek_v4_flash_model_name'],
            api_key=os.environ.get('DEEPSEEK_API_KEY') or model_conf.get('deepseek_api_key', ''),
            base_url=model_conf['deepseek_api_endpoint'],
            temperature=float(model_conf.get('deepseek_temperature', 0.2)),
            timeout=model_conf.get('deepseek_timeout', 120),
            max_retries=1,
            # ⚠️ 必传，理由同 httpx2_client 注释（2026-10-16 补齐）
            http_client=httpx2_client(model_conf.get('deepseek_timeout', 120)),
        )


# DeepSeek Flash 模型工厂（2026-10-03 用户要求加入的公网大模型对照）
class DeepSeekFlashModelFactory(BaseModelFactory):
    """DeepSeek 公网 API 的 `deepseek-flash`（多模态，实测支持单图）。

    ⚠️ 三点实测结论（2026-10-03）：
      1. 该端点是**推理模型**：回答前先产出 `reasoning_content`，`content` 保持干净
         —— 与 qwen3.x 那种"思考吃光显存/被服务端吞掉"不同，无需关思考。
      2. **max_tokens 给小了会被 reasoning 吃光**：实测 64 → content 为空字符串；
         1024 → 正常。故配置默认 2048。
      3. 端点 /v1/models 现只认 `deepseek-flash` / `deepseek-v4-pro`；
         本仓历史配的 `deepseek-v4-flash` 已不存在（旧通道是坏的）。
    """

    def generate(self) -> Optional[Embeddings | BaseChatModel]:
        to = int(model_conf.get('deepseek_flash_timeout', 300))
        return ChatOpenAI(
            model_name=model_conf['deepseek_flash_model_name'],
            # key 优先环境变量（.env 的 DEEPSEEK_API_KEY，已 gitignore），其次 yml
            api_key=os.environ.get('DEEPSEEK_API_KEY') or model_conf.get('deepseek_flash_api_key', ''),
            base_url=model_conf['deepseek_flash_api_endpoint'],
            temperature=float(model_conf.get('deepseek_flash_temperature', 0.0)),
            max_tokens=int(model_conf.get('deepseek_flash_max_tokens', 2048)),
            timeout=to,
            max_retries=1,
            # ⚠️ 必传：不传会因 httpx/httpx2 跨包断言而每次调用都抛 APIConnectionError
            http_client=httpx2_client(to),
        )


# Doubao 1.5 Lite 模型工厂（全部 agent 系列第一步 agent）：两步式 agent 第一步的工具调用 agent（纯文本收 RAG）
class InternVLFirstAgentModelFactory(BaseModelFactory):
    def generate(self) -> Optional[Embeddings | BaseChatModel]:
        """
        生成 Doubao 1.5 Lite 模型实例（OpenAI 兼容，ARK 火山方舟）
        用于全部 agent 系列（internvl/sargpt/tinygptv）第一步的工具调用 agent（替代原 deepseek-v4-flash）；
        API key 优先从环境变量读取（DOUBAO_SEED_API_KEY），兼容 .env 配置
        """
        return ChatOpenAI(
            model_name=model_conf['internvl_agent_model_name'],
            api_key=os.environ.get('DOUBAO_SEED_API_KEY') or model_conf.get('internvl_agent_api_key', ''),
            # 注意：ChatOpenAI 会自动追加 /chat/completions，必须用不带后缀的 api/v3 端点
            # （完整端点 https://ark.cn-beijing.volces.com/api/v3/chat/completions，带后缀会导致路径重复 500）
            base_url=model_conf['internvl_agent_api_endpoint'],
            temperature=float(model_conf.get('internvl_agent_temperature', 0.2)),
            timeout=model_conf.get('internvl_agent_timeout', 120),
            max_retries=1,
            # ⚠️ 必传，理由同 httpx2_client 注释（2026-10-16 补齐 ARK 分支）
            http_client=httpx2_client(model_conf.get('internvl_agent_timeout', 120)),
            extra_body={"thinking": {"type": model_conf.get('internvl_agent_thinking_mode', 'disabled')}},
        )


# Qwen3.7 Plus 模型工厂：用于文本问答（阿里云 MaaS，OpenAI 兼容）
class Qwen37PlusModelFactory(BaseModelFactory):
    def generate(self) -> Optional[Embeddings | BaseChatModel]:
        return ChatOpenAI(
            model_name=model_conf['qwen37_plus_model_name'],
            api_key=os.environ.get('DASHSCOPE_API_KEY') or model_conf.get('qwen37_plus_api_key', ''),
            base_url=model_conf['qwen37_plus_api_endpoint'],
            temperature=0.7,
            streaming=True,
            timeout=30,
            # ⚠️ 必传，理由同 httpx2_client 注释（2026-10-16 补齐）
            http_client=httpx2_client(30),
        )


# 图像识别模型工厂：用于创建InternVL2-8B模型
class InternVL2ModelFactory(BaseModelFactory):
    def generate(self) -> Optional[Embeddings | BaseChatModel]:
        return ChatOpenAI(
            model_name=model_conf['internvl2-8b_model_name'],
            api_key=model_conf['internvl_api_key'],
            base_url=model_conf['internvl_api_endpoint'],
            temperature=model_conf['internvl_temperature'],
            streaming=True,
            http_client=httpx2_client(),   # ⚠️ 必传，见 httpx2_client 注释
        )

# 图像识别模型工厂：用于创建InternVL3_5-8B模型
class InternVL35ModelFactory(BaseModelFactory):
    def generate(self) -> Optional[Embeddings | BaseChatModel]:
        return ChatOpenAI(
            model_name=model_conf['internvl3-5-8b_model_name'],
            api_key=model_conf['internvl_api_key'],
            base_url=model_conf['internvl_api_endpoint'],
            temperature=model_conf['internvl_temperature'],
            streaming=True,
            max_tokens=model_conf['internvl_max_tokens'],
            http_client=httpx2_client(),   # ⚠️ 必传，见 httpx2_client 注释
        )

# vLLM/OpenAI 兼容部署模型工厂（tinygptv / geochat / skyeyegpt / imagerag / sargpt）：
# 字段未单独配置时自动沿用 InternVL 的部署参数（端点/API Key/温度/输出上限），
# 单独配置的字段优先（如 tinygptv 的输出上限）。
# ⚠️ 改名：发布正式模型时把占位名替换为正式模型名（实例名 + 下方配置前缀）
class VLLMChatModelFactory(BaseModelFactory):
    """vLLM 部署模型工厂，按配置前缀读取 model.yml 中的模型参数"""

    def __init__(self, prefix: str):
        self._prefix = prefix

    def generate(self) -> Optional[Embeddings | BaseChatModel]:
        # 停止符/采样参数（可选）：按前缀配置，如 tinygptv_stop: ["###"]、
        # tinygptv_repetition_penalty: 1.1（vLLM 专有参数经 extra_body 透传）；
        # 未配置的模型（model-2/3 等）不带这些参数，行为不受影响
        stop = model_conf.get(f'{self._prefix}_stop')
        top_p = model_conf.get(f'{self._prefix}_top_p')
        extra_body = {}
        rep = model_conf.get(f'{self._prefix}_repetition_penalty')
        if rep is not None:
            extra_body["repetition_penalty"] = float(rep)
        # 关闭思考模式（Qwen3.5 系默认开启，思考会吃光 max_tokens 导致 content 为空）。
        # vLLM 经 chat_template_kwargs 透传给 chat template 的 enable_thinking。
        if model_conf.get(f'{self._prefix}_no_thinking'):
            extra_body["chat_template_kwargs"] = {"enable_thinking": False}
        # 多端点负载均衡（可选）：配置 `<prefix>_api_endpoints`（**列表**）时，
        # 为该模型建多个 ChatOpenAI 并用 _RoundRobinChat 按最小在飞数选路。
        #
        # 为什么必须做在客户端而不是 nginx：nginx stream 的 upstream 轮询是**按连接**
        # 分配的，而评测客户端的 HTTP 连接池长连接复用 → 一条连接建好后被钉死在同一台
        # 后端。2026-09-29 实测：给 MiniGPT-v2 起了 2 个副本并配进 nginx upstream，
        # 三个副本 75 秒 CPU 增量是 +194s / +2s / +2s —— 副本全空转。
        # （反证：当天 8902 的"幽灵上游"能 50/50 分流，正因为一半请求 404、连接被反复
        #   断开重建。健康后端反而不会分流。）
        endpoints = model_conf.get(f'{self._prefix}_api_endpoints')
        if endpoints:
            # 2026-11-30：key 可被同名 env 覆盖（如 QWEN38_27B_API_KEY，放 .env），未设时行为不变
            api_key = os.environ.get(f'{self._prefix.upper().replace("-", "_")}_API_KEY') \
                or model_conf.get(f'{self._prefix}_api_key', model_conf['internvl_api_key'])
            common = dict(
                model_name=model_conf[f'{self._prefix}_model_name'],
                api_key=api_key,
                temperature=float(model_conf.get(f'{self._prefix}_temperature',
                                                 model_conf['internvl_temperature'])),
                streaming=True,
                max_tokens=model_conf.get(f'{self._prefix}_max_tokens',
                                          model_conf['internvl_max_tokens']),
                stop=stop,
                top_p=top_p,
                extra_body=extra_body or None,
                http_client=httpx2_client(),
            )
            # ⚠️ 直接取 ep（完整 base_url），**不要**写成
            #    `model_conf.get(f'{prefix}_api_endpoint', ep)`——那样在同时存在单端点配置时
            #    所有实例都会指向同一个地址，轮询形同虚设。
            instances = [ChatOpenAI(base_url=ep, **common) for ep in endpoints]
            return _RoundRobinChat(instances, self._prefix)
        return ChatOpenAI(
            model_name=model_conf[f'{self._prefix}_model_name'],
            api_key=os.environ.get(f'{self._prefix.upper().replace("-", "_")}_API_KEY') \
                or model_conf.get(f'{self._prefix}_api_key', model_conf['internvl_api_key']),
            base_url=model_conf.get(f'{self._prefix}_api_endpoint', model_conf['internvl_api_endpoint']),
            temperature=float(model_conf.get(f'{self._prefix}_temperature', model_conf['internvl_temperature'])),
            streaming=True,
            max_tokens=model_conf.get(f'{self._prefix}_max_tokens', model_conf['internvl_max_tokens']),
            stop=stop,
            top_p=top_p,
            extra_body=extra_body or None,
            # ⚠️ 必须传，理由同 httpx2_client 注释：不传则每次调用抛 APIConnectionError
            http_client=httpx2_client(),
        )


# 在模块加载时创建模型实例，供其他模块使用
chat_model = ChatModelFactory().generate()        # 通义千问聊天模型
embed_model = EmbeddingsFactory().generate()      # DashScope 嵌入模型
huggingface_embed_model = _ThreadSafeEmbeddings(  # 线程安全包装：消除 GPU 嵌入并发退化
    HuggingFaceEmbeddingsFactory().generate()
)  # HuggingFace 嵌入模型
doubao_seed_20_mini_model = DoubaoSeed20MiniModelFactory().generate()  # 多模态模型
deepseek_v4_flash_model = DeepSeekV4FlashModelFactory().generate()  # 备用：原第一步 agent 工具调用模型（2026-08-17 起停用）
deepseek_flash_model = DeepSeekFlashModelFactory().generate()        # DeepSeek 公网 deepseek-flash（2026-10-03 加入，多模态）
internvl_first_agent_model = InternVLFirstAgentModelFactory().generate()  # 全部 agent 系列第一步工具调用模型（doubao-1-5-lite，纯文本）
internvl2_8b_model = InternVL2ModelFactory().generate()  # 图像识别模型
internvl3_5_8b_model = InternVL35ModelFactory().generate()  # 图像识别模型
tinygptv_model = VLLMChatModelFactory("tinygptv").generate()  # TinyGPT-V/SAR-GPT（vLLM）
sargpt_model = VLLMChatModelFactory("sargpt").generate()  # SAR-GPT（vLLM，同端点，max-model-len 2600）
geochat_model = VLLMChatModelFactory("geochat").generate()    # GeoChat-7B（LLaVA-1.5，vLLM）
skyeyegpt_model = VLLMChatModelFactory("skyeyegpt").generate()  # SkyEyeGPT（MiniGPT-v2 架构，OpenAI 兼容服务端）
minigptv2_model = VLLMChatModelFactory("minigptv2").generate()  # MiniGPT-v2 官方 stage3（SkyEyeGPT 的基座对照，端点 8918）
imagerag_model = VLLMChatModelFactory("imagerag").generate()    # ImageRAG（InternVL2.5-8B+LoRA，vLLM）
minigpt4_model = VLLMChatModelFactory("minigpt4").generate()    # MiniGPT-4 v2 stage3（与 SkyEyeGPT 同服务端）
# InternVL2.5-8B / InternVL3-8B（vLLM 部署，端点 8904/8905）：G0 与 agent 变体共用同一实例。
# ⚠️ 与上方 internvl2_8b_model（老的 InternVL2-8B 占位实例，沿用已回收的 i-2 端点）不是同一条配置：
#    这两个走 VLLMChatModelFactory 的 prefix 命名（internvl2_5-8b_* / internvl3-8b_*），
#    ⚠️ 务必配 *_api_endpoint：VLLMChatModelFactory 缺端点时会静默回落到 intervl_api_endpoint（死地址）
internvl2_5_8b_model = VLLMChatModelFactory("internvl2_5-8b").generate()  # InternVL2.5-8B（G0 + agent 变体）
internvl3_8b_model = VLLMChatModelFactory("internvl3-8b").generate()      # InternVL3-8B（G0 + agent 变体）
# 2026 年论文模型（docs/paper-analysis 调研后可部署的 2 个；均在 Ascend 上自建端点）
rshyre_model = VLLMChatModelFactory("rshyre").generate()     # RS-HyRe-R1（Qwen2.5-VL-3B，端点 8912）
uhrbat_model = VLLMChatModelFactory("uhrbat").generate()     # UHR-BAT（LongVA-7B 自定义架构，端点 8913）
geovista_model = VLLMChatModelFactory("geovista").generate() # GeoVista-7B（Qwen2.5-VL-7B，端点 8914，gated）
# 基座对照（用户 2026-09-22 要求：便于区分"论文训练增益"与"底座本身能力"）
qwen25vl_3b_model = VLLMChatModelFactory("qwen25vl-3b").generate()  # Qwen2.5-VL-3B-Instruct（端点 8915）
qwen25vl_7b_model = VLLMChatModelFactory("qwen25vl-7b").generate()  # Qwen2.5-VL-7B-Instruct（端点 8916）
longva_7b_model = VLLMChatModelFactory("longva-7b").generate()      # LongVA-7B（端点 8917）
# 2026-09-23 用户要求：通用大模型对照 Qwen3.8-27B（他人部署在 8890，多模态，256K 上下文）
qwen38_27b_model = VLLMChatModelFactory("qwen38-27b").generate()     # Qwen3.8-27B（端点 8890）
doubao_1_5_lite_model = DoubaoLiteModelFactory().generate()  # LLM 语义判断模型（历史；STEP1_AGENT_MODEL=doubao 时等价于 step1_agent_model）
step1_agent_model = Step1AgentModelFactory().generate()      # 步骤一 agent / 文字加工（默认 qwen38-27b，见 Step1AgentModelFactory）
qwen37_plus_model = Qwen37PlusModelFactory().generate()  # Qwen3.7 Plus 文本模型

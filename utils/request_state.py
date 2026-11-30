"""线程隔离的 per-request 状态容器（供并发复用的 Agent 实例使用）。

背景（2026-09-16 全项目 ocr 扫描确认，12 个 mainagent_*.py 全部命中）
--------------------------------------------------------------------------
benchmark 链路上，`benchmark/models/main_agent.py` 用 `_initialized` 守护只创建
**一个** MainAgent 实例，而 `benchmark/core/predictor.py` 用
`ThreadPoolExecutor(max_workers=MAX_WORKERS)`（默认 20）并发调用它。

各 MainAgent 却把 per-request 结果存在 `self` 上，并在**推流结束后**由调用方读回：

    self.rag_output = ""            # execute_stream 开头重置
    self.last_slice_ids = ...       # 流中写入
    self.rag_output = "..."         # 流末尾写入
    ...
    rag_output = self.agent.get_rag_output()   # 调用方在 execute_stream 返回后读

并发下 A 请求的 `rag_output` / `last_slice_ids` 会被 B 请求覆盖，
导致 IG/ID 等指标取到**别的请求**的 RAG 上下文（静默、无报错）。

修法
----
把这类状态放 `threading.local()`。之所以用 **property 对** 暴露而不是改名：
`execute_stream` 里所有 `self.rag_output = ...` / `self.last_slice_ids` 的读写点
**一行都不用改**，只需让类继承本 mixin 并在 `__init__` 里调用
`self._init_request_state()`。

线程局部在这里是正确的：每个请求从 `execute_stream` 到调用方读回，
全程在同一个 worker 线程内完成，不存在跨线程传递（`ThreadPoolExecutor`
的线程复用也只影响"上一次的残留值"，而 execute_stream 开头会重置）。
"""

import threading


class ThreadLocalRequestState:
    """把 per-request 状态放线程局部存储的 mixin。

    约定：子类 `__init__` 里必须**先**调用 `self._init_request_state()`，
    再给 `rag_output` / `last_slice_ids` / `_last_rag_context` 赋值。
    """

    def _init_request_state(self) -> None:
        """初始化线程局部容器（幂等；重复调用会清掉当前线程已有的值）"""
        object.__setattr__(self, "_req_local", threading.local())

    # ---- rag_output ----
    @property
    def rag_output(self) -> str:
        return getattr(self._req_local, "rag_output", "")

    @rag_output.setter
    def rag_output(self, value) -> None:
        self._req_local.rag_output = value

    # ---- last_slice_ids ----
    @property
    def last_slice_ids(self) -> list:
        # ⚠️ 未设置时必须**惰性落盘**到线程局部，不能直接 `return ... or []`：
        # 那样返回的是一个临时列表，调用方 `self.last_slice_ids.append(x)`
        # 会加到临时对象上然后被丢弃 —— 静默丢数据，比原缺陷更隐蔽。
        v = getattr(self._req_local, "last_slice_ids", None)
        if v is None:
            v = []
            self._req_local.last_slice_ids = v
        return v

    @last_slice_ids.setter
    def last_slice_ids(self, value) -> None:
        self._req_local.last_slice_ids = value

    # ---- _last_rag_context（tinygptv 系使用）----
    @property
    def _last_rag_context(self) -> str:
        return getattr(self._req_local, "_last_rag_context", "")

    @_last_rag_context.setter
    def _last_rag_context(self, value) -> None:
        self._req_local._last_rag_context = value


# ============================== 当前评测行 id（挂在 threading 线程对象上）==============================
# 用途：SC_post 链路"复用 G0 结果"（2026-10-03 用户定案）需要在回答时知道当前行的 id，
# 才能按 id 查到 G0 表里那一行的结果。predictor 在调用模型前 set，agent 侧 get。
#
# ⚠️ 为什么不能只存模块级 threading.local()：main_agent._init_agent 初始化时会**清掉
#    sys.modules 里的 utils/config 缓存**（为规避 benchmark 与 agent 的包名冲突），agent 侧
#    事后重新 import 出的是**另一个 utils.request_state 模块对象**——id 写进旧模块的
#    thread-local、agent 从新模块读，结果恒为 None（2026-10-03 C 波 25 格全部因此回退到旧
#    "重跑视觉问答"链路，实测踩到）。threading 模块本身不会被清 → current_thread() 始终是同一个
#    线程对象 → 把 id 挂在它身上，跨模块缓存重建仍然可见。
def set_current_row_id(value) -> None:
    """predictor 在每行调用模型前设置当前行 id（挂在当前线程对象上）。"""
    setattr(threading.current_thread(), "_sarvqa_row_id",
            None if value is None else str(value))


def get_current_row_id():
    """agent/模型侧读取当前行 id；未设置时返回 None。"""
    return getattr(threading.current_thread(), "_sarvqa_row_id", None)

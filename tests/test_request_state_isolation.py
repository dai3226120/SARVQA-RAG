# tests/test_request_state_isolation.py
"""回归测试：并发复用的 Agent / 单例服务，per-request 状态必须线程隔离。

背景（全项目 ocr 扫描确认，12 个 mainagent_*.py 全部命中）
--------------------------------------------------------------------------
`benchmark/models/main_agent.py` 用 `_initialized` 守护只创建**一个** MainAgent 实例，
`benchmark/core/predictor.py` 用 `ThreadPoolExecutor(max_workers=20)` 并发调用它；
各 Agent 却把 per-request 结果（rag_output / last_slice_ids / _last_rag_context）
存在 `self` 上，并在推流结束后由调用方读回。
并发下 A 请求的结果会被 B 覆盖 → IG/ID 等指标取到**别的请求**的 RAG 上下文。

`MembershipHybridService`（Streamlit 侧的进程级单例）同理：
`set_runtime_params` 原本覆盖全进程，A 会话拖滑杆会改掉所有会话的检索参数。

修复：这些状态改放 `threading.local()`，用 property 对暴露，
既有读写点无需改动。
"""
import re
import threading
import time

from utils.request_state import ThreadLocalRequestState


class _Agent(ThreadLocalRequestState):
    """复刻 MainAgent 的状态用法"""
    def __init__(self):
        self._init_request_state()
        self.rag_output = ""
        self.last_slice_ids = []

    def run(self, tag, delay):
        """模拟一次 execute_stream：开头重置 → 中途写 → 末尾写"""
        self.rag_output = ""
        time.sleep(delay)
        self.rag_output = f"ctx-{tag}"
        self.last_slice_ids = [f"slice-{tag}"]
        time.sleep(delay)
        # 返回**副本**：直接返回 self.last_slice_ids 拿到的是引用，
        # 调用方随后的原地修改会连带改掉这里已捕获的值（写测试时踩过）
        return self.rag_output, list(self.last_slice_ids)


def test_request_state_is_thread_isolated_and_mutable_safe():
    """每个并发请求必须读回**自己**的 rag_output / last_slice_ids，且默认值不跨线程共享。

    (a) 用"中途 sleep 制造交错"复现竞态：旧实现（实例属性）下读回的是最后写入者的值
        —— 实测 3 并发里只有 1 个读对自己，另 2 个拿到别人的 RAG 上下文。
    (b) 默认值必须惰性落盘到线程局部：若 getter 直接 `return ... or []`，
        调用方 `self.last_slice_ids.append(x)` 会加到临时列表上被丢弃（静默丢数据）。
    """
    agent = _Agent()          # 单实例，并发共享——与生产一致
    results = {}
    mutated = {}
    barrier = threading.Barrier(3)

    def worker(tag, delay):
        barrier.wait()        # 让三个线程尽量同时进入
        results[tag] = agent.run(tag, delay)
        # (b) 通过 getter 原地修改，必须落到本线程的状态上
        agent.last_slice_ids.append(f"extra-{tag}")
        mutated[tag] = list(agent.last_slice_ids)

    threads = [threading.Thread(target=worker, args=(t, d))
               for t, d in (("A", 0.06), ("B", 0.01), ("C", 0.03))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results == {
        "A": ("ctx-A", ["slice-A"]),
        "B": ("ctx-B", ["slice-B"]),
        "C": ("ctx-C", ["slice-C"]),
    }, f"并发下读回了别人的上下文: {results}"

    for tag in ("A", "B", "C"):
        assert mutated[tag] == [f"slice-{tag}", f"extra-{tag}"], \
            f"线程 {tag} 的原地修改丢失或被串扰: {mutated[tag]}"


def test_state_holders_are_all_wired_and_thread_local():
    """结构性回归：12 个 mainagent_*.py 与单例 MembershipHybridService 都必须接上线程局部。

    漏掉任何一个，该模式的评测结果在 20 并发下仍然是错的。
    """
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    files = sorted(p.name for p in (root / "agent").glob("mainagent*.py"))
    assert len(files) >= 12, f"mainagent 文件数异常: {files}"

    sources = {name: (root / "agent" / name).read_text(encoding="utf-8") for name in files}

    def wires_thread_local(name: str, seen: frozenset = frozenset()) -> bool:
        """该模块是否具备线程局部 per-request 状态。

        两条合规路径（都要求严格成立）：
          a) 自身接入 ThreadLocalRequestState；
          b) 顶层继承自另一个已合规的 mainagent 模块（如 mainagent_llm 继承 mainagent）。
        纯字符串判据会把 (b) 误判为违规，故这里递归解析继承链。
        """
        if name in seen:
            return False
        seen = seen | {name}
        src = sources[name]
        if "ThreadLocalRequestState" in src:
            return True
        for m in re.finditer(r"^from\s+(mainagent\w*)\s+import\s+(?:.+\s+as\s+)?MainAgent", src, re.M):
            base = f"{m.group(1)}.py"
            if base in sources and wires_thread_local(base, seen):
                return True
        return False

    for name in files:
        src = sources[name]
        assert wires_thread_local(name), f"{name} 未接入线程局部状态（既未自行接线，也未继承已接线的模块）"
        assert "_init_request_state()" in src, f"{name} 未调用 _init_request_state()"
        # 必须插在任何 self.<state> 赋值之前
        init_at = src.index("_init_request_state()")
        for attr in ("self.rag_output = ", "self.last_slice_ids = ", "self._last_rag_context = "):
            first = src.find(attr)
            assert first == -1 or init_at < first, \
                f"{name}: {attr} 出现早于 _init_request_state()"

    # 进程级单例：运行时参数必须按线程隔离（Streamlit 全会话共享一个实例）
    svc_src = (root / "agent" / "rag" / "services" / "membership_service.py").read_text(encoding="utf-8")
    assert "threading.local()" in svc_src, "membership_service 未使用线程局部"

    sys.path.insert(0, str(root / "agent"))
    from rag.services.membership_service import MembershipHybridService

    svc = MembershipHybridService.__new__(MembershipHybridService)
    svc._local = threading.local()
    svc._runtime_params = {"slice_k": 1}
    assert svc._runtime_params == {"slice_k": 1}

    seen = {}

    def other_thread():
        seen["v"] = svc._runtime_params   # 其它线程不应看到上面设置的参数

    t = threading.Thread(target=other_thread)
    t.start()
    t.join()
    assert seen["v"] == {}, f"参数泄漏到其它线程: {seen['v']}"

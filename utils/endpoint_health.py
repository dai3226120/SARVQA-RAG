# -*- coding: utf-8 -*-
"""多实例端点的启动健康探测。

背景（2026-09-28）：一个模型可以在 Ascend 上起多份实例（如 Qwen3.8-27B 的
8890 + 8908），步骤一 agent 与判题按端点列表轮询以提吞吐。但 vLLM 加载 27B
权重 + 建图要 **5~15 分钟**，这期间实例还没法服务；如果配置里已写上新实例，
矩阵随后拉起的每个子进程都会去撞这个死端点。

因此：进程启动时探测每个端点，只保留真正能服务的。

⚠️ **必须用 HTTP 探测，不能用 TCP connect。** 端点走跳板机 nginx stream 反代
（10.200.32.5:PORT → 内网目标机），nginx 是**先 accept 再连上游**的：上游没起
时 TCP 连接照样成功，只是随后被 reset。实测 8908 未就绪时 TCP 探测返回 True
而 HTTP 返回 000 —— 用 TCP 判活等于没判。

探测成本 ~几十毫秒，对每个评测子进程可忽略；全部探测失败时**不做过滤**
（宁可去试，也不能因为探测本身出问题而拒绝服务）。
"""
import socket
import time
from urllib.parse import urlparse

PROBE_TIMEOUT = 3.0


def _base_url(url: str) -> str:
    """把 .../v1/chat/completions 归一成 .../v1，便于拼 /models。"""
    u = url.strip().rstrip('/')
    for suffix in ('/chat/completions', '/completions'):
        if u.endswith(suffix):
            u = u[: -len(suffix)]
            break
    return u


def probe_endpoint(url: str, timeout: float = PROBE_TIMEOUT) -> bool:
    """HTTP 探活：/health 或 /v1/models 返回 200 才算可用。

    ⚠️ 两个都不完美：vLLM 在最后的多模态 warmup 阶段 API 层已在监听、/v1/models
    会返回 200，但此时发 /chat/completions 会被 reset（实测 8908 有约 25s 这样的窗口）。
    残留风险由调用方（_RoundRobinChat / 判题重试）的故障转移兜住，这里只求排除
    「整个加载期（5~15 分钟）端口都不在」这种大头。
    """
    base = _base_url(url)
    try:
        import requests
        for path in ('/health', '/models'):
            try:
                if requests.get(base + path, timeout=timeout).status_code == 200:
                    return True
            except Exception:  # noqa: BLE001 — 换下一个探针
                continue
        return False
    except ImportError:
        pass
    # requests 不可用时退回 TCP connect 兜底（注意：经 nginx 反代时它骗人，见模块 docstring）
    try:
        u = urlparse(base)
        with socket.create_connection((u.hostname, u.port or 80), timeout=timeout):
            return True
    except Exception:  # noqa: BLE001
        return False


def filter_alive(urls, label: str = "", timeout: float = PROBE_TIMEOUT, attempts: int = 2):
    """保留可服务的端点；全挂则原样返回（避免探测误判导致无端点可用）。

    ⚠️ 必须重试：`attempts=1` 时实测出现过「8890 一次探测超时就判死并剔除」——
    而 8890 只是当时正忙。剔除一个健康端点等于**白白砍掉一半容量**，
    且下游只会看到"变慢了"，不会报错。宁可多花 3 秒，也不要误杀。
    """
    urls = list(urls)
    if len(urls) <= 1:
        return urls
    alive = []
    for u in urls:
        for k in range(max(1, attempts)):
            if probe_endpoint(u, timeout):
                alive.append(u)
                break
            if k + 1 < attempts:
                time.sleep(0.5)
    dead = [u for u in urls if u not in alive]
    if dead:
        print(f"[端点探测{(' ' + label) if label else ''}] 重试后仍不可达，已剔除: {dead}", flush=True)
    if not alive:
        print(f"[端点探测{(' ' + label) if label else ''}] ⚠️ 全部不可达，仍按原列表尝试: {urls}",
              flush=True)
        return urls
    if dead:
        print(f"[端点探测{(' ' + label) if label else ''}] 实际使用: {alive}", flush=True)
    return alive

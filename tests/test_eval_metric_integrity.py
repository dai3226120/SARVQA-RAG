# tests/test_eval_metric_integrity.py
"""乙组 critical 回归测试：评测指标被静默污染类缺陷的防护。

覆盖（全项目 ocr 扫描中被 ≥2 套独立运行共同确认的 critical）：
  1. vlm_evaluator   图片必须真正发给多模态模型，而非只拼路径字符串（盲答）
  2. qwen37_plus     统计须在解析成功后更新；不可重复累加；须校验 HTTP 状态
  3. main_agent      print_stats 不得调用不存在的方法
（llm_judge 的两条在 tests/test_llm_judge.py）
"""
import pytest


# ══════════════════════════════════════════════════════════════════════
# 1. vlm_evaluator：图片必须作为多模态内容块发送
# ══════════════════════════════════════════════════════════════════════

def test_vlm_evaluator_actually_sends_image(tmp_path):
    """回归：旧实现把图片路径当字符串拼进 prompt（"图片路径: x.png"），
    HumanMessage(content=<str>) 是纯文本 —— 多模态模型读不了本地路径，实际是盲答。
    而本类负责给 VQA 预测打分，盲答会让所有下游分数失去意义。"""
    from rag.membership.vlm_evaluator import VlmEvaluator

    img = tmp_path / "a.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)

    captured = {}

    class FakeLLM:
        def invoke(self, messages):
            captured["msg"] = messages[0]
            return type("R", (), {"content": "a bridge over water"})()

    ev = VlmEvaluator(multimodal_llm=FakeLLM())
    _score, text = ev.get_vlm_prediction(
        str(img), "描述这张图片", ground_truth="a bridge over water"
    )

    content = captured["msg"].content
    assert isinstance(content, list), f"必须是多模态内容块列表，实际为 {type(content)}"
    kinds = [b.get("type") for b in content if isinstance(b, dict)]
    assert "image_url" in kinds, f"未发送图片内容块，实际块类型: {kinds}"

    url = next(b["image_url"]["url"] for b in content
               if isinstance(b, dict) and b.get("type") == "image_url")
    assert url.startswith("data:image/") and ";base64," in url, \
        f"图片未以内联 base64 发送: {url[:80]}"
    assert "a.png" not in url, "仍在只把路径当字符串发送"
    assert text == "a bridge over water"


# ══════════════════════════════════════════════════════════════════════
# 2. qwen37_plus：统计时机 + 重复累加 + 状态码校验
# ══════════════════════════════════════════════════════════════════════

def _resp(status=200, output=None, code=None, message=None):
    return type("Resp", (), {
        "status_code": status, "output": output, "code": code, "message": message,
    })()


def _ok_output(text):
    msg = type("M", (), {"content": [{"text": text}]})()
    choice = type("C", (), {"message": msg})()
    return type("O", (), {"choices": [choice]})()


def test_qwen37_plus_stats_not_double_counted(tmp_path, monkeypatch):
    """回归：旧实现在**解析之前**就 success_count += 1 并累加延迟；解析再抛错时
    except 里又累加一次 → 同一次调用被记两次延迟、成功率虚高。"""
    import benchmark.models.qwen37_plus as q

    img = tmp_path / "a.png"
    img.write_bytes(b"x")

    seq = iter([
        _resp(200, _ok_output("ok")),        # 1) 正常成功
        _resp(429, None, "Throttling", "requests throttled"),   # 2) 限流（非 200）
        _resp(200, None),                    # 3) 200 但无 output → 解析失败
    ])
    monkeypatch.setattr(q.dashscope.MultiModalConversation, "call", lambda **kw: next(seq))

    # 受控时钟：每次 time() 前进 1 秒 → 每次调用的 latency 恰为 1.0
    clock = {"t": 0.0}

    def fake_time():
        clock["t"] += 1.0
        return clock["t"]

    monkeypatch.setattr(q.time, "time", fake_time)

    client = q.Qwen37PlusAPIClient()

    assert client.call(str(img), "q") == "ok"
    out2 = client.call(str(img), "q")           # 限流
    out3 = client.call(str(img), "q")           # 解析失败

    # 失败原因必须暴露真实状态码/原因，而不是伪装成解析错误
    assert "Throttling" in out2 or "429" in out2, f"未暴露真实失败原因: {out2}"
    assert out2.startswith("Error:")

    assert client.call_count == 3
    assert client.success_count == 1, f"失败调用被计入成功: {client.success_count}"
    # 3 次调用 × 每次 1.0 秒；旧实现第 3 次会加两次 → 4.0
    assert client.total_latency == pytest.approx(3.0), \
        f"延迟被重复累加: {client.total_latency}（应为 3.0）"
    assert out3.startswith("Error:")


# ══════════════════════════════════════════════════════════════════════
# 3. main_agent：print_stats 不得调用不存在的方法
# ══════════════════════════════════════════════════════════════════════

def test_main_agent_print_stats_does_not_raise():
    """回归：print_stats 原调用 self.get_rag_rscsv_membership_hit_rate()，
    该方法在类上从未定义 → 必抛 AttributeError。而 print_stats 在评测流水线末尾调用，
    一次异常会让整份统计报告丢失。

    三种情形都不得抛：无统计源（返回 None）、有统计且 total_calls>0、total_calls==0（走 N/A 分支）。
    """
    from benchmark.models.main_agent import MainAgentClient

    assert not hasattr(MainAgentClient, "get_rag_rscsv_membership_hit_rate"), (
        "若该方法已被补上，可把本测试改为直接断言其返回值；"
        "当前修复采用的是改调 get_rag_rscsv_membership_stats()"
    )

    class FakeSvc:
        def __init__(self, total):
            self._total = total

        def get_membership_stats_static(self):
            return {"total_calls": self._total, "hit_calls": 0, "hit_rate": 0.0}

    for svc in (None, FakeSvc(total=5), FakeSvc(total=0)):
        client = MainAgentClient("mainagent")
        client.call_count = 2
        client.success_count = 2
        client.total_latency = 2.0
        client.agent = None
        client._rscsv_service_class = svc
        client.print_stats()   # 不得抛 AttributeError


# ══════════════════════════════════════════════════════════════════════
# 4. benchmarker：main_eval 正确率判题的同款子串缺陷
# ══════════════════════════════════════════════════════════════════════

def test_benchmarker_judge_failure_returns_nan(monkeypatch):
    """回归（main_eval 正确率判题）：判题调用失败必须返回 nan（判定未成功），
    不得返回 '0'（会被当成回答错误计入分母）。

    下游 benchmark/core/analyzer.py 对 correct 列先 dropna() 再 astype(int)：
    nan 会被排除出统计，返回 "" 则会直接在 astype(int) 处抛错。
    （_parse_verdict 的解析表在 tests/test_llm_judge.py::test_judge_strict_parsing
      中与 llm_judge 一并覆盖，此处不重复。）
    """
    import numpy as np

    from benchmark.core import benchmarker as bk

    class _Resp500:
        status_code = 500
        text = "internal error"

    class _Resp200NoChoices:
        status_code = 200

        def json(self):
            return {"choices": []}

    def _boom(*a, **k):
        raise RuntimeError("network down")

    for fake in (_Resp500(), _Resp200NoChoices(), _boom):
        monkeypatch.setattr(bk.requests, "post", fake)
        assert np.isnan(bk.call_chat_api("q", "a", "p")), \
            f"判题失败未返回 nan（post={fake}）"

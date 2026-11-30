# tests/test_llm_judge.py
import pytest

from rag.membership.llm_judge import LlmJudge


class FakeModel:
    """模拟 LLM：前 fail_times 次调用抛异常，之后返回固定结果"""

    def __init__(self, fail_times=0, result="1"):
        self.fail_times = fail_times
        self.result = result
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError(
                "Error code: 500 - {'error': {'code': 'InternalServiceError'}}"
            )
        return type("Response", (), {"content": self.result})()


def test_judge_succeeds_without_retry():
    model = FakeModel(fail_times=0, result="1")
    judge = LlmJudge(model=model, max_retries=3, retry_delay=0.01)
    assert judge.judge("q?", "ground truth", "predicted") == "1"
    assert model.calls == 1


def test_judge_retries_then_succeeds():
    """前 2 次 500 失败，第 3 次成功 → 返回 '1' 且调用 3 次"""
    model = FakeModel(fail_times=2, result="1")
    judge = LlmJudge(model=model, max_retries=3, retry_delay=0.01)
    assert judge.judge("q?", "ground truth", "predicted") == "1"
    assert model.calls == 3


def test_judge_returns_none_after_all_retries_fail():
    """全部重试失败 → 返回 None（**不是** '0'）且恰好调用 max_retries 次。

    回归：旧实现返回 "0"，与"模型判定为不匹配"共用同一返回值，
    导致网络抖动/限流被静默写成真实不匹配，污染正确率统计。
    """
    model = FakeModel(fail_times=99)
    judge = LlmJudge(model=model, max_retries=3, retry_delay=0.01)
    assert judge.judge("q?", "ground truth", "predicted") is None
    assert model.calls == 3


def test_judge_zero_result_parsed():
    model = FakeModel(fail_times=0, result="0")
    judge = LlmJudge(model=model, max_retries=3, retry_delay=0.01)
    assert judge.judge("q?", "ground truth", "predicted") == "0"
    assert model.calls == 1


# ── 严格解析回归：禁止子串猜测（旧实现 "1" in content 会静默判为匹配）──

def test_judge_strict_parsing():
    """回归：禁止子串猜测（旧实现 "1" in content 会把含数字的响应静默判为匹配）。

    同一张表同时喂给 llm_judge.judge()（经假模型）与 benchmarker._parse_verdict()
    —— 两处是同一套判题逻辑的两个副本，必须保持一致。
    """
    from benchmark.core.benchmarker import _parse_verdict

    cases = [
        # 旧实现会误判为 "1" 的输入 → 现在必须是 None（没判出来）
        ("10", None),
        ("1.0", None),
        ("0.1", None),
        ("score: 1 out of 10", None),
        ("准确率 100%", None),
        ("the ground truth is 1 but prediction is different", None),
        ("1 match, 0 not match", None),      # 两个数字 → 歧义
        ("无法判断", None),
        # 明确形态仍应正常解析
        ("1", "1"),
        ("0", "0"),
        ("  1  ", "1"),                       # strip 后可接受
        ("(1)", "1"),
        ("答案：0", "0"),
        ("1。", "1"),
    ]

    for raw, expected in cases:
        judge = LlmJudge(model=FakeModel(fail_times=0, result=raw),
                         max_retries=1, retry_delay=0.0)
        assert judge.judge("q?", "gt", "pred") == expected, f"llm_judge raw={raw!r}"
        assert _parse_verdict(raw) == expected, f"benchmarker raw={raw!r}"


# ── unknown 桶回归：判定未成功的记录不得混入 error_logs ──

def test_judge_and_filter_separates_unknown(tmp_path, monkeypatch):
    """回归：调用失败/不可解析的条目必须进 unknown_logs，不得混进 error_logs。

    旧实现把失败与"不匹配"共用返回值 "0"，让网络抖动被静默写成真实不匹配。
    """
    import pandas as pd

    from rag.membership import llm_judge as lj

    # 三态模型：第 1 条判对，第 2 条判错，第 3 条永远抛异常（模拟基础设施失败）
    class TriModel:
        def invoke(self, messages):
            q = messages[-1]["content"]
            if "q_ok" in q:
                return type("R", (), {"content": "1"})()
            if "q_bad" in q:
                return type("R", (), {"content": "0"})()
            raise RuntimeError("503 rate limited")

    # 避免真实落盘，同时记录是否被调用
    saved = {}
    monkeypatch.setattr(lj.LlmJudge, "_save_error_logs",
                        lambda self, logs: saved.setdefault("error", logs))
    monkeypatch.setattr(lj.LlmJudge, "_save_unknown_logs",
                        lambda self, logs: saved.setdefault("unknown", logs) or "x_unknown.csv")

    test_df = pd.DataFrame([
        {"id": "a", "answer": "A"}, {"id": "b", "answer": "B"}, {"id": "c", "answer": "C"},
    ])
    logs = [
        {"id": "a", "question": "q_ok", "predicted_text": "p"},
        {"id": "b", "question": "q_bad", "predicted_text": "p"},
        {"id": "c", "question": "q_fail", "predicted_text": "p"},
    ]

    judge = LlmJudge(model=TriModel(), max_retries=1, retry_delay=0.0, max_workers=1)
    correct, error, unknown = judge.judge_and_filter(test_df, logs)

    assert [e["id"] for e in correct] == ["a"]
    assert [e["id"] for e in error] == ["b"]
    assert [e["id"] for e in unknown] == ["c"]
    assert error[0]["llm_judge"] == "0"      # 真实不匹配
    assert unknown[0]["llm_judge"] == "unk"  # 判定失败，可区分
    assert saved.get("unknown") and [e["id"] for e in saved["unknown"]] == ["c"]
    assert saved.get("error") and [e["id"] for e in saved["error"]] == ["b"]

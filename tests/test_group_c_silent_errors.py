# tests/test_group_c_silent_errors.py
"""丙组回归测试：静默错误 / 失效逻辑类缺陷的防护。

覆盖：
  1. agent/data/slices_count.py            正则 \b 与实际 slice_id 格式冲突 → 统计恒为 0
  2. dataset_analysis/RS_word_extract.py   非字符串元素静默丢弃整个成功批次
  3. dataset_analysis/membership_degree_visualization.py
                                           对 system.log_path 赋值无效 + 调用不存在的方法

注：同组第 4 条（unused/debug_system_prompt.py 的 request.system_message）经实测为
**ocr 误报** —— ModelRequest 的 dataclass 字段确实含 system_message（system_prompt 是
由它派生的只读 property），原代码正确，故无修复、无测试。
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _load(relpath, name):
    spec = importlib.util.spec_from_file_location(name, str(_ROOT / relpath))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ══════════════════════════════════════════════════════════════════════
# 1. slices_count：正则必须匹配真实 slice_id 格式
# ══════════════════════════════════════════════════════════════════════

def test_slices_count_regex_and_nan_handling():
    """回归（两处缺陷合一）：

    (a) 旧 pattern 开头的 \\b 匹配不上 'sar_cluster_0_slice_1' —— `_` 在 Python re 中
        算词字符，'sar_' 与 'cluster' 之间**没有**词边界，\\bcluster_ 永远匹配不上
        （实测对 31100 行真实数据命中 0 条）；
    (b) 不得先 astype(str) —— NaN 会变字面量 'nan'，使 na=False 形同虚设。
    """
    sc = _load("agent/data/slices_count.py", "slices_count")

    df = pd.DataFrame({
        "slice_id": [
            "sar_cluster_0_slice_0",
            "sar_cluster_12_slice_345",
            "sar_cluster_999_slice_9",
            "unrelated_id",
            "sar_cluster_1234_slice_0",   # cluster 号 4 位 → 不匹配（规则限 1-3 位）
        ]
    })

    # 旧 pattern 在真实格式上命中 0 条 —— 这正是缺陷本身
    old = r'\bcluster_\d{1,3}_slice_\d{1,3}\b'
    assert int(df["slice_id"].astype(str).str.contains(old, regex=True, na=False).sum()) == 0

    # 新实现必须命中前三条
    assert sc.count_matching_slices(df) == 3

    # (b) NaN 不得被 astype(str) 变成字面量 'nan'
    df_nan = pd.DataFrame({"slice_id": ["sar_cluster_0_slice_0", float("nan")]})
    assert sc.count_matching_slices(df_nan) == 1


# ══════════════════════════════════════════════════════════════════════
# 2. RS_word_extract：非字符串元素不得吞掉整个成功批次
# ══════════════════════════════════════════════════════════════════════

class _Resp:
    def __init__(self, content):
        self._content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


def test_rs_word_extract_tolerates_non_string_items(monkeypatch):
    """回归：模型返回的 JSON 数组里混有数字/嵌套数组/null 时，
    旧实现 term.strip() 抛 AttributeError → 被外层 except 吞掉 → 白白重试后
    把**一个本来成功的批次**整体丢弃（return []）。类型不符的元素应跳过而非炸掉。"""
    src = _load("dataset_analysis/RS_word_extract.py", "rs_word_extract")
    src.API_KEY = "dummy"

    payload = json.dumps(["雷达", 123, None, ["嵌套"], " 合成孔径雷达 "])
    monkeypatch.setattr(src.requests, "post", lambda *a, **k: _Resp(payload))

    terms = src.extract_terms_batch(["answer1"])

    assert terms is not None, "类型不符的元素导致整批被丢弃"
    assert "雷达" in terms
    assert "合成孔径雷达" in terms          # 两侧空白已 strip
    assert all(isinstance(t, str) for t in terms)


def test_rs_word_extract_returns_none_on_failure(monkeypatch):
    """回归：重试耗尽必须返回 None，不得返回 []。

    [] 与"该批次本来就没有术语"无法区分，会让 main() 在正常进度下输出
    不完整的结果文件且退出码为 0。
    """
    src = _load("dataset_analysis/RS_word_extract.py", "rs_word_extract")
    src.API_KEY = "dummy"
    monkeypatch.setattr(src.time, "sleep", lambda *_: None)   # 免等

    def _boom(*a, **k):
        raise RuntimeError("api down")

    monkeypatch.setattr(src.requests, "post", _boom)
    assert src.extract_terms_batch(["a"]) is None


# ══════════════════════════════════════════════════════════════════════
# 3. membership_degree_visualization：路径注入方式与不存在的方法
# ══════════════════════════════════════════════════════════════════════

def test_visualization_script_no_longer_uses_broken_patterns():
    """回归：脚本不得再出现这两类失效写法。

    (a) `system.log_path = ...` —— log_path 是 LogManager 从 rag_config 读的只读
        property，赋值只会在该实例上挂个游离属性；实际加载的仍是 rag_config 那份数据
        → 脚本"以为在画 A，实际画的是 B"，静默产出错误的图。
    (b) `system._deduplicate_log_df()` / `system._check_and_reload_vector_db()` ——
        这两个方法在 SemanticCacheSystem 上**并不存在**（是 LogManager 的私有方法，
        协调器没有 __getattr__ 转发）→ 必然 AttributeError，绘图根本走不到。

    该脚本有大量顶层副作用（构造 SemanticCacheSystem、读盘、绘图），无法安全 import，
    故用源码级断言 —— 直接锁住这两种写法不再出现。
    """
    from rag.membership.cache_system import SemanticCacheSystem

    # 前置事实：这两个方法确实不在协调器上（否则上面的断言就没有意义）
    assert not hasattr(SemanticCacheSystem, "_deduplicate_log_df")
    assert not hasattr(SemanticCacheSystem, "_check_and_reload_vector_db")

    script = (_ROOT / "dataset_analysis" / "membership_degree_visualization.py").read_text(
        encoding="utf-8"
    )
    # 只看非注释行，避免注释里提到这些名字就误报
    code_lines = [ln for ln in script.splitlines()
                  if ln.strip() and not ln.strip().startswith("#")]

    bad_assign = [ln for ln in code_lines if "system.log_path" in ln and "=" in ln]
    assert not bad_assign, f"仍在给 system.log_path 赋值（无效）: {bad_assign}"

    for meth in ("_deduplicate_log_df", "_check_and_reload_vector_db"):
        assert not any(meth in ln for ln in code_lines), \
            f"仍在调用不存在的方法 {meth}"


def test_visualization_script_path_guard_matches_rag_config():
    """回归：脚本预期的日志路径必须与 rag_config.log_path 一致。

    脚本新增的守卫会在二者不一致时直接抛错（而不是静默画错数据集）。
    此处固定住"默认即一致"这一前提，并确认守卫本身存在。
    """
    from rag.core.config import rag_config
    from utils.path_tool import get_abs_path

    expected = get_abs_path("agent/data/rag_feedback_logs.csv")
    assert os.path.abspath(rag_config.log_path) == os.path.abspath(expected)

    script = (_ROOT / "dataset_analysis" / "membership_degree_visualization.py").read_text(
        encoding="utf-8"
    )
    assert "rag_config.log_path" in script, "守卫未接入 rag_config.log_path"
    assert "实际日志路径与脚本预期不一致" in script, "守卫缺失"

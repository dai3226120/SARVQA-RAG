# tests/test_critical_data_safety.py
"""甲组 critical 回归测试：静默数据丢失/破坏类缺陷的防护。

覆盖（每项对应全项目 ocr 扫描中被 ≥2 套独立运行共同确认的 critical）：
  1. chroma_manager  清空重建失败时不得删除**共用的** persist 目录
  2. staging         备份路径不得被路径中的 ".csv" 段污染
  3. excel_summary   历史统计表读不出来时不得被覆盖销毁
  4. init_membership_logs  判题结果为空时不得清空日志库
  5. rebuild_knowledge     重建前重置 MD5 登记表，且 0 文档必须非零退出
"""
import os

import pandas as pd
import pytest

from tests.conftest import NoopCollection, FakeSliceStore, load_script


# ══════════════════════════════════════════════════════════════════════
# 1. chroma_manager：共用向量库目录不得被整目录删除
# ══════════════════════════════════════════════════════════════════════

class _BoomClient:
    def delete_collection(self, name):
        raise RuntimeError("connection lost")


class _BoomCollection:
    """delete_collection 必失败的集合假件"""
    def __init__(self):
        self._client = _BoomClient()


def test_chroma_rebuild_failure_does_not_wipe_shared_dir(tmp_path):
    """回归：delete_collection 失败时，禁止 shutil.rmtree(共用 persist 目录)。

    agent/chroma_db 一个目录承载 knowledge / slices / cluster_centers / logs 四个集合，
    整目录删除会连带不可逆抹掉其它集合（含知识库）。修复后应抛 RuntimeError 且目录原封不动。
    """
    from rag.core.chroma_manager import ChromaManager

    persist = tmp_path / "chroma"
    persist.mkdir()
    # 模拟"其它集合"的数据：Chroma 把多集合存在同一份 sqlite + 索引里
    (persist / "chroma.sqlite3").write_text("other-collections-data", encoding="utf-8")
    (persist / "index").mkdir()

    mgr = ChromaManager(_BoomCollection())

    with pytest.raises(RuntimeError):
        mgr.clear_and_rebuild_collection(
            "knowledge", str(persist), embedding_function=None
        )

    assert persist.exists(), "共用的向量库目录被删除了"
    assert (persist / "chroma.sqlite3").read_text(encoding="utf-8") == "other-collections-data", \
        "其它集合的数据被误删"


# ══════════════════════════════════════════════════════════════════════
# 2. staging：备份文件名不得被目录名里的 ".csv" 污染
# ══════════════════════════════════════════════════════════════════════

def _rec(i):
    return {"id": f"a{i}.png", "question": f"q{i}", "retrieved_slices": "s",
            "predicted_text": "p", "correct": 1, "correctness_score": 0.5,
            "timestamp": "2026-09-16 00:00:00"}


def test_clear_backup_path_survives_csv_in_dirname(tmp_path):
    """回归：str.replace(".csv", ...) 会替换路径中**第一处** ".csv"。

    目录名含 ".csv"（如 csv.files/）时，旧实现会产出
    "<...>/pending_backup_<ts>.csv.files/pending.csv" 这种烂路径 —— 备份静默丢失。
    """
    from rag.membership.staging import append_pending_record, clear_pending_records

    # 目录名必须真的含子串 ".csv"（点号在前）。写成 "csv.files" 是不行的——
    # 那是 "csv." 而非 ".csv"，旧实现 str.replace(".csv", ...) 根本不会命中，测不出问题。
    d = tmp_path / "archive.csv.dir"
    d.mkdir()
    p = str(d / "pending.csv")
    append_pending_record(_rec(0), pending_path=p)
    append_pending_record(_rec(1), pending_path=p)

    backup = clear_pending_records(p)

    assert backup is not None
    assert os.path.dirname(backup) == str(d), f"备份落到了错误目录: {backup}"
    assert os.path.basename(backup).startswith("pending_backup_")
    assert os.path.basename(backup).endswith(".csv")
    assert os.path.exists(backup), "备份文件不存在"
    assert pd.read_csv(backup).shape[0] == 2, "备份内容不完整"


def test_clear_backup_not_torn_by_concurrent_append(tmp_path):
    """回归：备份 + 清空须在同一临界区内，清空前追加的记录必须已进备份。

    旧实现 shutil.copy 在 lock 外，与锁内的 append 构成 TOCTOU：
    备份与清空之间写入的记录既不在备份、也被清空 → 静默丢数据。
    此处用"在 copy 与 truncate 之间并发 append"难以稳定复现，
    改为验证不变量：清空后 (备份条数 + 清空文件里残留条数) >= 清空前总条数。
    """
    from rag.membership.staging import (
        append_pending_record, clear_pending_records, count_pending_records,
    )

    p = str(tmp_path / "pending.csv")
    for i in range(5):
        append_pending_record(_rec(i), pending_path=p)
    before = count_pending_records(p)

    backup = clear_pending_records(p)
    after_in_file = count_pending_records(p)
    in_backup = pd.read_csv(backup).shape[0]

    assert after_in_file == 0
    assert in_backup + after_in_file >= before, "存在未进备份即被清空的记录"


# ══════════════════════════════════════════════════════════════════════
# 3. excel_summary：历史统计表读不出来时不得被覆盖
# ══════════════════════════════════════════════════════════════════════

def test_excel_summary_preserves_unreadable_history(tmp_path, monkeypatch):
    """回归：read_excel 失败时不得用"仅新行"覆盖 eval_summary.xlsx。

    旧实现 except 后 combined_df = new_df，会把累计的全部历史统计永久销毁且无日志。
    修复后：原文件不动 + 本次结果另存 *_partial.xlsx。
    """
    from benchmark.core import excel_summary as es

    xlsx = tmp_path / "eval_summary.xlsx"
    xlsx.write_bytes(b"this is not a valid xlsx payload")   # 损坏文件
    original_bytes = xlsx.read_bytes()

    monkeypatch.setattr(es, "SUMMARY_EXCEL_PATH", str(xlsx))

    es.update_excel_summary(
        timestamp="20260916_000000", model_type="t", file_tag="f",
        output_dir=str(tmp_path),
        pred_result={"stats": {}}, bench_result={"stats": {}},
        analysis_result={"stats": {}, "metrics_avg": {}, "results_summary": {}},
    )

    assert xlsx.read_bytes() == original_bytes, "已存在的（不可读的）历史统计表被覆盖销毁"
    partials = sorted(tmp_path.glob("eval_summary_*_partial.xlsx"))
    assert len(partials) == 1, f"未产出旁路文件: {list(tmp_path.iterdir())}"
    assert len(pd.read_excel(partials[0])) == 1, "旁路文件应含本次 1 行"


def test_excel_summary_appends_when_readable(tmp_path, monkeypatch):
    """对照用例：正常可读时必须仍是"追加合并"，不能因为新保护逻辑退化成只写新行。"""
    from benchmark.core import excel_summary as es

    xlsx = tmp_path / "eval_summary.xlsx"
    # 注意：时间戳须在构造时给定，否则该列先被整列 0 定成 int64，再塞字符串会 dtype 冲突
    hist = pd.DataFrame([{**{c: 0 for c in es.SUMMARY_COLUMNS}, "运行时间戳": "old_run"}])
    hist.to_excel(xlsx, index=False, engine="openpyxl")

    monkeypatch.setattr(es, "SUMMARY_EXCEL_PATH", str(xlsx))

    es.update_excel_summary(
        timestamp="20260916_111111", model_type="t", file_tag="f",
        output_dir=str(tmp_path),
        pred_result={"stats": {}}, bench_result={"stats": {}},
        analysis_result={"stats": {}, "metrics_avg": {}, "results_summary": {}},
    )

    df = pd.read_excel(xlsx)
    assert len(df) == 2, f"应合并为 2 行，实际 {len(df)}"
    assert "old_run" in set(df["运行时间戳"].astype(str)), "历史行丢失"
    assert not list(tmp_path.glob("*_partial.xlsx")), "可读时不应走旁路"


# ══════════════════════════════════════════════════════════════════════
# 4. init_membership_logs：判题结果为空时不得清空日志库
# ══════════════════════════════════════════════════════════════════════

class _FakeEvaluator:
    def call_vlm_agent(self, image_path, question, ground_truth=None):
        return 0.9, "pred", ["s1"]


class _EmptyJudge:
    """所有记录都判为错误 —— 模拟判题重试耗尽统一返回 "0" 的基础设施故障"""
    def judge_and_filter(self, test_df, logs):
        # 全部判为错误（第 3 项 unknown 为空）
        return [], list(logs), []


def _make_manager(tmp_path, monkeypatch, log_rows):
    from rag.membership import log_manager as lm
    monkeypatch.setattr(lm.rag_config, "persist_directory", str(tmp_path / "chroma"))
    monkeypatch.setattr(lm.rag_config, "data_path", str(tmp_path))
    monkeypatch.setattr(lm.rag_config, "log_name", "logs.csv")
    monkeypatch.setattr(lm.rag_config, "md5_log_store_path", str(tmp_path / "md5.txt"))
    monkeypatch.setattr(lm.rag_config, "base_image_dir", str(tmp_path))
    monkeypatch.setattr(lm, "Chroma", lambda **kwargs: NoopCollection())
    m = lm.LogManager()
    m._logs_collection = NoopCollection()
    m._chroma_mgr._collection = m._logs_collection
    m.log_df = pd.DataFrame(log_rows, columns=lm.LOG_COLUMNS)
    m.log_df.to_csv(tmp_path / "logs.csv", index=False, encoding="utf-8")
    return m


def test_init_aborts_when_no_correct_records(tmp_path, monkeypatch):
    """回归：correct_logs 为空时必须中止，保留原日志库。

    旧实现会把空 DataFrame 写回 log_path —— 清空整个日志库；而
    reload_to_vector_db() 对空 df 提前返回 → CSV 已空但向量库没清，
    残留向量与任何 CSV 行都不再对应。
    """
    init_mod = load_script("init_membership_logs")

    csv = tmp_path / "test.csv"
    pd.DataFrame([{"id": "a.png", "image": "a.png", "question": "q1", "answer": "ans"}]) \
        .to_csv(csv, index=False)

    existing = [{"id": "old.png", "question": "old_q", "retrieved_slices": "s0",
                 "retrieved_slices_content": "c0", "predicted_text": "old_p",
                 "correct": 1, "correctness_score": 0.9, "timestamp": "2026-09-01 00:00:00"}]
    manager = _make_manager(tmp_path, monkeypatch, existing)
    log_path = tmp_path / "logs.csv"
    before = log_path.read_bytes()

    result = init_mod.run_init(
        csv_path=str(csv), max_rows=100, evaluator=_FakeEvaluator(),
        judge=_EmptyJudge(), slice_store=FakeSliceStore(),
        log_manager=manager, force=True,
    )

    assert result["aborted"] == "empty_correct_logs"
    assert result["correct_count"] == 0
    assert log_path.read_bytes() == before, "日志库被空结果清空了"


# ══════════════════════════════════════════════════════════════════════
# 5. rebuild_knowledge：重置 MD5 登记表 + 0 文档非零退出
# ══════════════════════════════════════════════════════════════════════

class _FakeStore:
    """KnowledgeStore 假件：按预设序列返回 count()"""
    counts = []

    def __init__(self):
        self._n = _FakeStore.counts.pop(0) if _FakeStore.counts else 0
        self._collection = type("C", (), {"_client": self})()

    def count(self):
        return self._n

    def delete_collection(self, name):
        pass


class _FakeBuilder:
    """KnowledgeBuilder 假件：不做任何入库（模拟语料被 md5 全部跳过）"""
    def __init__(self):
        pass

    def load_document(self, **kwargs):
        pass


def _load_rebuild_module():
    """rebuild_knowledge.py 位于 agent/ 根（非 agent/data/），conftest.load_script 找不到，
    故此处自行按路径加载。"""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "agent" / "rebuild_knowledge.py"
    spec = importlib.util.spec_from_file_location("rebuild_knowledge", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rebuild_env(tmp_path, monkeypatch, counts):
    mod = _load_rebuild_module()
    _FakeStore.counts = list(counts)
    monkeypatch.setattr(mod, "KnowledgeStore", _FakeStore)
    monkeypatch.setattr(mod, "KnowledgeBuilder", _FakeBuilder)
    md5 = tmp_path / "md5.text"
    md5.write_text("deadbeef\n", encoding="utf-8")
    monkeypatch.setattr(mod.rag_config, "md5_store_path", str(md5))
    return mod, md5


def test_rebuild_resets_md5_registry(tmp_path, monkeypatch):
    """回归：重建前必须备份并删除 MD5 登记表，否则语料被 is_registered 全部跳过 → 空库。"""
    mod, md5 = _rebuild_env(tmp_path, monkeypatch, counts=[7, 7])

    mod.main()

    assert not md5.exists(), "MD5 登记表未被重置（会让语料全部跳过）"
    backups = list(tmp_path.glob("md5.text_backup_*"))
    assert len(backups) == 1, f"未备份 MD5 登记表: {list(tmp_path.iterdir())}"
    assert backups[0].read_text(encoding="utf-8") == "deadbeef\n", "备份内容不对"


def test_rebuild_exits_nonzero_when_empty(tmp_path, monkeypatch):
    """回归：重建后 0 文档必须非零退出，不得只打印后静默成功。"""
    mod, _ = _rebuild_env(tmp_path, monkeypatch, counts=[7, 0])

    with pytest.raises(SystemExit) as ei:
        mod.main()

    assert ei.value.code == 1, "0 文档时应以退出码 1 结束"


def test_rebuild_ok_when_documents_present(tmp_path, monkeypatch):
    """对照用例：正常重建（>0 文档）不得误报失败。"""
    mod, _ = _rebuild_env(tmp_path, monkeypatch, counts=[3, 5])

    mod.main()   # 不应抛 SystemExit

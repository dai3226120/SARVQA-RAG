"""
隶属度历史日志初始化脚本（手动运行）
从数据集重跑预测 → LLM 判断 → 只保留预测正确的记录 → 综合向量全量入库

用法:
    python agent/data/init_membership_logs.py                    # 默认 test.csv, 20000 条
    python agent/data/init_membership_logs.py --csv agent/dataset_split/test.csv --max-rows 5000 --force
"""
# Windows 下 pyarrow(pandas 间接依赖) 先加载会导致 ortools DLL 加载失败(WinError 127)。
# 必须先于 pandas 导入 k_means_constrained，让 ortools 扩展 DLL 先进入进程。
import k_means_constrained  # noqa: F401

import argparse
import os
import shutil
import sys
import time
from datetime import datetime

# 确保 agent/ 与项目根在 sys.path（脚本在 agent/data/ 下运行时；utils 包位于项目根）
_AGENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROJECT_ROOT = os.path.dirname(_AGENT_DIR)
for _p in (_PROJECT_ROOT, _AGENT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd

from rag.core.config import rag_config
from rag.membership.log_manager import (
    LOG_COLUMNS, LogManager, merge_log_records, fetch_slices_content,
)
from rag.membership.vlm_evaluator import VlmEvaluator
from rag.membership.llm_judge import LlmJudge
from rag.stores.slice_store import SliceStore
from utils.logger_handler import logger
from utils.print_utils import format_elapsed_time


def run_init(csv_path, max_rows, evaluator, judge, slice_store, log_manager,
             force=False, max_workers=50, progress_interval=100):
    """执行初始化。evaluator/judge/slice_store 可注入 fake 用于测试。"""
    if not force:
        answer = input(f"将重建隶属度日志库（备份后清空重建），确认继续? [y/N]: ")
        if answer.strip().lower() != "y":
            print("已取消")
            return None

    start = time.time()
    df = pd.read_csv(csv_path, nrows=max_rows)
    logger.info("读取数据集 %s，共 %d 条", csv_path, len(df))

    # 1. 备份旧日志
    if os.path.exists(rag_config.log_path):
        backup = rag_config.log_path.replace(".csv", f"_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        shutil.copy(rag_config.log_path, backup)
        logger.info("旧日志已备份到 %s", backup)

    # 2. 并行预测（image 列为相对路径如 /SAR-TEXT-data/...，需拼接 base_image_dir 得绝对路径）
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def process_one(row):
        image_full = os.path.join(
            rag_config.base_image_dir, str(row["image"]).lstrip("/")
        )
        score, text, slice_ids = evaluator.call_vlm_agent(
            image_full, row["question"], row.get("answer")
        )
        return {
            "id": str(row["id"]),
            "question": str(row["question"]),
            "retrieved_slices": "|".join(slice_ids or []),
            "predicted_text": text,
            "correctness_score": score,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

    logs = []
    total = len(df)
    predict_start = time.time()
    failed_count = 0
    progress_interval = max(1, int(progress_interval or 100))
    logger.info("开始并行预测，共 %d 条，并发数: %d", total, max_workers)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_row = {
            executor.submit(process_one, row): row for _, row in df.iterrows()
        }
        for completed_idx, future in enumerate(
            as_completed(future_to_row), start=1
        ):
            try:
                log_entry = future.result()
                if log_entry is not None:
                    logs.append(log_entry)
                else:
                    failed_count += 1
            except Exception as e:
                failed_count += 1
                row = future_to_row[future]
                logger.error("预测失败 [%s] %s: %s", row.get("id"), row.get("question"), e)

            # 进度展示：每 progress_interval 条完成（及最后一条）输出一次
            if completed_idx % progress_interval == 0 or completed_idx == total:
                elapsed = time.time() - predict_start
                speed = completed_idx / elapsed if elapsed > 0 else 0.0
                progress = completed_idx / total * 100 if total else 100.0
                remaining = (total - completed_idx) / speed if speed > 0 else 0.0
                print(
                    f"[进度] {completed_idx}/{total} ({progress:.1f}%) | "
                    f"速度 {speed:.2f} 条/秒 | 已用 {format_elapsed_time(elapsed)} | "
                    f"预计剩余 {format_elapsed_time(remaining)} | 失败 {failed_count}",
                    flush=True,
                )

    # 3. LLM 判断正确性，只保留正确的
    correct_logs, error_logs, unknown_logs = judge.judge_and_filter(df, logs)
    logger.info("LLM 判断: 正确 %d / 错误 %d / 未判定 %d",
                len(correct_logs), len(error_logs), len(unknown_logs))
    if unknown_logs:
        logger.warning(
            "[初始化] %d 条判定未成功（调用失败/响应不可解析），未计入正确或错误统计；"
            "若该数偏高说明判题链路不稳，建议排查后重跑",
            len(unknown_logs),
        )

    # 4. 补切片内容 + correct 列 → 查重合并
    for log in correct_logs:
        log["correct"] = 1
        slice_ids = str(log.get("retrieved_slices", "")).split("|")
        log["retrieved_slices_content"] = fetch_slices_content(slice_store, slice_ids)

    # ⚠️ 空结果保护（与 LlmJudge.rejudge_existing_logs 的"所有日志均被判定为错误，
    #    保留原数据"同款）：correct_logs 为空时 merge_log_records 返回空表，
    #    若照常写回 log_path 会**清空整个日志库**；更糟的是
    #    LogManager.reload_to_vector_db() 对空 df 提前返回 → CSV 已空但向量库没清，
    #    残留向量与任何 CSV 行都不再对应。
    #    空结果的真实来源往往是**基础设施故障**（判题重试耗尽统一返回 "0"、模型/网络中断），
    #    而不是"数据集全错"，所以此处一律中止、保留原数据，交由人工判断。
    if not correct_logs:
        logger.error(
            "[初始化] LLM 判断后正确记录为 0 条 → 中止写入，保留原有日志库不动"
            "（若确认数据集确实全错，请先手工备份 log 文件再处理）"
        )
        print("❌ 判断后正确记录为 0 条，已中止以避免清空日志库（原数据保持不变）")
        return {"total": len(logs), "correct_count": 0, "final_count": None,
                "elapsed_sec": time.time() - start, "aborted": "empty_correct_logs"}

    merged_df, stats, _ = merge_log_records(
        pd.DataFrame(columns=LOG_COLUMNS), correct_logs
    )

    # 5. 写 CSV（覆盖前备份原日志库，误清空时可回滚）
    os.makedirs(os.path.dirname(rag_config.log_path), exist_ok=True)
    if os.path.exists(rag_config.log_path):
        backup = rag_config.log_path + f".bak_{time.strftime('%Y%m%d_%H%M%S')}"
        shutil.copy(rag_config.log_path, backup)
        logger.info("[初始化] 原日志库已备份: %s", backup)
        print(f"原日志库已备份: {backup}")
    merged_df.to_csv(rag_config.log_path, index=False, encoding="utf-8")
    log_manager.log_df = merged_df

    # 6. 重建向量库
    log_manager.reload_to_vector_db()

    elapsed = time.time() - start
    logger.info("初始化完成: 预测 %d | 正确 %d | 入库 %d | 耗时 %.1f 秒",
                len(logs), len(correct_logs), len(merged_df), elapsed)
    print(f"✅ 初始化完成: 预测 {len(logs)} | 正确 {len(correct_logs)} | "
          f"入库 {len(merged_df)} | 耗时 {elapsed:.1f} 秒")
    return {"total": len(logs), "correct_count": len(correct_logs),
            "final_count": len(merged_df), "elapsed_sec": elapsed}


def main():
    parser = argparse.ArgumentParser(description="隶属度日志初始化：只保留预测正确的会话记录")
    parser.add_argument("--csv", default="agent/dataset_split/test.csv")
    parser.add_argument("--max-rows", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=100, help="预测并发线程数")
    parser.add_argument("--progress-interval", type=int, default=10,
                        help="每完成多少条输出一次进度（默认 100）")
    parser.add_argument("--force", action="store_true", help="跳过确认，直接备份并重建")
    args = parser.parse_args()

    # 注意：不能用 force_full_reload=True —— 参数求值先于 run_init 执行，
    # _init_force_reload 会先用空 DataFrame 截断旧日志，导致 run_init 的备份拿到截断文件。
    # run_init 内部已自行 reload_to_vector_db 全量重建，force_full_reload 冗余。
    run_init(
        csv_path=args.csv,
        max_rows=args.max_rows,
        evaluator=VlmEvaluator(),
        judge=LlmJudge(),
        slice_store=SliceStore(),
        log_manager=LogManager(),
        force=args.force,
        max_workers=args.workers,
        progress_interval=args.progress_interval,
    )


if __name__ == "__main__":
    main()

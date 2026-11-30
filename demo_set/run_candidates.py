# -*- coding: utf-8 -*-
"""演示候选复跑：把 candidates_40.csv 的 40 条走 mainapp 同款 G1 在线链路（Qwen3.8-27B 多模态）。

用途（2026-11-30 答辩演示准备）：
  候选的 correct/cosine 来自 10-02 提示词变更前的评测文件；本脚本用**当前配置**
  （远程公网 qwen3.8-27b + 新提示词 + 隶属度检索）逐条真跑，固化"系统实际输出 +
  检索 trace"，供挑选最终 20 条演示集与预录兜底材料。

运行（**必须** RTX 4060 开发机 + conda 环境 langchaintext，见 CLAUDE.md 最高原则；
图像根目录 C:\\dataset\\SAR-TEXT 须在本机）：

  C:\\ProgramData\\anaconda3\\envs\\langchaintext\\python.exe demo_set\\run_candidates.py
  C:\\ProgramData\\anaconda3\\envs\\langchaintext\\python.exe demo_set\\run_candidates.py --limit 3      # 先冒烟 3 条
  C:\\ProgramData\\anaconda3\\envs\\langchaintext\\python.exe demo_set\\run_candidates.py --only-tag quantitative

输出：demo_set\\run_results.jsonl（追加写、断点续跑：已完成的 (id, question) 自动跳过）
"""
import argparse
import csv
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

_here = Path(__file__).absolute().parent
_root = _here.parent
for _p in (str(_root), str(_root / "agent")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.config_handler import eval_conf          # noqa: E402
from agent_registry import build_agent, MODEL_REGISTRY  # noqa: E402
from tools.agent_tools import rag_rscsv_service     # noqa: E402
from rag.core.config import rag_config              # noqa: E402

MODEL_KEY = "qwen3.8-27b"   # 多模态 G1 条目（agent_registry，2026-11-30 加入）
CAND = _here / "candidates_40.csv"
OUT = _here / "run_results.jsonl"
IMAGE_BASE = (eval_conf.get("paths") or {}).get("image_base_path", r"C:\dataset\SAR-TEXT")

_EXT2TYPE = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
             "bmp": "image/bmp", "tif": "image/tiff", "tiff": "image/tiff", "gif": "image/gif"}


def image_type(path: str) -> str:
    return _EXT2TYPE.get(Path(path).suffix.lower().lstrip("."), "image/png")


def load_done() -> set:
    done = set()
    if OUT.exists():
        with open(OUT, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done.add((r["id"], r["question"]))
                except Exception:
                    continue
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="本次最多跑几条（0=全部剩余）")
    ap.add_argument("--only-tag", default="", help="只跑指定 tag（port_ship/region_func/quantitative/other）")
    args = ap.parse_args()

    assert MODEL_KEY in MODEL_REGISTRY, f"注册表缺 {MODEL_KEY}（2026-11-30 应已加入多模态条目）"
    assert MODEL_REGISTRY[MODEL_KEY]["supports_image"], f"{MODEL_KEY} 必须是多模态条目"

    rows = []
    with open(CAND, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if args.only_tag and r["tag"] != args.only_tag:
                continue
            rows.append(r)
    done = load_done()
    todo = [r for r in rows if (r["id"], r["question"]) not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"候选 {len(rows)} 条，已完成 {len(rows) - len([r for r in rows if (r['id'], r['question']) in done])}，"
          f"本次跑 {len(todo)} 条；图像根目录: {IMAGE_BASE}")
    if not todo:
        return

    agent = build_agent(MODEL_KEY)
    params = {"fit_threshold": rag_config.fit_threshold, "slice_k": rag_config.slice_k}
    print(f"检索参数（与 mainapp 默认一致）: {params}")

    for i, row in enumerate(todo, 1):
        img_path = os.path.join(IMAGE_BASE, row["image"].lstrip("/"))
        image_missing = not os.path.exists(img_path)
        img_file = None
        prev_trace = agent.get_last_trace()
        t0 = time.time()
        text, error = "", None
        try:
            if image_missing:
                print(f"[{i}/{len(todo)}] ⚠️ 图像缺失 {img_path}，退化为纯文本跑")
            else:
                img_file = open(img_path, "rb")
                img_file.type = image_type(img_path)
            rag_rscsv_service.set_runtime_params(**params)
            chunks = []
            for chunk in agent.execute_stream(row["question"], image_file=img_file, history=[]):
                chunks.append(chunk)
            text = "".join(chunks)
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            print(f"[{i}/{len(todo)}] ❌ 执行出错: {error}")
        finally:
            rag_rscsv_service.clear_runtime_params()
            if img_file is not None:
                try:
                    img_file.close()
                except Exception:
                    pass
        # trace：与 mainapp 同判（mainapp.py:419-446）——提问前留底，本轮对象未变=未新增检索
        latest = agent.get_last_trace()
        rec = {
            "tag": row["tag"], "id": row["id"], "image": row["image"],
            "question": row["question"], "answer_gold": row["answer"],
            "archived_predicted": row["predicted"], "archived_cosine": row["cosine"],
            "live_predicted": text, "error": error,
            "image_missing": image_missing,
            "latency_ms": round((time.time() - t0) * 1000),
            "trace": asdict(latest) if (latest is not None and latest is not prev_trace) else None,
        }
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        dec = (rec["trace"] or {}).get("decision")
        mu = ((rec["trace"] or {}).get("membership") or {}).get("max_membership")
        mu_s = f" μmax={mu:.4f}" if isinstance(mu, float) else ""
        ok = "✅" if not error else "❌"
        print(f"[{i}/{len(todo)}] {ok} {row['tag']} | {row['id']} | {dec}{mu_s} | "
              f"{rec['latency_ms']}ms | 答案 {len(text)} 字")
    print(f"\n完成。结果: {OUT}")


if __name__ == "__main__":
    main()

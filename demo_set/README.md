# 答辩演示集（2026-11-30 启动）

为 12-07 答辩现场演示准备：从 5000 条验证集中挑"效果好"的样本，固化系统实际输出，供演示脚本与预录兜底。

## 文件

| 文件 | 说明 |
|---|---|
| `candidates_40.csv` | 40 条候选（tag/id/image/question/answer/predicted/cosine），utf-8-sig |
| `run_candidates.py` | 40 条复跑脚本（mainapp 同款 G1 链路，Qwen3.8-27B 多模态条目） |
| `run_results.jsonl` | 复跑结果（脚本生成，追加写、可断点续跑；含 live_predicted + 完整检索 trace） |

## 候选来源与筛选口径

- 来源：`archive\_backup-qwen38preP-20261002_230626\qwen38-27b\agent-text-qwen38-27b\20260929_045928\agent-text-qwen38-27b_val_benchmark_latest.csv`
  （Qwen3.8-27B + G1 全链路 5000 条逐条评测，自包含 gold+预测+correct+cosine）
- 筛选：`correct==1`（doubao 判题答对，共 2981 条）+ 预测非空且长度 20~3000 字 + 按 §7.6 三场景分桶各取 cosine top-10（同图最多 2 条）
- ⚠️ 该评测为 **10-02 提示词变更 + 开思考模式之前**的行为，故必须用当前配置复跑确认（`run_candidates.py`）

## 复跑（RTX 4060 开发机，langchaintext 环境，图像根目录 `C:\dataset\SAR-TEXT` 须在本机）

```bat
C:\ProgramData\anaconda3\envs\langchaintext\python.exe demo_set\run_candidates.py --limit 3   :: 先冒烟 3 条
C:\ProgramData\anaconda3\envs\langchaintext\python.exe demo_set\run_candidates.py             :: 全部
```

复跑时重点核对（决定最终 20 条的去留）：
1. `trace.decision == "membership_hit"`（演示要看到"隶属度命中"，不是降级）
2. `live_predicted` 质量 ≥ 存档 `archived_predicted`（提示词变更后的实际表现）
3. 无 error、latency 正常（首 token ≤2s 量级）

## 下一步（复跑完成后）

1. 从 `run_results.jsonl` 里锁最终 **20 条**：按 tag 分层（port_ship / region_func / quantitative / other 各 4-5 条），优先"补全前后对比明显 + μ 高 + 答案完整"
2. 生成最终演示集文件（问题 + 图 + gold + 实际输出 + 点评），并把 20 张图从 `C:\dataset\SAR-TEXT` 拷到演示目录
3. 预录的 20 条输出同时作为现场掉线兜底材料（Q1 双保险）

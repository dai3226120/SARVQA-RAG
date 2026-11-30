# SARVQA-RAG 项目约定（最高原则）

## ⚠️ 最高原则：运行必须使用 conda 环境 langchaintext

**本项目任何脚本/评测/实验运行（包括但不限于 `benchmark/main_eval.py`、`archive/tmp-scripts/*.py`、agent 测试），一律使用 conda 环境 `langchaintext` 的 python 解释器执行：**

```
C:\ProgramData\anaconda3\envs\langchaintext\python.exe
```

**禁止使用 base 环境（`C:\ProgramData\anaconda3\python.exe`）或其它环境运行本项目。**

### 原因
- 本项目依赖 `BAAI/bge-m3` embedding 模型（`config/model.yml` 的 `huggingface_embedding_model_name`），必须 GPU 推理
- base 环境的 torch 无 CUDA，bge-m3 会退化为 CPU 推理 → 评估/检索速度慢 10 倍以上，且并发时 CPU 满载导致整体结果不可信
- `langchaintext` 环境：Python 3.14.4，torch 2.11.0+cu130（CUDA 可用，RTX 4060 Laptop GPU），依赖齐全

### 验证方式
```bash
C:/ProgramData/anaconda3/envs/langchaintext/python.exe -c "import torch; print(torch.cuda.is_available())"  # 必须为 True
```

### 历史教训（2026-08-17）
- 用 base 环境跑 sargpt 六模式消融实验，bge-m3 CPU 推理导致评估阶段每个模式多花 20+ 分钟、总耗时翻倍
- **仅 `sargpt` (G0) 模式无 embedding 依赖，结果可用；其余 agent 模式（G1/rscsv/wok/knowledge/wof）全部作废重跑**
- 重跑后的有效结果以 `archive/tmp-scripts/sargpt_ablation_logs/` 中时间戳晚于 2026-08-17 04:30 的为准

## 其它约定
- 远程模型服务：SSH `ssh -p 33402 root@i-1.gpushare.com`（A100-40GB，vLLM 部署 sargpt）
- 评测并发 `MAX_WORKERS=20`（2026-08-17 实测：SAR-GPT 链路 10.64 req/s、DeepSeek 链路 9.26 req/s，均为 20 并发峰值）
- agent 模式 main_eval.py 跑完后进程可能因非 daemon 线程挂起不退出（embedding/网络池），需用 psutil 按命令行匹配后 kill（见 `archive/tmp-scripts/monitor_hang_kill.py`）

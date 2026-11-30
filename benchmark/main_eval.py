"""
SAR-VQA 主评估脚本 - 统一调用入口
通过 config / core / models 三个包实现预测→评估→分析流水线
"""

# Windows 下 pyarrow(pandas 间接依赖) 先加载会导致 ortools DLL 加载失败(WinError 127)。
# 必须先于 pandas 导入 k_means_constrained，让 ortools 扩展 DLL 先进入进程。
import k_means_constrained  # noqa: F401

import os
import sys
import datetime

# 确保项目根目录在 sys.path 中（bootstrap 阶段必须用 __file__ 推导，之后统一走 path_tool）
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from utils.path_tool import get_project_root, get_abs_path

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use('Agg')

try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    pass

# ---- 新模块导入 ----
import config as cfg
from core import (
    process_vqa_data,
    create_process_row_func,
    Benchmarker,
    ResultAnalyzer,
    patch_plt_show_for_save,
    update_excel_summary,
)
from models import (
    doubao_client,
    internvl_client,
    internvl2_5_8b_client,
    internvl3_8b_client,
    rshyre_client,
    uhrbat_client,
    geovista_client,
    qwen25vl_3b_client,
    qwen25vl_7b_client,
    longva_7b_client,
    qwen38_27b_client,
    deepseek_flash_client,
    doubao_agent_client,
    doubao_agent_knowledge_client,
    internvl_agent_client,
    internvl_agent_knowledge_client,
    doubao_agent_rscsv_client,
    doubao_agent_wof_client,
    doubao_agent_wok_client,
    internvl_agent_rscsv_client,
    internvl_agent_wof_client,
    internvl_agent_wok_client,
    qwen37_plus_client,
    tinygptv_client,
    tinygptv_agent_client,
    tinygptv_agent_rscsv_client,
    sargpt_client,
    geochat_client,
    skyeyegpt_client,
    imagerag_client,
    minigpt4_client,
    minigptv2_client,   # MiniGPT-v2 官方 stage3（SkyEyeGPT 基座对照）
    vlm_agent_clients,
    llm_text_clients,
    VLM_AGENT_VARIANTS,
    LLM_TEXT_VARIANTS,
)
from utils.print_utils import print_separator


# ====================== 模型映射配置 ======================
# 每个 MODEL_KEY 对应：客户端实例 / 调用函数 / 文件标签
# 模型类型：
#     - doubao-seed: 普通Doubao模型
#     - internVL: 普通InternVL模型
#     - agent-text-doubao-seed: 文本Doubao模型（第一步 agent = Doubao-Seed-2.0-mini）
#     - agent-text-doubao-seed_rscsv: 文本Doubao模型（RSCSV）
#     - agent-text-internVL: 文本InternVL模型（第一步 agent = doubao-1-5-lite 收 RAG → internvl3.5-8b 视觉回答）
#     - agent-text-internVL_knowledge: 文本InternVL模型（仅阶段0 知识库检索，mainagent_internVL_knowledge）
#     - agent-text-internVL_rscsv: 文本InternVL模型（RSCSV）
#     - tinygptv: TinyGPT-V/SAR-GPT（vLLM 部署，公网端点与 InternVL 相同）
#     - geochat: GeoChat-7B（LLaVA-1.5 架构，同服务端；部署见《GeoChat部署指南》）
#     - agent-text-tinygptv: TinyGPT-V Agent（第一步 agent = doubao-1-5-lite 收 RAG → tinygptv 视觉回答）
#     - agent-text-tinygptv_rscsv: TinyGPT-V Agent（RSCSV 切片检索）
#     - sargpt: 普通SAR-GPT模型（vLLM 部署，同端点）
#     - skyeyegpt: SkyEyeGPT（MiniGPT-v2 架构，OpenAI 兼容 API 服务端，公网端点同 InternVL；部署见《SkyEyeGPT部署指南》）
#     - imagerag: ImageRAG（InternVL2.5-8B+LoRA，vLLM 部署，公网端点同 InternVL；部署见《ImageRAG部署指南》）


# MODEL_KEY = "doubao-seed"                        # 普通Doubao模型                                                         (G0)
# MODEL_KEY = "agent-text-doubao-seed"             # 知识库检索+隶属度混合检索+格式化输出       （阶段0+1+2）                    （G1）              （mainagent）
# MODEL_KEY = "agent-text-doubao-seed_rscsv"       # 知识库检索+全量切片检索+格式化输出         （阶段0+1（降级）+2）             （G1降级无隶属度）   （mainagent_rscsv）
# MODEL_KEY = "agent-text-doubao-seed_wok"         # 隶属度混合检索+格式化输出                 （阶段1+2）                      （-Prior）          （mainagent_wok）
# MODEL_KEY = "agent-text-doubao-seed_knowledge"   # 知识库检索+格式化输出                     （阶段0+2）                      （-Example）        （mainagent_knowledge）
# MODEL_KEY = "agent-text-doubao-seed_wof"         # 知识库检索+隶属度混合检索                 （阶段0+1）                      （-Format）         （mainagent_wof）


# MODEL_KEY = "internVL"                        # 普通InternVL模型                                                         (G0)
# MODEL_KEY = "agent-text-internVL"             # 知识库检索+隶属度混合检索+格式化输出       （阶段0+1+2）                    （G1）              （mainagent_internVL）
# MODEL_KEY = "agent-text-internVL_rscsv"       # 知识库检索+全量切片检索+格式化输出         （阶段0+1（降级）+2）             （G1降级无隶属度）   （mainagent_internVL_rscsv）
# MODEL_KEY = "agent-text-internVL_wok"         # 隶属度混合检索+格式化输出                 （阶段1+2）                      （-Prior）          （mainagent_internVL_wok）
# MODEL_KEY = "agent-text-internVL_knowledge"   # 知识库检索+格式化输出                     （阶段0+2）                      （-Example）        （mainagent_internVL_knowledge）
# MODEL_KEY = "agent-text-internVL_wof"         # 知识库检索+隶属度混合检索                 （阶段0+1）                      （-Format）         （mainagent_internVL_wof）
# ⚠️ internVL agent 系列第一步工具调用 agent 统一为 doubao-1-5-lite-32k-250115（ARK 火山方舟，纯文本收 RAG，
#    MAX_WORKERS=20 为吞吐峰值），第二步视觉模型 internvl3.5-8b 多模态最终回答（与下方 sargpt 系列同构）。

# MODEL_KEY = "qwen37-plus"

# MODEL_KEY = "sargpt"                           # 普通SAR-GPT模型                                                          (G0)
# ⚠️ sargpt 服务端 max-model-len=2600（图片34+模板17≈51 固定，文本预算~2549）。
# ⚠️ 所有 agent 系列（internVL / tinygptv）第一步工具调用 agent 统一为 doubao-1-5-lite-32k-250115
#    （纯文本收 RAG，MAX_WORKERS=20 为吞吐峰值）；原 deepseek-v4-flash 已停用（配置保留备用）。

MODEL_KEY = "sargpt"                           # 普通SAR-GPT模型                                                          (G0)
# ⚠️ 2026-09-15：sargpt 当前**不可运行**（SAR-GPT.pth 权重不在 gpushare i-1 上，且原端点 i-2
#    实例已回收）→ 保持本默认值直接跑 main_eval 会连接失败。跑可发布模型时用环境变量指定：
#        MODEL_KEY=imagerag python benchmark/main_eval.py
#    可发布清单见 config/model.yml 的部署模型段。
# 支持环境变量覆盖（不设时行为与改前完全一致）；gpushare 批量评测即靠它逐个切换模型，
# 见 archive/tmp-scripts/gpushare/batch_eval.py
MODEL_KEY = os.environ.get("MODEL_KEY", MODEL_KEY)

# MODEL_KEY = "skyeyegpt"       # SkyEyeGPT（MiniGPT-v2 架构，OpenAI 兼容服务端；部署见《SkyEyeGPT部署指南》）

# MODEL_KEY = "geochat"       # GeoChat-7B（LLaVA-1.5；服务端切换模型后选用）

# MODEL_KEY = "imagerag"  # ImageRAG（InternVL2.5-8B+LoRA，vLLM；部署见《ImageRAG部署指南》）

# ====================== 流水线模式配置 ======================
# 可选模式:
#   "full"   : 预测 + 评估 + 分析（完整流水线，结束后更新 Excel 统计表）
#   "eval"   : 评估 + 分析（跳过预测，需引用之前的预测结果）
#   "analyze": 仅分析（跳过预测与评估，需引用之前的评估结果）
PIPELINE_MODE = "full"
RESULT_TIMESTAMP = ""  # eval/analyze 必填：引用 RESULT_DIR/<模型类型>/<文件标签>/<时间戳>/ 下的历史结果

_PIPELINE_MODES = ("full", "eval", "analyze")


_MODEL_REGISTRY = {
    "doubao-seed": {
        "model_type": cfg.ModelType.DOUBAO,
        "file_tag": cfg.get_file_tag(cfg.ModelType.DOUBAO),
        "client": doubao_client,
        "api_call": doubao_client.call,
        "is_agent": False,
    },
    "internVL": {
        "model_type": cfg.ModelType.INTERNVL,
        "file_tag": cfg.get_file_tag(cfg.ModelType.INTERNVL),
        "client": internvl_client,
        "api_call": internvl_client.call,
        "is_agent": False,
    },
    # ---- vLLM/OpenAI 兼容部署模型（tinygptv / geochat / skyeyegpt / imagerag / sargpt 已发布）----
    # ⚠️ 用法：测试时把上方 MODEL_KEY 改为 "tinygptv" / "geochat" / "skyeyegpt" / "imagerag" / "sargpt" 即可。
    "tinygptv": {
        "model_type": cfg.ModelType.TINYGPTV,
        "file_tag": cfg.get_file_tag(cfg.ModelType.TINYGPTV),
        "client": tinygptv_client,
        "api_call": tinygptv_client.call,
        "is_agent": False,
    },
    # ---- SAR-GPT（TinyGPT-V 同架构，vLLM；服务端 max-model-len=2600，见部署指南）----
    "sargpt": {
        "model_type": cfg.ModelType.SARGPT,
        "file_tag": cfg.get_file_tag(cfg.ModelType.SARGPT),
        "client": sargpt_client,
        "api_call": sargpt_client.call,
        "is_agent": False,
    },
    # ---- TinyGPT-V Agent 变体（与 internVL 的 agent 模式同构；不改 InternVL 任何配置）----
    "agent-text-tinygptv": {
        "model_type": cfg.ModelType.AGENT_TINYGPTV,
        "file_tag": cfg.get_file_tag(cfg.ModelType.AGENT_TINYGPTV),
        "client": tinygptv_agent_client,
        "api_call": tinygptv_agent_client.call,
        "is_agent": True,
    },
    "agent-text-tinygptv_rscsv": {
        "model_type": cfg.ModelType.AGENT_TINYGPTV,
        "file_tag": "agent-text-tinygptv_rscsv",
        "client": tinygptv_agent_rscsv_client,
        "api_call": tinygptv_agent_rscsv_client.call,
        "is_agent": True,
    },
    "geochat": {
        "model_type": cfg.ModelType.GEOCHAT,
        "file_tag": cfg.get_file_tag(cfg.ModelType.GEOCHAT),
        "client": geochat_client,
        "api_call": geochat_client.call,
        "is_agent": False,
    },
    "skyeyegpt": {
        "model_type": cfg.ModelType.SKYEYEGPT,
        "file_tag": cfg.get_file_tag(cfg.ModelType.SKYEYEGPT),
        "client": skyeyegpt_client,
        "api_call": skyeyegpt_client.call,
        "is_agent": False,
    },
    "imagerag": {
        "model_type": cfg.ModelType.IMAGERAG,
        "file_tag": cfg.get_file_tag(cfg.ModelType.IMAGERAG),
        "client": imagerag_client,
        "api_call": imagerag_client.call,
        "is_agent": False,
    },
    # ---- MiniGPT-4 v2 stage3（与 SkyEyeGPT 同一 openai_server.py，仅权重/配置不同）----
    "minigpt4": {
        "model_type": cfg.ModelType.MINIGPT4,
        "file_tag": cfg.get_file_tag(cfg.ModelType.MINIGPT4),
        "client": minigpt4_client,
        "api_call": minigpt4_client.call,
        "is_agent": False,
    },
    # ---- MiniGPT-v2 官方 stage3（SkyEyeGPT 的**基座对照**；同一服务端，端点 8918）----
    "minigptv2": {
        "model_type": cfg.ModelType.MINIGPTV2,
        "file_tag": cfg.get_file_tag(cfg.ModelType.MINIGPTV2),
        "client": minigptv2_client,
        "api_call": minigptv2_client.call,
        "is_agent": False,
    },
    "agent-text-doubao-seed": {
        "model_type": cfg.ModelType.DOUBAO,
        "file_tag": "agent-text-doubao-seed-2-0-mini",
        "client": doubao_agent_client,
        "api_call": doubao_agent_client.call,
        "is_agent": True,
    },
    "agent-text-doubao-seed_knowledge": {
        "model_type": cfg.ModelType.DOUBAO,
        "file_tag": "agent-text-doubao-seed-2-0-mini_knowledge",
        "client": doubao_agent_knowledge_client,
        "api_call": doubao_agent_knowledge_client.call,
        "is_agent": True,
    },
    "agent-text-doubao-seed_rscsv": {
        "model_type": cfg.ModelType.DOUBAO,
        "file_tag": "agent-text-doubao-seed-2-0-mini_rscsv",
        "client": doubao_agent_rscsv_client,
        "api_call": doubao_agent_rscsv_client.call,
        "is_agent": True,
    },
    "agent-text-doubao-seed_wof": {
        "model_type": cfg.ModelType.DOUBAO,
        "file_tag": "agent-text-doubao-seed-2-0-mini_wof",
        "client": doubao_agent_wof_client,
        "api_call": doubao_agent_wof_client.call,
        "is_agent": True,
    },
    "agent-text-doubao-seed_wok": {
        "model_type": cfg.ModelType.DOUBAO,
        "file_tag": "agent-text-doubao-seed-2-0-mini_wok",
        "client": doubao_agent_wok_client,
        "api_call": doubao_agent_wok_client.call,
        "is_agent": True,
    },
    "agent-text-internVL": {
        "model_type": cfg.ModelType.INTERNVL,
        "file_tag": "agent-text-internVL3_5-8b",
        "client": internvl_agent_client,
        "api_call": internvl_agent_client.call,
        "is_agent": True,
    },
    "agent-text-internVL_knowledge": {
        "model_type": cfg.ModelType.INTERNVL,
        "file_tag": "agent-text-internvl3-5-8b_knowledge",
        "client": internvl_agent_knowledge_client,
        "api_call": internvl_agent_knowledge_client.call,
        "is_agent": True,
    },
    "agent-text-internVL_rscsv": {
        "model_type": cfg.ModelType.INTERNVL,
        "file_tag": "agent-text-internvl3-5-8b_rscsv",
        "client": internvl_agent_rscsv_client,
        "api_call": internvl_agent_rscsv_client.call,
        "is_agent": True,
    },
    "agent-text-internVL_wof": {
        "model_type": cfg.ModelType.INTERNVL,
        "file_tag": "agent-text-internvl3-5-8b_wof",
        "client": internvl_agent_wof_client,
        "api_call": internvl_agent_wof_client.call,
        "is_agent": True,
    },
    "agent-text-internVL_wok": {
        "model_type": cfg.ModelType.INTERNVL,
        "file_tag": "agent-text-internvl3-5-8b_wok",
        "client": internvl_agent_wok_client,
        "api_call": internvl_agent_wok_client.call,
        "is_agent": True,
    },
    "qwen37-plus": {
        "model_type": cfg.ModelType.QWEN37_PLUS,
        "file_tag": cfg.get_file_tag(cfg.ModelType.QWEN37_PLUS),
        "client": qwen37_plus_client,
        "api_call": qwen37_plus_client.call,
        "is_agent": False,
    },
    # ---- InternVL2.5-8B / InternVL3-8B G0（2026-09-19 新增；包装同 InternVL(G0)：DEFAULT_PROMPT）----
    "internvl2_5-8b": {
        "model_type": cfg.ModelType.INTERNVL2_5_8B,
        "file_tag": cfg.get_file_tag("internvl2_5-8b"),
        "client": internvl2_5_8b_client,
        "api_call": internvl2_5_8b_client.call,
        "is_agent": False,
    },
    # ---- 2026 年论文模型 G0（2026-09-22 新增；包装同 InternVL(G0)：DEFAULT_PROMPT）----
    # 来源与筛选依据见 benchmark/models/paper2026.py 顶部注释
    "rs-hyre-r1": {
        "model_type": cfg.ModelType.RSHYRE,
        "file_tag": cfg.get_file_tag("rs-hyre-r1"),
        "client": rshyre_client,
        "api_call": rshyre_client.call,
        "is_agent": False,
    },
    "geovista": {
        "model_type": cfg.ModelType.GEOVISTA,
        "file_tag": cfg.get_file_tag("geovista"),
        "client": geovista_client,
        "api_call": geovista_client.call,
        "is_agent": False,
    },
    # ---- 基座对照（2026-09-22 用户要求）----
    "qwen25vl-3b": {
        "model_type": cfg.ModelType.QWEN25VL_3B,
        "file_tag": cfg.get_file_tag("qwen25vl-3b"),
        "client": qwen25vl_3b_client,
        "api_call": qwen25vl_3b_client.call,
        "is_agent": False,
    },
    "qwen25vl-7b": {
        "model_type": cfg.ModelType.QWEN25VL_7B,
        "file_tag": cfg.get_file_tag("qwen25vl-7b"),
        "client": qwen25vl_7b_client,
        "api_call": qwen25vl_7b_client.call,
        "is_agent": False,
    },
    "longva-7b": {
        "model_type": cfg.ModelType.LONGVA_7B,
        "file_tag": cfg.get_file_tag("longva-7b"),
        "client": longva_7b_client,
        "api_call": longva_7b_client.call,
        "is_agent": False,
    },
    # ---- 2026-09-23 通用大模型对照（与 Doubao 同列；端点 8890）----
    "qwen38-27b": {
        "model_type": cfg.ModelType.QWEN38_27B,
        "file_tag": cfg.get_file_tag("qwen38-27b"),
        "client": qwen38_27b_client,
        "api_call": qwen38_27b_client.call,
        "is_agent": False,
    },
    # ---- 2026-10-03 用户要求加入：DeepSeek 公网 API 大模型对照 ----
    # 推理模型：content 与 reasoning_content 分离返回，content 是干净答案（实测）。
    # max_tokens 见 model.yml（2048），低于此值 reasoning 会吃光预算导致 content 为空。
    "deepseek-flash": {
        "model_type": cfg.ModelType.DEEPSEEK_FLASH,
        "file_tag": cfg.get_file_tag("deepseek-flash"),
        "client": deepseek_flash_client,
        "api_call": deepseek_flash_client.call,
        "is_agent": False,
    },
    "uhr-bat": {
        "model_type": cfg.ModelType.UHRBAT,
        "file_tag": cfg.get_file_tag("uhr-bat"),
        "client": uhrbat_client,
        "api_call": uhrbat_client.call,
        "is_agent": False,
    },
    "internvl3-8b": {
        "model_type": cfg.ModelType.INTERNVL3_8B,
        "file_tag": cfg.get_file_tag("internvl3-8b"),
        "client": internvl3_8b_client,
        "api_call": internvl3_8b_client.call,
        "is_agent": False,
    },

}


def _register_variant_models(registry: dict) -> None:
    """登记视觉模型 agent 变体矩阵与纯文本对照臂（键/结果目录由 models.main_agent 的单一事实源生成）

    - 视觉模型变体（agent-text-<模型>[_knowledge|_rscsv|_wof|_wok|_backend]）→ agent/mainagent_vlm.py
    - 纯文本对照臂（llm-direct / llm-rag，doubao-1.5-lite 不看图）→ agent/mainagent_llm.py
    file_tag 逐条登记在 config/eval.yml 的 file_tags（与 MODEL_KEY 同名），
    这样结果文件名就能直接读出"哪个模型 × 哪个变体"。
    """
    clients = {**vlm_agent_clients, **llm_text_clients}
    for key, model_type in (*VLM_AGENT_VARIANTS, *LLM_TEXT_VARIANTS):
        client = clients[key]
        registry[key] = {
            "model_type": model_type,
            "file_tag": cfg.get_file_tag(key),
            "client": client,
            "api_call": client.call,
            "is_agent": True,
        }


_register_variant_models(_MODEL_REGISTRY)

# ====================== 数据集与路径配置 ======================
# DATASET_TAG 支持环境变量覆盖（2026-09-25 加，用于在**不切换 val.csv** 的前提下
# 评测新增数据集，例如 jl1_val：读 dataset_split/jl1_val.csv）。
# ⚠️ 不设该变量时行为与改前**完全一致**（默认 "val"），故对存量评测无影响。
DATASET_TAG = os.environ.get("DATASET_TAG", "val")
IMAGE_BASE_PATH = cfg.path_config.IMAGE_BASE_PATH

# ====================== 数据处理参数（可在此处直接修改）======================
# 以下三项支持环境变量覆盖（仅用于临时冒烟测试/提速，不设时行为与改前完全一致）
MAX_PROCESS_ROWS = int(os.environ.get("MAX_PROCESS_ROWS", 5000))
START_ROW = int(os.environ.get("START_ROW", 0))
MAX_WORKERS = 20        # 2026-08-17 实测 agent 链路峰值档（SAR-GPT 10.64 req/s）；G0 纯模型模式可临时调大提速
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", MAX_WORKERS))
                  # 40+ 略降（7.05/6.63）但零 429 零失败；SAR-GPT（第二步）可扛 80+（吞吐上限 ~12 req/s）；
                  # 整条链路瓶颈在第一步 agent（7.5 req/s）→ 20 并发为峰值档；
                  # ⚠️ 第一步已全部换 doubao-1-5-lite（ARK），限流行为可能不同，20 并发为保守起点；
                  # G0 纯 SAR-GPT 模式可临时调大到 40 提速
# 评估阶段并发。⚠️ 注释里"无 API 限流"是错的：每行都要调一次 doubao 判题
# （benchmarker.py 的 call_chat_api → correct 列），所以这个值直接决定 ARK 的 RPM 压力。
# 2026-09-21 实测：_post 系列（每行 2 次 doubao：加工 + 判题）在 100 并发 × 2 判题进程
# = ~200 并发下，ARK 持续返回 429 RateLimitExceeded.EndpointRPMExceeded，
# 导致 correct 列**整列落空**（cosine/ROUGE 是本地算的，不受影响，所以极易漏看）。
# 改为环境变量可覆盖，便于按 ARK 配额调低。
BENCH_MAX_WORKERS = int(os.environ.get("BENCH_MAX_WORKERS", 100))
API_MAX_RETRIES = 3    # API 调用失败重试次数（连接断开/限流/502 等，对所有 MODEL_KEY 生效；0 不重试）
API_RETRY_DELAY = 2.0  # 重试间隔（秒）
BATCH_SAVE_THRESHOLD = 100
PROGRESS_INTERVAL = MAX_WORKERS  # 调用进度打印间隔（条）：每完成 N 条打印一行进度

# ====================== 分析参数 ======================
CONFIDENCE_THRESHOLD = cfg.analysis_config.CONFIDENCE_THRESHOLD
TARGET_METRICS = cfg.analysis_config.TARGET_METRICS


# ====================== 流水线模式解析与校验 ======================
def _print_available_timestamps(base_dir: str):
    """打印 base_dir 下可用的历史运行时间戳目录（供用户修正 RESULT_TIMESTAMP）"""
    if not os.path.isdir(base_dir):
        print(f"   目录不存在: {base_dir}")
        return
    timestamps = sorted(
        (d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))),
        reverse=True,
    )
    if timestamps:
        print(f"   可用历史时间戳: {timestamps}")
    else:
        print(f"   目录 {base_dir} 下没有历史运行目录")


def resolve_pipeline_mode(model_type: str, file_tag: str):
    """校验并解析流水线模式配置。

    返回 (mode, ref_file):
        - mode 为 "full" / "eval" / "analyze"
        - ref_file 为 eval/analyze 模式下引用的历史结果文件，full 模式下为 None
    校验失败时打印错误信息并返回 None（调用方应终止流程）。
    """
    if PIPELINE_MODE not in _PIPELINE_MODES:
        print(f"❌ 无效的 PIPELINE_MODE: {PIPELINE_MODE}（可选: {' / '.join(_PIPELINE_MODES)}）")
        return None

    if PIPELINE_MODE == "full":
        return ("full", None)

    # eval / analyze 模式：解析引用的历史结果
    base_dir = os.path.join(cfg.path_config.RESULT_DIR, model_type, file_tag)
    if not RESULT_TIMESTAMP:
        print(f"❌ {PIPELINE_MODE} 模式必须指定 RESULT_TIMESTAMP（引用之前某次运行的结果）")
        _print_available_timestamps(base_dir)
        return None

    ref_dir = os.path.join(base_dir, RESULT_TIMESTAMP)
    if not os.path.isdir(ref_dir):
        print(f"❌ 引用目录不存在: {ref_dir}")
        _print_available_timestamps(base_dir)
        return None

    if PIPELINE_MODE == "eval":
        ref_file = os.path.join(ref_dir, f"{file_tag}_{DATASET_TAG}_predicted_question_latest.csv")
    else:  # analyze
        ref_file = os.path.join(ref_dir, f"{file_tag}_{DATASET_TAG}_benchmark_latest.csv")

    if not os.path.isfile(ref_file):
        print(f"❌ 引用文件不存在: {ref_file}")
        files = os.listdir(ref_dir)
        if files:
            print(f"   目录内可用文件: {files}")
        return None

    return (PIPELINE_MODE, ref_file)


# ====================== 步骤 1：模型预测 ======================
def run_prediction(model_key: str, output_dir: str) -> dict:
    """使用 core.predictor 执行模型预测，返回状态字典"""
    entry = _MODEL_REGISTRY.get(model_key)
    if not entry:
        print(f"❌ 未知模型: {model_key}")
        return {"success": False, "output_file": None, "stats": {}}

    file_tag = entry["file_tag"]
    api_call = entry["api_call"]
    client = entry["client"]
    is_agent = entry.get("is_agent", False)

    print_separator(f"步骤 1/3: 模型预测 ({model_key})")

    csv_input_path = cfg.get_csv_input_path(DATASET_TAG)
    base_filename = cfg.get_base_filename(file_tag, DATASET_TAG)

    print(f"\n📋 预测配置:")
    print(f"   - 模型: {model_key}")
    print(f"   - 文件标签: {file_tag}")
    print(f"   - 输入 CSV: {csv_input_path}")
    print(f"   - 输出目录: {output_dir}")
    print(f"   - 图像路径: {IMAGE_BASE_PATH}")
    print(f"   - 最大行数: {MAX_PROCESS_ROWS} | 起始行: {START_ROW}")
    print(f"   - 最大并发: {MAX_WORKERS} | 批次阈值: {BATCH_SAVE_THRESHOLD}")

    # Agent 模型使用 DEFAULT_PROMPT 计算 IG/ID，并传入 client 以获取 RAG 增强的 IG/ID
    if is_agent:
        process_func = create_process_row_func(
            api_call,
            include_metrics=True,
            prompt_template=cfg.prompt_config.DEFAULT_PROMPT,
            agent_client=client,
            max_retries=API_MAX_RETRIES,
            retry_delay=API_RETRY_DELAY,
        )
    else:
        process_func = create_process_row_func(
            api_call,
            include_metrics=True,
            prompt_template=cfg.prompt_config.DEFAULT_PROMPT,
            max_retries=API_MAX_RETRIES,
            retry_delay=API_RETRY_DELAY,
        )

    print_separator(char="-")

    try:
        result_df = process_vqa_data(
            process_func=process_func,
            csv_input_path=csv_input_path,
            result_dir=output_dir,
            base_filename=base_filename,
            image_base_path=IMAGE_BASE_PATH,
            use_timestamp=False,
            max_rows=MAX_PROCESS_ROWS,
            max_workers=MAX_WORKERS,
            start_row=START_ROW,
            batch_save_threshold=BATCH_SAVE_THRESHOLD,
            progress_interval=PROGRESS_INTERVAL,
        )

        if result_df is not None:
            # 注：client.print_stats() 的输出已统一移动到流程末尾的"统计指标汇总"中展示
            client_stats = client.get_stats() if hasattr(client, 'get_stats') else {}
            retrieval_stats = client.get_retrieval_latency_stats() if hasattr(client, 'get_retrieval_latency_stats') else {}
            membership_stats = client.get_rag_rscsv_membership_stats() if hasattr(client, 'get_rag_rscsv_membership_stats') else None
            output_file = os.path.join(output_dir, f"{base_filename}_latest.csv")
            print(f"✅ 模型预测完成")
            return {
                "success": True,
                "output_file": output_file,
                "stats": {
                    "total_rows": len(result_df),
                    **client_stats,
                },
                "retrieval_stats": retrieval_stats,
                "membership_stats": membership_stats,
            }
        else:
            print(f"❌ 模型预测返回空结果")
            return {"success": False, "output_file": None, "stats": {}}

    except Exception as e:
        print(f"❌ 模型预测失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return {"success": False, "output_file": None, "stats": {}}


# ====================== 步骤 2：指标评估 ======================
def run_benchmark(file_tag: str, output_dir: str, predicted_csv: str = None) -> dict:
    """使用 core.benchmarker.Benchmarker 执行指标评估，返回状态字典"""
    print_separator(f"步骤 2/3: 指标评估 (FILE_TAG={file_tag})")

    if predicted_csv is None:
        predicted_csv = os.path.join(output_dir, f"{file_tag}_{DATASET_TAG}_predicted_question_latest.csv")

    base_filename = f"{file_tag}_{DATASET_TAG}_benchmark"

    print(f"\n📋 评估配置:")
    print(f"   - 输入: {predicted_csv}")
    print(f"   - 输出目录: {output_dir}")
    print(f"   - 基础文件名: {base_filename}")

    print_separator(char="-")

    try:
        benchmarker = Benchmarker(
            input_csv_path=predicted_csv,
            result_dir=output_dir,
            base_filename=base_filename,
            max_workers=BENCH_MAX_WORKERS,  # 评估并发，见上方数据处理参数区
            print_report=False,  # 统计报告统一在流程末尾汇总展示
        )

        if not benchmarker.check_input_csv_structure():
            print("❌ 输入 CSV 结构检查失败")
            return {"success": False, "output_file": None, "stats": {}}

        output_path = benchmarker.run(use_timestamp=False)
        if output_path:
            stats = {
                "total_rows": len(benchmarker.results),
                "success_count": benchmarker.success_count,
                "failed_count": benchmarker.failed_count,
                "total_time": benchmarker.total_time,
                "success_rate": benchmarker.success_count / len(benchmarker.results) * 100
                if benchmarker.results else 0.0,
            }
            # 计算平均指标
            success_results = [r for r in benchmarker.results if r.get("status") == "success"]
            if success_results:
                import numpy as np
                stats["match_count"] = sum(1 for r in success_results if r.get("correct") in ("1", 1))
                stats["match_rate"] = stats["match_count"] / len(success_results) if success_results else 0
                stats["avg_cosine"] = float(np.mean([r["cosine"] for r in success_results]))
                stats["avg_rouge_l"] = float(np.mean([r["ROUGEL"] for r in success_results]))
                stats["avg_ig"] = float(np.mean([r.get("IG", 0) for r in success_results]))
                stats["avg_id"] = float(np.mean([r.get("ID", 0) for r in success_results]))
            print(f"✅ 指标评估完成 → {output_path}")
            return {"success": True, "output_file": output_path, "stats": stats}
        else:
            print(f"❌ 指标评估失败")
            return {"success": False, "output_file": None, "stats": {}}

    except Exception as e:
        print(f"❌ 指标评估失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return {"success": False, "output_file": None, "stats": {}}


# ====================== 步骤 3：结果分析 ======================
def run_analysis(file_tag: str, output_dir: str, benchmark_csv: str = None) -> dict:
    """使用 core.analyzer.ResultAnalyzer 执行结果分析，返回状态字典"""
    print_separator(f"步骤 3/3: 结果分析 (FILE_TAG={file_tag})")

    plt_save_dir = os.path.join(output_dir, "plots")
    os.makedirs(plt_save_dir, exist_ok=True)
    print(f"📁 图表保存目录: {plt_save_dir}")

    if benchmark_csv is None:
        benchmark_csv = os.path.join(output_dir, f"{file_tag}_{DATASET_TAG}_benchmark_latest.csv")

    print(f"\n📋 分析配置:")
    print(f"   - 输入: {benchmark_csv}")
    print(f"   - 置信度阈值: {CONFIDENCE_THRESHOLD}")
    print(f"   - 目标指标: {TARGET_METRICS}")

    print_separator(char="-")

    # 使用 core.analyzer 提供的图表保存工具
    original_show, plot_counter = patch_plt_show_for_save(plt_save_dir, file_tag)

    try:
        analyzer = ResultAnalyzer(
            csv_path=benchmark_csv,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            target_metrics=TARGET_METRICS,
        )
        results_summary = analyzer.analyze(plot=True, save_dir=plt_save_dir, verbose=False)

        plt.show = original_show
        print(f"\n✅ 结果分析完成")
        print(f"📁 图表已保存至: {plt_save_dir}")
        return {
            "success": True,
            "plots_dir": plt_save_dir,
            "stats": {
                "plot_count": plot_counter[0],
                "avg_pred_tokens": analyzer.avg_pred_tokens,
                "valid_sample_count": len(analyzer.core_df) if analyzer.core_df is not None else 0,
                "correct_rate": float(analyzer.core_df["correct"].mean())
                if analyzer.core_df is not None else 0.0,
            },
            "metrics_avg": analyzer.metrics_avg.to_dict() if analyzer.metrics_avg is not None else {},
            "results_summary": analyzer.results_summary,
        }

    except Exception as e:
        plt.show = original_show
        print(f"❌ 结果分析失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return {"success": False, "plots_dir": None, "stats": {}}


# ====================== 统计指标汇总（统一放到流程最后展示） ======================
def _print_final_stats(pred_result: dict = None, bench_result: dict = None,
                       analysis_result: dict = None):
    """流程末尾统一打印全部统计指标，按 预测→评估→分析 顺序展示。

    各步骤的统计输出会淹没在中间的推理过程日志中，因此统一收集后
    在流程最后集中展示，方便查看对比。
    """
    print_separator("📊 统计指标汇总")

    # ---- 1. 预测统计 ----
    if pred_result and pred_result.get("success"):
        stats = pred_result.get("stats", {})
        print("\n【1. 模型预测统计】")
        print(f"   - 总处理行数: {stats.get('total_rows', 0)}")
        if stats.get("call_count"):
            print(f"   - API 调用次数: {stats['call_count']}"
                  f" | 成功: {stats.get('success_count', 0)} | 失败: {stats.get('failed_count', 0)}")
            print(f"   - API 成功率: {stats.get('success_rate', 0):.2f}%")
            print(f"   - API 总耗时: {stats.get('total_latency', 0):.2f}秒"
                  f" | 平均耗时: {stats.get('avg_latency', 0):.2f}秒/次")
        retrieval_stats = pred_result.get("retrieval_stats") or {}
        if retrieval_stats.get("call_count", 0) > 0:
            print(f"   - RAG 检索次数: {retrieval_stats['call_count']}"
                  f" | 总耗时: {retrieval_stats.get('total_latency', 0):.2f}秒"
                  f" | 平均耗时: {retrieval_stats.get('avg_latency', 0):.2f}秒/次")
        membership_stats = pred_result.get("membership_stats")
        if membership_stats is not None:
            membership_total = membership_stats.get("total_calls", 0)
            if membership_total > 0:
                print(f"   - RSCSV 隶属度检索: 总调用 {membership_total} 次"
                      f" | 命中 {membership_stats.get('hit_calls', 0)} 次"
                      f" | 命中率: {membership_stats.get('hit_rate', 0):.2%}")
            else:
                print("   - RSCSV 隶属度检索: 本运行未执行（调用次数为 0）")

    # ---- 2. 评估统计 ----
    if bench_result and bench_result.get("success"):
        stats = bench_result.get("stats", {})
        total_rows = stats.get("total_rows", 0)
        success_count = stats.get("success_count", 0)
        print("\n【2. 指标评估统计】")
        print(f"   - 总处理行数: {total_rows}"
              f" | 成功: {success_count} | 失败: {stats.get('failed_count', 0)}")
        print(f"   - 处理成功率: {stats.get('success_rate', 0):.2f}%")
        if success_count:
            print(f"   - 语义匹配数: {stats.get('match_count', 0)} | 总成功数: {success_count}")
            print(f"   - 语义匹配率: {stats.get('match_rate', 0):.4f} ({stats.get('match_rate', 0) * 100:.2f}%)")
            print(f"   - 平均余弦相似度: {stats.get('avg_cosine', 0):.4f}")
            print(f"   - 平均 ROUGE-L 分数: {stats.get('avg_rouge_l', 0):.4f}")
            print(f"   - 平均信息增益度 IG: {stats.get('avg_ig', 0):.4f}")
            print(f"   - 平均信息密度 ID: {stats.get('avg_id', 0):.4f}")
        print(f"   - 评估总耗时: {stats.get('total_time', 0):.2f}秒")

    # ---- 3. 分析统计 ----
    if analysis_result and analysis_result.get("success"):
        stats = analysis_result.get("stats", {})
        print("\n【3. 结果分析统计】")
        print(f"   - 有效样本数量: {stats.get('valid_sample_count', 0)}")
        print(f"   - 平均 Token 长度(字符数): {stats.get('avg_pred_tokens', 0):.2f}")
        print(f"   - correct=1 样本占比: {stats.get('correct_rate', 0):.4f}")
        metrics_avg = analysis_result.get("metrics_avg", {})
        if metrics_avg:
            print("   - 各指标全量样本平均值:")
            for metric, value in metrics_avg.items():
                print(f"       {metric:7} 平均值: {value:.6f}")
        results_summary = analysis_result.get("results_summary", {})
        if results_summary:
            conf_percent = CONFIDENCE_THRESHOLD * 100
            baseline = stats.get("correct_rate", 0)
            print(f"   - {conf_percent:.0f}% 置信度阈值计算结果:")
            for metric, res in results_summary.items():
                if res.get("degenerate"):
                    print(f"       {metric:7} 无需阈值（整体正确率 {baseline:.2%} 已达目标 {conf_percent:.0f}%）")
                elif res.get("threshold") is not None:
                    sample_num = res.get('sample', 0)
                    total_num = stats.get('valid_sample_count', 0)
                    sample_pct = sample_num / total_num if total_num > 0 else 0.0
                    print(f"       {metric:7} 阈值: {res['threshold']:.6f}"
                          f" | 实际置信度: {res.get('conf', 0):.2%}"
                          f" | 样本数: {sample_num}"
                          f" | 样本占比: {sample_pct:.2%}")
                else:
                    print(f"       {metric:7} 未找到满足条件的阈值")

    print("\n" + "=" * 80)


# ====================== 主入口 ======================
def main():
    print_separator("SAR-VQA 主评估流程启动")

    entry = _MODEL_REGISTRY.get(MODEL_KEY)
    if not entry:
        print(f"❌ 无效的 MODEL_KEY: {MODEL_KEY}")
        return

    model_type = entry["model_type"]
    file_tag = entry["file_tag"]

    # ---- 校验流水线模式（full/eval/analyze）----
    resolved = resolve_pipeline_mode(model_type, file_tag)
    if resolved is None:
        sys.exit(1)
    mode, ref_file = resolved

    # ---- 生成统一时间戳和输出目录 ----
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(cfg.path_config.RESULT_DIR, model_type, file_tag, timestamp)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n📋 当前配置:")
    mode_desc = {"full": "预测 + 评估 + 分析", "eval": "评估 + 分析（跳过预测）",
                 "analyze": "仅分析（跳过预测与评估）"}[mode]
    print(f"   - 流水线模式: {mode}（{mode_desc}）")
    if ref_file:
        print(f"   - 引用历史结果: {ref_file}")
    print(f"   - 模型: {MODEL_KEY}")
    print(f"   - 模型类型: {model_type}")
    print(f"   - 文件标签: {file_tag}")
    print(f"   - 数据集: {DATASET_TAG}")
    print(f"   - 统一输出目录: {output_dir}")
    print(f"   - 图像路径: {IMAGE_BASE_PATH}")
    print(f"   - 最大行数: {MAX_PROCESS_ROWS} | 起始行: {START_ROW}")
    print(f"   - 最大并发: {MAX_WORKERS} | 批次阈值: {BATCH_SAVE_THRESHOLD}")
    print(f"   - 置信度阈值: {CONFIDENCE_THRESHOLD}")
    print(f"   - 目标指标: {TARGET_METRICS}")

    print_separator(char="-")

    if mode == "full":
        # ---- 三步流水线 ----
        print("\n" + "=" * 80)
        print("🚀 开始执行完整评估流程")
        print("=" * 80)

        pred_result = run_prediction(MODEL_KEY, output_dir)
        if not pred_result["success"]:
            print("❌ 模型预测失败，终止流程")
            update_excel_summary(timestamp, model_type, file_tag, output_dir,
                                 pred_result, {"success": False, "stats": {}},
                                 {"success": False, "stats": {}})
            return
        print("\n" + "=" * 80)

        bench_result = run_benchmark(file_tag, output_dir, pred_result.get("output_file"))
        if not bench_result["success"]:
            print("❌ 指标评估失败，终止流程")
            update_excel_summary(timestamp, model_type, file_tag, output_dir,
                                 pred_result, bench_result,
                                 {"success": False, "stats": {}})
            return
        print("\n" + "=" * 80)

        analysis_result = run_analysis(file_tag, output_dir, bench_result.get("output_file"))

        # ---- 更新 Excel 统计表 ----
        update_excel_summary(timestamp, model_type, file_tag, output_dir,
                             pred_result, bench_result, analysis_result)

        if analysis_result["success"]:
            print("\n" + "=" * 80)
            print("🎉 完整评估流程结束！")
            print("=" * 80)
        else:
            print("\n" + "=" * 80)
            print("⚠️ 评估流程结束（结果分析失败）")
            print("=" * 80)

        # 流程末尾统一展示全部统计指标
        _print_final_stats(pred_result, bench_result, analysis_result)

    elif mode == "eval":
        # ---- 评估 + 分析（跳过预测，不更新 Excel）----
        print("\n" + "=" * 80)
        print("🚀 开始执行 评估→分析 流程（跳过预测）")
        print("=" * 80)

        bench_result = run_benchmark(file_tag, output_dir, ref_file)
        if not bench_result["success"]:
            print("❌ 指标评估失败，终止流程")
            return
        print("\n" + "=" * 80)

        analysis_result = run_analysis(file_tag, output_dir, bench_result.get("output_file"))

        if analysis_result["success"]:
            print("\n" + "=" * 80)
            print("🎉 评估→分析流程结束！")
            print("=" * 80)
        else:
            print("\n" + "=" * 80)
            print("⚠️ 评估→分析流程结束（结果分析失败）")
            print("=" * 80)

        # 流程末尾统一展示全部统计指标
        _print_final_stats(None, bench_result, analysis_result)

    else:  # analyze
        # ---- 仅分析（跳过预测与评估，不更新 Excel）----
        print("\n" + "=" * 80)
        print("🚀 开始执行 仅分析 流程（跳过预测与评估）")
        print("=" * 80)

        analysis_result = run_analysis(file_tag, output_dir, ref_file)

        if analysis_result["success"]:
            print("\n" + "=" * 80)
            print("🎉 仅分析流程结束！")
            print("=" * 80)
        else:
            print("\n" + "=" * 80)
            print("⚠️ 仅分析流程结束（结果分析失败）")
            print("=" * 80)

        # 流程末尾统一展示全部统计指标
        _print_final_stats(None, None, analysis_result)


if __name__ == "__main__":
    main()

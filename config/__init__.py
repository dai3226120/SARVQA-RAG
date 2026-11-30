"""
统一配置管理模块
从 YAML 文件加载配置，提供 config_handler 模式的统一配置访问接口
"""

import os
from dataclasses import dataclass, field
from typing import List

from utils.path_tool import get_project_root, get_abs_path

from utils.config_handler import model_conf, chroma_conf, prompts_conf, agent_conf, eval_conf
from utils.prompt_loader import load_agent_prompts, load_default_prompts


# ====================== 数据集 → 提示词自动映射（2026-10-11，SAR-TEXT ↔ JL1 切换） ======================
# 规则：PROMPT_DIR 显式设置时以其为准（例：i3.5 的 sartext_direct 特例）；
#       未设置时按 DATASET_TAG 选择默认提示词集——
#         jl1*  → 不设 PROMPT_DIR（根目录 prompts/ 即光学遥感/变化检测口径，2026-10-03 ⑤ 版）
#         val*  → sartext_old（SAR-TEXT 口径）
# 防呆：避免"裸跑 val 静默用光学提示词"与"裸跑 jl1 用 SAR 提示词"两种错配。
# ⚠️ 必须在下方 PromptConfig() 实例化之前执行（load_*_prompts 依据 PROMPT_DIR 解析文件）。
# ⚠️ DATASET_TAG 需在进程启动前设置（与 PROMPT_DIR 同约束）。
if not os.environ.get("PROMPT_DIR"):
    _ds_tag = os.environ.get("DATASET_TAG", "val")
    if not _ds_tag.lower().startswith("jl1"):
        os.environ["PROMPT_DIR"] = "sartext_old"


# ====================== Benchmark 模型配置 ======================
@dataclass
class DoubaoConfig:
    API_ENDPOINT: str = model_conf['doubao_seed_full_endpoint']
    API_KEY: str = os.environ.get('DOUBAO_SEED_API_KEY') or model_conf.get('doubao_seed_api_key', '')
    MODEL_NAME: str = model_conf['doubao-seed-2-0-mini_model_name']
    TIMEOUT: int = model_conf['doubao_seed_timeout']
    TEMPERATURE: float = float(os.environ.get('DOUBAO_SEED_TEMPERATURE') or model_conf.get('doubao_seed_temperature', 0.7))
    THINKING_MODE: str = model_conf['doubao_seed_thinking_mode']


# ====================== Benchmark 提示词配置 ======================
@dataclass
class PromptConfig:
    DEFAULT_PROMPT: str = load_default_prompts()
    AGENT_PROMPT: str = load_agent_prompts()


# ====================== Benchmark 数据处理配置 ======================
@dataclass
class DataConfig:
    REQUIRED_COLUMNS: list = field(default_factory=lambda: eval_conf['data']['required_columns'])
    CSV_READ_ENCODING: str = eval_conf['data']['csv_read_encoding']
    CSV_WRITE_ENCODING: str = eval_conf['data']['csv_write_encoding']


# ====================== Benchmark 文件路径配置 ======================

def _resolve_path(path: str) -> str:
    """将相对路径转为基于项目根目录的绝对路径"""
    return path if os.path.isabs(path) else get_abs_path(path)


@dataclass
class PathConfig:
    DATASET_SPLIT_DIR: str = _resolve_path(eval_conf['paths']['dataset_split_dir'])
    RESULT_DIR: str = _resolve_path(eval_conf['paths']['result_dir'])
    BENCHMARK_RESULT_DIR: str = _resolve_path(eval_conf['paths']['benchmark_result_dir'])
    # 图像根目录：默认取 eval.yml；可用环境变量 IMAGE_BASE_PATH 覆盖（2026-10-11，供 253 评测机等迁移用）
    IMAGE_BASE_PATH: str = os.environ.get("IMAGE_BASE_PATH") or eval_conf['paths']['image_base_path']
    AGENT_ROOT_DIR: str = get_project_root()


# ====================== Benchmark 分析配置 ======================
@dataclass
class AnalysisConfig:
    CONFIDENCE_THRESHOLD: float = eval_conf['analysis']['confidence_threshold']
    TARGET_METRICS: list = field(default_factory=lambda: eval_conf['analysis']['target_metrics'])


# ====================== 全局实例 ======================
data_config = DataConfig()
path_config = PathConfig()
prompt_config = PromptConfig()
doubao_config = DoubaoConfig()
analysis_config = AnalysisConfig()


# ====================== 模型类型枚举 ======================
class ModelType:
    DOUBAO = eval_conf['model_types']['doubao']
    INTERNVL = eval_conf['model_types']['internvl']
    AGENT_DOUBAO = eval_conf['model_types']['agent_doubao']
    AGENT_INTERNVL = eval_conf['model_types']['agent_internvl']
    QWEN37_PLUS = eval_conf['model_types']['qwen37_plus']
    # vLLM/OpenAI 兼容部署模型；tinygptv/geochat/skyeyegpt 已发布（公网端点同 InternVL）
    TINYGPTV = eval_conf['model_types']['tinygptv']
    AGENT_TINYGPTV = eval_conf['model_types']['agent_tinygptv']
    GEOCHAT = eval_conf['model_types']['geochat']                  # GeoChat-7B（LLaVA-1.5）
    SKYEYEGPT = eval_conf['model_types']['skyeyegpt']              # SkyEyeGPT（MiniGPT-v2 架构）
    MINIGPTV2 = eval_conf['model_types']['minigptv2']              # MiniGPT-v2 官方 stage3（SkyEyeGPT 基座对照）
    IMAGERAG = eval_conf['model_types']['imagerag']                # ImageRAG（InternVL2.5-8B+LoRA）
    MINIGPT4 = eval_conf['model_types']['minigpt4']                # MiniGPT-4 v2 stage3（与 SkyEyeGPT 同服务端）
    SARGPT = eval_conf['model_types']['sargpt']                    # SAR-GPT（TinyGPT-V 同架构，vLLM，同端点）
    # ---- 2026-09-19 视觉模型 agent 变体矩阵（G0 与 agent 变体共用同一 model_type 结果目录）----
    INTERNVL2_5_8B = eval_conf['model_types']['internvl2_5-8b']    # InternVL2.5-8B（G0 + agent 变体）
    INTERNVL3_8B = eval_conf['model_types']['internvl3-8b']        # InternVL3-8B（G0 + agent 变体）
    LLM_TEXT = eval_conf['model_types']['llm_text']                # 纯文本对照臂（llm-direct / llm-rag）
    # ---- 2026-09-22 复现 2026 年论文模型（docs/paper-analysis 调研后可部署的 2 个）----
    RSHYRE = eval_conf['model_types']['rshyre']                    # RS-HyRe-R1（Qwen2.5-VL-3B；端点 8912）
    UHRBAT = eval_conf['model_types']['uhrbat']                    # UHR-BAT（LongVA-7B 自定义架构；端点 8913）
    GEOVISTA = eval_conf['model_types']['geovista']                # GeoVista-7B（Qwen2.5-VL-7B；端点 8914，gated）
    # ---- 2026-09-22 基座对照（与上面三个 2026 模型一一对应）----
    QWEN25VL_3B = eval_conf['model_types']['qwen25vl-3b']          # Qwen2.5-VL-3B-Instruct（RS-HyRe-R1 基座）
    QWEN25VL_7B = eval_conf['model_types']['qwen25vl-7b']          # Qwen2.5-VL-7B-Instruct（GeoVista-7B 基座）
    LONGVA_7B = eval_conf['model_types']['longva-7b']              # LongVA-7B（UHR-BAT 基座）
    # ---- 2026-09-23 通用大模型对照（与 Doubao 同列）----
    QWEN38_27B = eval_conf['model_types']['qwen38-27b']            # Qwen3.8-27B（他人部署 8890，多模态）
    # ---- 2026-10-03 用户要求加入：DeepSeek 公网 API 大模型对照 ----
    DEEPSEEK_FLASH = eval_conf['model_types']['deepseek-flash']    # deepseek-flash（api.deepseek.com，多模态，推理模型）


def get_file_tag(model_type: str) -> str:
    """根据模型类型获取文件标签"""
    return eval_conf['file_tags'].get(model_type, model_type)


def get_csv_input_path(dataset_tag: str = "val") -> str:
    """获取输入CSV路径"""
    return os.path.join(path_config.DATASET_SPLIT_DIR, f"{dataset_tag}.csv")


def get_result_dir(file_tag: str) -> str:
    """获取结果目录"""
    return os.path.join(path_config.RESULT_DIR, file_tag)


def get_base_filename(file_tag: str, dataset_tag: str) -> str:
    """获取基础文件名"""
    return f"{file_tag}_{dataset_tag}_predicted_question"

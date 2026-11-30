"""
models 模块
统一导出所有 API 客户端及便捷函数
"""

from .doubao_seed import DoubaoAPIClient
from .internvl import InternVL25APIClient, InternVL3APIClient, InternVLAPIClient
from .paper2026 import (GeoVistaAPIClient, RSHyReR1APIClient, UHRBATAPIClient,
                        deepseek_flash_client, longva_7b_client, qwen25vl_3b_client,
                        qwen25vl_7b_client,
                        qwen38_27b_client)  # 2026 年论文模型 + 基座对照 + 通用大模型对照
from .main_agent import (
    LLM_TEXT_KEYS,
    LLM_TEXT_VARIANTS,
    MainAgentClient,
    VLM_AGENT_VARIANT_KEYS,
    VLM_AGENT_VARIANTS,
)
from .qwen37_plus import Qwen37PlusAPIClient
from .vllm_models import tinygptv_client, geochat_client, skyeyegpt_client, imagerag_client, sargpt_client, minigpt4_client, minigptv2_client  # vLLM/OpenAI 兼容部署模型（tinygptv / geochat / skyeyegpt / imagerag / sargpt / minigpt4）

# 非 Agent 全局实例
doubao_client = DoubaoAPIClient()
internvl_client = InternVLAPIClient()
internvl2_5_8b_client = InternVL25APIClient()   # InternVL2.5-8B（G0，端点 8904）
internvl3_8b_client = InternVL3APIClient()      # InternVL3-8B（G0，端点 8905）
qwen37_plus_client = Qwen37PlusAPIClient()
# ---- 2026 年论文模型（docs/paper-analysis 调研后可部署的 2 个）----
rshyre_client = RSHyReR1APIClient()   # RS-HyRe-R1（Qwen2.5-VL-3B，端点 8912）
uhrbat_client = UHRBATAPIClient()     # UHR-BAT（LongVA-7B，端点 8913）
geovista_client = GeoVistaAPIClient()  # GeoVista-7B（Qwen2.5-VL-7B，端点 8914）
# 基座对照客户端（qwen25vl_3b / qwen25vl_7b / longva_7b）在 paper2026.py 内构造后导入

# Agent 全局实例
doubao_agent_client = MainAgentClient("mainagent")
doubao_agent_knowledge_client = MainAgentClient("mainagent_knowledge")
internvl_agent_client = MainAgentClient("mainagent_internVL")
internvl_agent_knowledge_client = MainAgentClient("mainagent_internVL_knowledge")
doubao_agent_rscsv_client = MainAgentClient("mainagent_rscsv")
doubao_agent_wof_client = MainAgentClient("mainagent_wof")
doubao_agent_wok_client = MainAgentClient("mainagent_wok")
internvl_agent_rscsv_client = MainAgentClient("mainagent_internVL_rscsv")
internvl_agent_wof_client = MainAgentClient("mainagent_internVL_wof")
internvl_agent_wok_client = MainAgentClient("mainagent_internVL_wok")
tinygptv_agent_client = MainAgentClient("mainagent_tinygptv")          # TinyGPT-V Agent
tinygptv_agent_rscsv_client = MainAgentClient("mainagent_tinygptv_rscsv")  # TinyGPT-V RSCSV Agent

# ---- 视觉模型 agent 变体矩阵 + 纯文本对照臂（通用模块驱动，键由 main_agent 的单一事实源生成）----
# 每个 key 一个客户端实例（agent 实例在首次调用时懒加载；MODEL_KEY 是什么，这里就注册什么）
vlm_agent_clients = {key: MainAgentClient(key) for key in VLM_AGENT_VARIANT_KEYS}
llm_text_clients = {key: MainAgentClient(key) for key in LLM_TEXT_KEYS}


# ==================== 便捷函数 ====================

def call_doubao_api(image_path, question, prompt_template=None):
    """便捷函数：调用豆包 API"""
    return doubao_client.call(image_path, question, prompt_template)


def call_internvl_api(image_path, question, prompt_template=None):
    """便捷函数：调用 InternVL API"""
    return internvl_client.call(image_path, question, prompt_template)


def call_doubao_agent(image_path, question, prompt_template=None):
    """便捷函数：调用豆包 Agent"""
    return doubao_agent_client.call(image_path, question, prompt_template)


def call_internvl_agent(image_path, question, prompt_template=None):
    """便捷函数：调用 InternVL Agent"""
    return internvl_agent_client.call(image_path, question, prompt_template)


def call_qwen37_plus(image_path, question, prompt_template=None):
    """便捷函数：调用 Qwen3.7-Plus API"""
    return qwen37_plus_client.call(image_path, question, prompt_template)

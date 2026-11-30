# -*- coding: utf-8 -*-
"""2026 年论文模型 G0 客户端（2026-09-22）

来源：`docs/paper-analysis` 对 24 篇 2026 年论文的调研（子智能体逐篇精读 + HF 实测）。
24 篇里只有 4 篇发布了可做 VQA 的权重，其中 2 个能部署到本框架：

| 模型 | 底座 | 端点 | 部署判定 |
|---|---|---|---|
| RS-HyRe-R1 | Qwen2.5-VL-3B | 8912 | vLLM 原生支持（注册表有 Qwen2_5_VLForConditionalGeneration）|
| UHR-BAT | LongVA-7B + 自定义 modeling_uhr_bat.py | 8913 | ⚠️ vLLM 可能不认自定义架构，需实测 |

未纳入的两个（记录在此避免重复调研）：
- **GeoVista-7B / -Preview**：HF `gated: auto`。实测带 token 取文件返回 **403**
  （不带 token 是 401）→ 账号尚未在该模型页面接受条款，需用户在网页操作后才能下。
- **GeoChrono**（Qwen3-VL-4B + LoRA）：要求同一地点**多期影像序列**（实测单样本 7 张图、2005–2023），
  与本项目单图 Agent 结构不兼容。

⚠️ 共同局限：这两个模型都是**光学**遥感训练，训练语料里没有 SAR；SFT 用英文。
   故 G0 档需同时跑中/英两臂，以分辨"能力不足"与"语言漂移"。
"""
import re

from model.factory import (deepseek_flash_model, geovista_model, longva_7b_model,
                           qwen25vl_3b_model, qwen25vl_7b_model, qwen38_27b_model,
                           rshyre_model, uhrbat_model)

from .base_model import BaseAPIClient


# <answer>…</answer> 抽取：RS-HyRe-R1 经 RL 训练，输出是
#   <think>推理过程</think><answer>最终答案</answer>
# 若不抽取，think 段会被 cosine/ROUGE/BLEU 当成答案的一部分，指标不可比。
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)
_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)


def strip_think(text: str) -> str:
    """把 RL 模型的 <think>/<answer> 包装剥成纯答案"""
    if not text:
        return text
    m = _ANSWER_RE.search(text)
    if m:
        return m.group(1).strip()
    # 没有成对 <answer> 时退而求其次：去掉 think 段与残留标签
    t = _THINK_RE.sub("", text)
    t = re.sub(r"</?(answer|think)>", "", t, flags=re.I)
    return t.strip()


class RSHyReR1APIClient(BaseAPIClient):
    """RS-HyRe-R1（arXiv 2604.17504，Qwen2.5-VL-3B）G0 客户端，端点 8912

    提示词包装沿用 BaseAPIClient 默认的 DEFAULT_PROMPT（"Question: {q}"），
    与 InternVL 系 G0 保持一致——跨模型 G0 对照要可比，包装不能各写各的。
    """

    def __init__(self):
        super().__init__(rshyre_model, model_label="RS-HyRe-R1")

    def call(self, image_path, question, prompt_template=None):
        return strip_think(super().call(image_path, question, prompt_template))

    def print_stats(self):
        super().print_stats(label="RS-HyRe-R1")


class GeoVistaAPIClient(BaseAPIClient):
    """GeoVista-7B-Instruct（arXiv 2605.14475，Qwen2.5-VL-7B）G0 客户端，端点 8914

    ⚠️ 该模型训练时是 **agent 型**（`geovista/agent.py` 有 zoom_in 工具循环：先 PLAN、
    必要时按 0–1000 相对坐标裁剪局部、发 tool_call 后即停）。本项目**没有 crop/zoom 实现**，
    这里只当静态 VLM 用，故**不预期复现其论文增益**（RSHR 41.38 / XLRS 50.65）。
    它的价值是"同底座 + 同域内 SFT"的对照点。

    提示词包装同 InternVL 系（DEFAULT_PROMPT），保证跨模型 G0 可比。
    """

    def __init__(self):
        super().__init__(geovista_model, model_label="GeoVista-7B")

    def print_stats(self):
        super().print_stats(label="GeoVista-7B")


class BaseVLMAPIClient(BaseAPIClient):
    """基座对照模型通用客户端（2026 论文模型的**底座**，用于隔离"训练增益"）

    三个基座都是标准 VLM（无 <think> 包装），故共用一个类，构造时传模型实例与标签。
    提示词包装沿用 DEFAULT_PROMPT，与全部 G0 口径一致。
    """

    def __init__(self, model_instance, label):
        super().__init__(model_instance, model_label=label)

    def print_stats(self):
        super().print_stats(label=self.model_label)


class UHRBATAPIClient(BaseAPIClient):
    """UHR-BAT（ICML 2026，LongVA-7B）G0 客户端，端点 8913

    该模型本体是"查询引导的固定视觉 token 预算压缩"，属方法型改造；
    这里只把它当**基模**用（G0 直答），不启用其压缩流程——因为本项目图像是 512 级 SAR，
    与论文动机（4K–300MP 航空影像小目标）不同域。
    """

    def __init__(self):
        super().__init__(uhrbat_model, model_label="UHR-BAT")

    def print_stats(self):
        super().print_stats(label="UHR-BAT")


# ---- 基座对照客户端实例（与上面三个 2026 模型一一对应）----
# 在此就地构造，与其它客户端同构：benchmark/models/__init__.py 只 import 客户端，
# 不直接 import 工厂实例（曾经直接在 __init__ 里 new 导致 NameError）。
qwen25vl_3b_client = BaseVLMAPIClient(qwen25vl_3b_model, "Qwen2.5-VL-3B-Instruct")
qwen25vl_7b_client = BaseVLMAPIClient(qwen25vl_7b_model, "Qwen2.5-VL-7B-Instruct")
longva_7b_client = BaseVLMAPIClient(longva_7b_model, "LongVA-7B")
# 2026-09-23 通用大模型对照（用户要求与 Doubao 同列）。多模态已实测确认；
# 思考模式在 model.yml 用 qwen38-27b_no_thinking: true 关闭（否则 content 为空）。
qwen38_27b_client = BaseVLMAPIClient(qwen38_27b_model, "Qwen3.8-27B")
# 2026-10-03 用户要求加入的公网大模型对照（DeepSeek API）。
# ⚠️ 推理模型：content 与 reasoning_content 分离返回，content 是干净答案；
#    max_tokens 已在 model.yml 提到 2048，否则 reasoning 会吃光预算导致 content 为空。
deepseek_flash_client = BaseVLMAPIClient(deepseek_flash_model, "DeepSeek-Flash")

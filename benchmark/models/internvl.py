"""
InternVL 模型 API 客户端
使用 factory.py 的 internvl3_5_8b_model 实例进行多模态调用
"""

from model.factory import internvl2_5_8b_model, internvl3_5_8b_model, internvl3_8b_model
from .base_model import BaseAPIClient


class InternVLAPIClient(BaseAPIClient):
    """InternVL API 客户端"""

    def __init__(self):
        super().__init__(internvl3_5_8b_model, model_label="InternVL")

    def print_stats(self):
        """打印调用统计信息"""
        super().print_stats(label="InternVL")


class InternVL25APIClient(BaseAPIClient):
    """InternVL2.5-8B G0 客户端（vLLM 部署，端点 8904）

    ⚠️ 提示词包装刻意与 InternVL(G0) 保持一致（BaseAPIClient 默认走 DEFAULT_PROMPT
    "Question: {q}"，不覆写 _build_formatted_prompt）——G0 对照要跨 InternVL2.5/3/3.5 可比，
    换包装就等于同时换了变量。
    """

    def __init__(self):
        super().__init__(internvl2_5_8b_model, model_label="InternVL2.5-8B")

    def print_stats(self):
        super().print_stats(label="InternVL2.5-8B")


class InternVL3APIClient(BaseAPIClient):
    """InternVL3-8B G0 客户端（vLLM 部署，端点 8905；包装同 InternVL(G0)）"""

    def __init__(self):
        super().__init__(internvl3_8b_model, model_label="InternVL3-8B")

    def print_stats(self):
        super().print_stats(label="InternVL3-8B")


"""纯文本对照臂（对应 benchmark MODEL_KEY = llm-direct / llm-rag）

用途：把"RAG 对语言模型本身的增益"从"视觉模型的增益"里剥出来——
两条臂都是 **doubao-1.5-lite 纯文本作答、不看图**，唯一差异是有无检索：

    llm-direct : 不检索（工具集为空），doubao-1.5-lite 直接回答 → "不通过 RAG 直接用语言模型"
    llm-rag    : 有检索（知识库 + 隶属度切片，与 agent 系列同款工具）→ 量化 RAG 对 LM 本身的增益

实现上**复用现成的 doubao agent 模块**（agent/mainagent.py，只做两处最小覆写）：
1. `MainAgent(model=doubao_1_5_lite_model, tools=<按变体>)` —— 第一步工具调用 agent 与答案生成
   由同一个 doubao-1.5-lite 完成（mainagent.py 本来就是"agent 自己出答案"的形态）；
2. `_build_messages` 丢弃图片 —— 纯文本臂不喂图，与视觉模型臂形成干净对照。

⚠️ 与视觉模型臂的可比性：仍走 create_agent（system=prompts/system_prompt.txt）+ ReAct 工具循环，
   即"提示词脚手架相同、只去掉检索（direct）/ 保留检索（rag）"，与项目既有的
   -Prior（_wok）/ -Format（_wof）消融口径一致；差异只在于本条臂不看图。

用法（由 benchmark/models/main_agent.py 驱动，与 mainagent_vlm.py 同一套钩子）：

    import agent.mainagent_llm as llm
    MainAgentClass = llm.configure("llm-rag")
    agent = MainAgentClass()
"""
import os
import sys

# 路径注入必须早于任何项目内 import（与其它 agent 模块一致）
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)  # 项目根目录
for p in (current_dir, root_dir):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from langchain_core.messages import HumanMessage

from model.factory import step1_agent_model
from tools.agent_tools import rag_knowledge_context, rag_rscsv
from utils.logger_handler import logger

# 复用现成的 doubao agent 模块（agent/ 已在 sys.path 上，直接按模块名导入）
from mainagent import MainAgent as _DoubaoMainAgent

# 变体 → 工具集（None 表示不检索）
VARIANT_TOOLS = {
    "llm-direct": [],          # 不检索：直接问 doubao-1.5-lite
    "llm-rag": [rag_knowledge_context, rag_rscsv],  # 检索：知识库 + 隶属度切片（与 agent 系列同款）
}


class _BaseMainAgent(_DoubaoMainAgent):
    """纯文本对照臂：doubao-1.5-lite 作答（不看图），检索开/关由变体决定"""

    _variant_key: str = ""   # configure() 在子类上覆写

    def __init__(self):
        if not self._variant_key:
            raise RuntimeError(
                "mainagent_llm.MainAgent 需先绑定变体："
                "请用 benchmark/models/main_agent.py 的 MainAgentClient（它会调 configure）；"
                "手工使用请 `MainAgent = mainagent_llm.configure('llm-direct'|'llm-rag')`"
            )
        if self._variant_key not in VARIANT_TOOLS:
            raise ValueError(f"未知纯文本臂变体: {self._variant_key!r}（可选 {sorted(VARIANT_TOOLS)}）")
        self._init_request_state()   # per-request 状态放线程局部（并发复用同一实例）
        self.variant_name = self._variant_key
        self.retrieval_enabled = bool(VARIANT_TOOLS[self._variant_key])
        logger.info(
            f"[mainagent_llm] {self._variant_key}: 纯文本臂（doubao-1.5-lite，"
            f"{'有检索' if self.retrieval_enabled else '无检索'}，不看图）"
        )
        # 复用 doubao agent 模块：同一模型既做工具循环也出最终答案（与 mainagent.py 形态一致）
        super().__init__(model=step1_agent_model, tools=list(VARIANT_TOOLS[self._variant_key]))

    def _build_messages(self, query: str, image_file=None, history=None) -> list:
        """纯文本臂：丢弃图片（super 会在 content 里塞 image_url，这里显式传 None 跳过）"""
        return super()._build_messages(query, None, history)


def configure(variant_key: str) -> type:
    """把变体名绑定成一个 MainAgent 子类并返回（与 mainagent_vlm.configure 同一套钩子）"""
    if variant_key not in VARIANT_TOOLS:
        raise ValueError(f"未知纯文本臂变体: {variant_key!r}（可选 {sorted(VARIANT_TOOLS)}）")
    return type(
        "MainAgent",
        (_BaseMainAgent,),
        {"_variant_key": variant_key, "__doc__": f"纯文本对照臂（{variant_key}，见 mainagent_llm.VARIANT_TOOLS）"},
    )


MainAgent = _BaseMainAgent


if __name__ == "__main__":
    # 手工冒烟：python agent/mainagent_llm.py [llm-direct|llm-rag]
    _key = sys.argv[1] if len(sys.argv) > 1 else "llm-direct"
    _agent = configure(_key)()
    _query = "Question: Is there evidence of water bodies, like ponds or streams, in this landscape?"
    for _chunk in _agent.execute_stream(_query, image_file=None):
        print(_chunk, end="", flush=True)
    print()

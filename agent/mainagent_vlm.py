"""通用 profile 驱动的视觉模型 agent 变体实现（对应 benchmark MODEL_KEY = agent-text-<模型>[_<变体>]）

背景：两步式 agent（第一步 doubao-1-5-lite ReAct 调 RAG 工具收文本 → 第二步视觉模型出最终答案）
此前一个视觉模型 × 一个变体 = 一个文件（internVL 5 个 + tinygptv 2 个），
再加 8 个视觉模型 × 5 个变体将膨胀到 40+ 个几乎相同的文件。本模块用「配置档（profile）」
把这 40+ 个文件收敛成一个实现：

    profile（每个视觉模型一行）  决定：用哪个视觉模型实例、prompt 怎么打包、截断阈值多少
    变体后缀（_knowledge/_rscsv/_wof/_wok/_backend）  决定：第一步用哪套 RAG 工具、是否后端化

用法（由 benchmark/models/main_agent.py 驱动，老模块不受影响）：

    import agent.mainagent_vlm as vlm
    MainAgentClass = vlm.configure("agent-text-imagerag_rscsv")   # 返回变体绑定的类
    agent = MainAgentClass()                                      # 无参构造（老契约不变）

configure() 返回 **子类** 而不是改模块全局状态：同一进程里跑多个变体时互不串扰
（若用模块级全局变量，最后一个 configure 会覆盖前面的，两个 client 会拿到同一个档）。
未调用 configure 直接 `MainAgent()` 会抛错并提示用法（避免"静默跑错模型"）。

⚠️ packing 策略不是猜的，是实测的（archive/tmp-scripts/wsb_probe_packing.py，2026-09-19）：
    | 模型            | 端点              | max_model_len | system 消息                     | 实测结论
    |-----------------|-------------------|---------------|---------------------------------|---------------------------
    | imagerag        | 10.200.32.5:8900  | 8192          | 接受（prompt 286→329 tokens）    | system+user；11606 字符 RAG 仍 200（2776 tokens）
    | geochat         | 10.200.32.5:8901  | 4096          | **被模板丢弃**（604→602 tokens） | user_only；system 版直接答非所问（中文乱答/复述）
    | skyeyegpt       | 10.200.32.5:8902  | ~2000         | 接受但无 usage 上报、不报错        | user_only；2996 字符时已完全弃图（复述检索文本）
    | tinygptv        | 10.200.32.5:8903  | 2048          | 接受（67→102 tokens，模板无 system 分支）| user_only；超限直接 400（1793+256 > 2048）
    | internvl2_5-8b  | 10.200.32.5:8904  | 8192（预计）   | 未部署，按 InternVL 模板 = system+user
    | internvl3-8b    | 10.200.32.5:8905  | 8192（预计）   | 未部署，按 InternVL 模板 = system+user
    | internvl3_5-8b  | （老 internVL 配置）| 8192         | 接受（历史实现即 system+user）    | system+user

    ⚠️ internvl2_5-8b / internvl3-8b / sargpt 的端点 8904/8905/8907 探测时（2026-09-19）尚未部署：
    其 profile 的 packing 与预算按同族/同架构模型推定（InternVL 模板 / TinyGPT-V 同架构），
    已标注"未实测"，端点就绪后应用 wsb_probe_packing.py 复测再定稿。

    ⚠️ 另一个同样要实测、不能猜的维度：user 文本里"引导语 + 末尾格式要求"的**语言**
    （profile.prompt_lang / format_suffix，实测脚本 wsb_probe_suffix_lang.py）：
    geochat（Vicuna 底座）看到中文指令会整段改用中文作答（6/6），与英文数据集答案错配 → 用英文指令（0/6 中文）。
"""
import glob
import os
import sys
import threading

import pandas as pd

# 路径注入必须早于任何项目内 import（与 mainagent_internVL.py 一致）
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)  # 项目根目录
for p in (current_dir, root_dir):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import base64
import re
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage

from model.factory import (
    step1_agent_model,
    geochat_model,
    geovista_model,
    imagerag_model,
    internvl2_5_8b_model,
    internvl3_5_8b_model,
    internvl3_8b_model,
    step1_agent_model,
    longva_7b_model,
    minigptv2_model,   # ⚠️ 必须在这里：PROFILE["minigptv2"].model_attr="minigptv2_model"，
                       #    而 _model_instance() 是用 globals()[attr] 解析的（见 :565）。
                       #    漏掉它 → 每行抛 NameError → agent 调用失败、**整格 0 行产出**，
                       #    且 G0（不走 agent）完全正常。2026-09-29 实测 MiniGPT-v2 五个
                       #    agent 变体因此全部空转 5.5 小时（每行 1.1 秒全挂）。
    qwen25vl_3b_model,
    qwen25vl_7b_model,
    qwen38_27b_model,
    rshyre_model,
    sargpt_model,
    skyeyegpt_model,
    tinygptv_model,
    uhrbat_model,
    deepseek_flash_model,   # 2026-10-03：DeepSeek 公网 API（SC 侧整行新模型；漏 import 会让整格 0 行）
)
from utils.prompt_loader import load_agent_prompts, load_system_prompts
from utils.logger_handler import logger
from utils.request_state import ThreadLocalRequestState, get_current_row_id
# ⚠️ _post 第一步要与 G0 口径完全一致（A 方案），需用同一个 DEFAULT_PROMPT 模板
from config import prompt_config
# ⚠️ 只从 agent_tools 导入真实函数属性：rag_rscsv_service / rag_rscsv_service_rscsv 走模块级
#    __getattr__ 懒加载，直接 from-import 会在导入期就把隶属度/切片服务实例化（_knowledge 档白加载）。
#    与 mainagent_internVL_knowledge 的做法一致，服务实例在需要时用 _get_service 取。
from tools.agent_tools import (
    _get_service,
    rag_knowledge_context,
    rag_rscsv,
    rag_rscsv_rscsv,
)
from tools.middleware import log_before_model, monitor_tool

# ---- 检索文本方位打码（2026-10-01，报告 §12.4）----
# 变化检测的检索范例来自**别的图像对**，其答案里的具体方位（"the upper-left corner"）
# 会被模型直接照抄 ⇒ 越依赖"这一对图像"的题型受损越重。把这些方位换成 <location>
# 占位符，既保留答案句式（Yes/No 靠它定形），又打掉可照抄的内容。
# 默认**不生效**：只有 RAG_MASK_LOCATIONS=1 时才应用，确保既有结论可复现。
_LOC_PATTERN = re.compile(
    r"\b(?:in|on|at|along|across|near|toward|towards|within)?\s*"
    r"(?:the\s+)?"
    r"(?:upper|lower|top|bottom|left|right|center|centre|central|middle|north|south|east|west|"
    r"northeast|northwest|southeast|southwest)[-\s]?"
    r"(?:left|right|hand)?[-\s]?"
    r"(?:portion|corner|quadrant|part|section|area|edge|side|margin|strip|region|half|end|"
    r"centre|center|bank|shore|coast)?\b",
    re.I,
)


def _mask_locations(text: str) -> str:
    """把文本里的具体方位词替换成 `<location>`（逐行处理，保持换行结构）。"""
    return "\n".join(_LOC_PATTERN.sub("<location>", ln) for ln in str(text).split("\n"))


# ---- 检索文本"只留问题、去掉答案"（2026-10-03）----
# 方位打码（上面）只打掉了**方位**这一种可照抄内容；但切片 answer 里还有地物类别、
# 数量、变化方向等同样具体的断言（"oval sports field"→"low-rise buildings" 这类
# 改写就是被这些锚定的）。JL1 切片共 19060 条（簇 50-99），形态 100% 为单行
# "Q: ... A: ..." 且**无图像对字段**——无法按"同图对"过滤，只能让参考不再可照抄。
# 本开关把每条切片截成只剩 "Q: ..."，使参考退化为"该从哪些视角看这张图"的清单，
# 事实必须由模型自己看图得出。
# 默认**不生效**：只有 RAG_Q_ONLY=1 时才应用，确保既有结论可复现。
_SLICE_QA_PATTERN = re.compile(r"^(Q:\s*.+?)\s+A:\s.*$")


def _strip_answers(text: str) -> str:
    """把 `Q: ... A: ...` 截成只剩 `Q: ...`（逐行处理；非该形态的行原样保留）。"""
    return "\n".join(
        (_SLICE_QA_PATTERN.sub(r"\1", ln) if _SLICE_QA_PATTERN.match(ln) else ln)
        for ln in str(text).split("\n")
    )

# ============================== 文本模板 ==============================
# ⚠️ RAG_INTRO_ZH / FORMAT_SUFFIX_ZH 必须与 agent/mainagent_tinygptv.py 完全一致：
#    tinygptv 档的等价性验证就是拿这两处做逐字比对的，改一个字都会破坏与历史结果的可比性。
RAG_INTRO_ZH = "\n\n以下是检索到的相关背景信息：\n"
RAG_INTRO_EN = "\n\nThe following retrieved background information may be relevant:\n"
HINT_INTRO_ZH = "\n\n以下是根据检索资料提炼的提示：\n"
HINT_INTRO_EN = "\n\nThe following is a condensed hint distilled from the retrieved material:\n"
FORMAT_SUFFIX_ZH = "\n\n最终答案用一句话英文说明，不超过150字，不要使用例如或括号。"
# 英文格式要求：给"看到中文指令就整段改用中文作答"的模型（实测 geochat，见下）
FORMAT_SUFFIX_EN = ("\n\nState the final answer in one sentence in English, no more than 150 words, "
                    "and do not use phrases such as 'for example' or 'e.g.' or parentheses.")

# ⚠️ 指令语言按 profile 走（实测，archive/tmp-scripts/wsb_probe_suffix_lang.py，2026-09-19）：
#    同一批问题只换"引导语/格式要求"的语言，统计中文答案占比：
#      geochat    A 中文引导+中文格式要求 = 6/6 中文   ← 语言错配（数据集答案是英文）
#                 B 中文引导+英文格式要求 = 1/6 中文
#                 C 英文引导+英文格式要求 = 0/6 中文   ← 采用
#    tinygptv/sargpt 保持中文原文（老 tinygptv 的实测口径：中文格式要求下仍答英文，且历史结果可比）；
#    system_user 档（InternVL 系/imagerag）保持中文引导语（历史实现即如此，system prompt 里已有
#    "Answer in English." 兜底，cosine 未受影响）。
LEGACY_FORMAT_SUFFIX = FORMAT_SUFFIX_ZH   # 老 mainagent_tinygptv.py 的原文，逐字保留

# 后端化 RAG（_backend）：送给 doubao-1.5-lite 做二次加工的原始检索文本上限（字符）
BACKEND_RAW_RAG_CHARS = 12000

# 后端化 RAG 的二次加工提示词：把检索内容压成一段紧凑提示/草答（不产出最终答案，最终答案仍由视觉模型出）
BACKEND_PROMPT = """你是遥感视觉问答（SAR-VQA）的检索结果整理助手。下面给出一个问题和若干条检索到的参考资料。
请把参考资料压缩成一段不超过 {budget} 个字符的紧凑提示：只保留能回答该问题的关键事实（类别、数量、方位、属性、术语定义等），
删除与问题无关的内容、重复内容和客套话；如果资料里已经能得出答案，可以给出一句简短草答（作为提示，供后续视觉模型参考，不要下结论式断言）。
如果参考资料与问题完全无关，只输出：资料无关。

问题：{question}

参考资料：
{rag}"""

# ---- 后置加工（_post）：视觉模型先出答案，再由文本 agent 结合检索结果润色 ----
# 动机（用户 2026-09-20 提出）：SAR-GPT / TinyGPT-V 这类模型上下文只有 2000~2600 tokens，
# 塞不下 RAG 上下文。那就**把顺序倒过来**——先让基模看图出答案（G0 路径，上下文天然够用），
# 再把「问题 + 基模答案 + 检索资料」交给 doubao-1.5-lite 做纯文本加工（32k 上下文，装得下）。
POST_REFINE_RAW_RAG_CHARS = 12000   # 送给文本加工模型的检索原文上限（字符）

POST_REFINE_PROMPT = """你是遥感视觉问答（SAR-VQA）的答案加工助手。

下面给出：一个问题、一个视觉模型仅凭图像给出的初步答案、以及若干条检索到的参考资料。
你的任务是**结合参考资料修正与完善初步答案**，输出最终答案。

要求：
1. 以初步答案为基础：它来自对图像的直接观察，图像事实优先；
2. 若参考资料能补充类别、数量、方位、属性等信息，或能纠正初步答案中的明显错误，则据以修正；
3. 若参考资料与问题无关，就保留初步答案的原意，不要引入资料里没有依据的内容；

问题：{question}

初步答案：{base_answer}

参考资料：
{rag}"""

# 2026-10-12 用户拍板：默认模板同步去掉「要求 4/5」（实测 _post 族 +6~11pp）；
# 下方 _WOF 变体与之合并（-Format 档对 _post 退化为等价，属已知口径合并）。
# ---- _post 的 -Format 档：去掉上面的「要求 4/5」（输出格式约束）----
# 用户 2026-09-21 要求给 _post 也做三要素消融。_post 链路上三个要素分别落在：
#   Examples / Prior → 由 tools 决定的检索内容（范例切片 / 知识库）
#   Format           → 加工提示词的长度与风格约束，外加视觉轮的 system prompt
# 故 -Format 档同时摘掉这两处，与 base 档 _wof 的"视觉轮不带 system"语义对齐。
POST_REFINE_PROMPT_WOF = """你是遥感视觉问答（SAR-VQA）的答案加工助手。

下面给出：一个问题、一个视觉模型仅凭图像给出的初步答案、以及若干条检索到的参考资料。
你的任务是**结合参考资料修正与完善初步答案**，输出最终答案。

要求：
1. 以初步答案为基础：它来自对图像的直接观察，图像事实优先；
2. 若参考资料能补充类别、数量、方位、属性等信息，或能纠正初步答案中的明显错误，则据以修正；
3. 若参考资料与问题无关，就保留初步答案的原意，不要引入资料里没有依据的内容。

问题：{question}

初步答案：{base_answer}

参考资料：
{rag}"""


# ============================== 视觉模型配置档 ==============================
@dataclass(frozen=True)
class VLMProfile:
    """一个视觉模型的上下文容量适配档

    Attributes:
        key: profile 名（= MODEL_KEY 里的模型段，如 "internvl2_5-8b"）
        model_attr: model/factory.py 中的模型实例名（profile 表的唯一"模型来源"）
        packing: "system_user"（system=prompts/agent_prompt.txt + user=问题+RAG）
                 或 "user_only"（LLaVA/MiniGPT 系模板无可靠 system 分支 → 全部塞 user）
        max_model_len: 服务端上下文硬上限（token，实测值；仅作注释与预算推导依据）
        max_user_text_chars: user 文本（问题+RAG）截断阈值（字符）；None = 不截断
        max_qa_pairs: 视觉轮保留的 Q/A 切片对上限（None = 不限制；小模型对切片对数量敏感）
        backend_hint_chars: _backend 变体的紧凑提示字符预算
        prompt_lang: user 文本里"引导语 + 末尾格式要求"的语言（"zh"/"en"；见 FORMAT_SUFFIX_EN 处的实测说明）
        format_suffix: user_only 档末尾追加的格式要求原文（system_user 档为 None，格式由 system prompt 承担）
        measured: 该档参数是否已被实测确认（未实测的档在日志里会提示）
    """

    key: str
    model_attr: str
    packing: str
    max_model_len: int
    max_user_text_chars: int | None
    max_qa_pairs: int | None
    backend_hint_chars: int
    prompt_lang: str
    format_suffix: str | None
    measured: bool
    note: str


# ⚠️ 新增视觉模型只需在本表加一行 + 在 factory/eval.yml/main_eval 注册 key，不要新建文件。
PROFILES: dict[str, VLMProfile] = {
    # ---- InternVL 系（OpenGVLab，vLLM，InternVL chat template，支持 system）----
    "internvl2_5-8b": VLMProfile(
        key="internvl2_5-8b",
        model_attr="internvl2_5_8b_model",
        packing="system_user",
        max_model_len=8192,
        # 8192 上下文下 RAG 文本（通常 1~3k 字符）远未触顶；20000 字符只做"防爆"兜底，
        # 正常样本永不触发（= 与老 internVL 模块"不截断"的实际行为一致）
        max_user_text_chars=20000,
        max_qa_pairs=None,
        backend_hint_chars=1200,
        prompt_lang="zh",
        format_suffix=None,
        measured=False,   # 端点 8904 部署中，packing 按同族 InternVL 模板推定
        note="InternVL2.5-8B（10.200.32.5:8904，max_model_len 预计 8192）：未实测，按 InternVL 模板推定",
    ),
    "internvl3-8b": VLMProfile(
        key="internvl3-8b",
        model_attr="internvl3_8b_model",
        packing="system_user",
        max_model_len=8192,
        max_user_text_chars=20000,
        max_qa_pairs=None,
        backend_hint_chars=1200,
        prompt_lang="zh",
        format_suffix=None,
        measured=False,   # 端点 8905 部署中
        note="InternVL3-8B（10.200.32.5:8905，max_model_len 预计 8192）：未实测，按 InternVL 模板推定",
    ),
    "internvl3_5-8b": VLMProfile(
        key="internvl3_5-8b",
        model_attr="internvl3_5_8b_model",
        packing="system_user",
        max_model_len=8192,
        max_user_text_chars=20000,
        max_qa_pairs=None,
        backend_hint_chars=1200,
        prompt_lang="zh",
        format_suffix=None,
        measured=True,    # 历史 internVL agent 系列即 system+user 打包，已长期跑通
        note="InternVL3.5-8B（老 internVL 配置）：system+user 为历史实现，本次只补 _backend 档",
    ),
    # ---- imagerag（InternVL2.5-8B+LoRA，vLLM）----
    "imagerag": VLMProfile(
        key="imagerag",
        model_attr="imagerag_model",
        packing="system_user",
        max_model_len=8192,
        max_user_text_chars=20000,
        max_qa_pairs=None,
        backend_hint_chars=1200,
        prompt_lang="zh",
        format_suffix=None,
        measured=True,
        note="ImageRAG（10.200.32.5:8900）：实测接受 system（+43 tokens），11606 字符 RAG 仍 200（2776 tokens）",
    ),
    # ---- geochat（LLaVA-1.5，vLLM）----
    "geochat": VLMProfile(
        key="geochat",
        model_attr="geochat_model",
        packing="user_only",
        max_model_len=4096,
        # 实测：裸问题+图 = 604 tokens（LLaVA-1.5 336px → 576 图片 token），
        # 4096 - 256（输出）- 604 ≈ 3236 tokens ≈ 13800 字符；取 9000 字符（≈2100 tokens）留余量。
        max_user_text_chars=9000,
        max_qa_pairs=None,
        backend_hint_chars=1000,
        prompt_lang="en",     # 实测：中文指令 → 100% 中文答案（语言错配），英文指令 → 0%
        format_suffix=FORMAT_SUFFIX_EN,
        measured=True,
        note="GeoChat-7B（10.200.32.5:8901）：system 被模板丢弃（604→602 tokens）→ user_only；指令须用英文",
    ),
    # ---- skyeyegpt（MiniGPT-v2 架构，自写 OpenAI 兼容服务端）----
    "skyeyegpt": VLMProfile(
        key="skyeyegpt",
        model_attr="skyeyegpt_model",
        packing="user_only",
        max_model_len=2000,
        # 实测：2996 字符 RAG 时模型已完全弃图（复述检索文本当答案）→ 预算必须比 tinygptv 更紧。
        # 服务端不上报 usage 也不因超长报错（静默截断），只能按质量边界定档。
        max_user_text_chars=2000,
        max_qa_pairs=5,
        backend_hint_chars=600,
        prompt_lang="zh",     # 实测该模型只出英文（A/B/C 三种指令语言下中文答案均 0/5），语言无影响
        format_suffix=FORMAT_SUFFIX_ZH,
        measured=True,
        note="SkyEyeGPT（10.200.32.5:8902）：user_only；实测 2996 字符即弃图，预算收到 2000 字符",
    ),
    # ---- minigptv2（MiniGPT-v2 官方 stage3；SkyEyeGPT 的**基座对照**）----
    # 与 SkyEyeGPT 同一 openai_server.py / 同一 LLaMA2-7B 底座 / 同一 minigpt_v2 架构，
    # 仅权重不同（SkyEyeGPT.pth 是 RS 微调版，checkpoint_stage3.pth 是官方基模）。
    # 故上下文档与打包方式**直接沿用 SkyEyeGPT**：user_only + 2000 字符 + 5 对切片。
    # ⚠️ 服务端 max_txt_len=500（minigpt4_stage3_eval.yaml）比 SkyEyeGPT 的配置更小，
    #    2000 字符预算对它是保守侧，先按同档跑，若实测弃图再收紧。
    "minigptv2": VLMProfile(
        key="minigptv2",
        model_attr="minigptv2_model",
        packing="user_only",
        max_model_len=2000,
        max_user_text_chars=2000,
        max_qa_pairs=5,
        backend_hint_chars=600,
        prompt_lang="zh",
        format_suffix=FORMAT_SUFFIX_ZH,
        measured=False,   # 上下文边界对基模未实测，先沿用 SkyEyeGPT 档（同架构同底座）
        note="MiniGPT-v2 官方 stage3（10.200.32.5:8918，SkyEyeGPT 基座对照）："
             "与 SkyEyeGPT 同架构同底座，上下文档沿用；属上下文不足小模型 → 走 _post 链路",
    ),
    # ---- tinygptv（TinyGPT-V，vLLM）----
    "tinygptv": VLMProfile(
        key="tinygptv",
        model_attr="tinygptv_model",
        packing="user_only",
        max_model_len=2048,
        # ⚠️ 3500 / 5 必须与 agent/mainagent_tinygptv.py 的 MAX_USER_TEXT_CHARS / MAX_QA_PAIRS 一致
        #    （该档等价性验证的前提）；实测：67 tokens 基线（图 34+模板+问题），超 1792 输入 tokens 直接 400。
        max_user_text_chars=3500,
        max_qa_pairs=5,
        backend_hint_chars=600,
        prompt_lang="zh",     # 老 tinygptv 口径：中文格式要求下仍答英文（答案语言不受影响），且需与历史结果可比
        format_suffix=FORMAT_SUFFIX_ZH,   # = LEGACY_FORMAT_SUFFIX，逐字对齐，不得改动
        measured=True,
        note="TinyGPT-V（10.200.32.5:8903）：与老 mainagent_tinygptv 逐字对齐（3500 字符 / 5 对）",
    ),
    # ---- sargpt（SAR-GPT，TinyGPT-V 同架构，vLLM）----
    "sargpt": VLMProfile(
        key="sargpt",
        model_attr="sargpt_model",
        packing="user_only",
        max_model_len=2600,
        # 服务端 max-model-len=2600（图片 34 + 模板 17 ≈ 51 固定开销，输出 max_tokens=256）
        # → 输入预算 2600 - 51 - 256 ≈ 2293 tokens ≈ 9170 字符（4 字符/token），取 9000 留余量。
        # （任务书给的 2549 token 是"不含输出"的口径，直接用会 400，故这里按含输出口径收窄）
        max_user_text_chars=9000,
        max_qa_pairs=5,
        backend_hint_chars=600,
        prompt_lang="zh",     # 与 TinyGPT-V 同架构同训练数据，沿用中文格式要求（未实测，端点未就绪）
        format_suffix=FORMAT_SUFFIX_ZH,
        measured=False,   # 端点 8907 部署中；max_model_len 为历史实测值，预算按含输出口径推导
        note="SAR-GPT（10.200.32.5:8907 部署中）：user_only，与 TinyGPT-V 同架构；预算未实测",
    ),
    # ---- 2026 年论文模型（2026-09-22 接入；docs/paper-analysis 调研后可部署的 2 个）----
    # 两者都是**光学**遥感训练（训练语料无 SAR）、SFT 语料为英文，本项目是中文问答。
    # 上下文长度笔记里未给推理值，故按部署时设定的 --max-model-len 填，参数待实测。
    "rs-hyre-r1": VLMProfile(
        key="rs-hyre-r1",
        model_attr="rshyre_model",
        packing="system_user",   # Qwen2.5-VL chat template 有 system 分支
        max_model_len=8192,
        max_user_text_chars=20000,
        max_qa_pairs=None,
        backend_hint_chars=1200,
        prompt_lang="zh",
        format_suffix=None,
        measured=False,          # 待实测：Qwen2.5-VL 原生上下文很大，退化边界需自己测
        note="RS-HyRe-R1（arXiv 2604.17504，Qwen2.5-VL-3B，端点 8912）：RL 训练，"
             "输出带 <think>/<answer>，客户端已抽 answer；未实测",
    ),
    "uhr-bat": VLMProfile(
        key="uhr-bat",
        model_attr="uhrbat_model",
        packing="system_user",   # LongVA（Qwen2 底座）chat template 有 system 分支
        max_model_len=8192,
        max_user_text_chars=20000,
        max_qa_pairs=None,
        backend_hint_chars=1200,
        prompt_lang="zh",
        format_suffix=None,
        measured=False,
        note="UHR-BAT（ICML 2026，LongVA-7B + 自定义架构，端点 8913）：只当基模用，"
             "不启用其 token 压缩流程（本项目图像 512 级 SAR，与其 4K–300MP 动机不同域）；未实测",
    ),
    "geovista": VLMProfile(
        key="geovista",
        model_attr="geovista_model",
        packing="system_user",   # Qwen2.5-VL chat template 有 system 分支
        max_model_len=8192,
        max_user_text_chars=20000,
        max_qa_pairs=None,
        backend_hint_chars=1200,
        prompt_lang="zh",
        format_suffix=None,
        measured=False,
        note="GeoVista-7B（arXiv 2605.14475，Qwen2.5-VL-7B，端点 8914）：原模型是 agent 型"
             "（zoom_in 工具循环），本项目无 crop/zoom 工具，只当静态 VLM 用；未实测",
    ),
    # ---- 基座对照（用户 2026-09-22 要求）----
    # 与对应 2026 模型的差异即"论文训练"的净效应；但若底座不同源（LongVA 是 Qwen2 系），
    # 差异里混有底座差异，不能单独归因给训练。
    "qwen25vl-3b": VLMProfile(
        key="qwen25vl-3b", model_attr="qwen25vl_3b_model",
        packing="system_user", max_model_len=8192, max_user_text_chars=20000,
        max_qa_pairs=None, backend_hint_chars=1200, prompt_lang="zh",
        format_suffix=None, measured=False,
        note="Qwen2.5-VL-3B-Instruct（RS-HyRe-R1 的基座，端点 8915）；未实测",
    ),
    "qwen25vl-7b": VLMProfile(
        key="qwen25vl-7b", model_attr="qwen25vl_7b_model",
        packing="system_user", max_model_len=8192, max_user_text_chars=20000,
        max_qa_pairs=None, backend_hint_chars=1200, prompt_lang="zh",
        format_suffix=None, measured=False,
        note="Qwen2.5-VL-7B-Instruct（GeoVista-7B 的基座，端点 8916）；未实测",
    ),
    "longva-7b": VLMProfile(
        key="longva-7b", model_attr="longva_7b_model",
        packing="system_user", max_model_len=8192, max_user_text_chars=20000,
        max_qa_pairs=None, backend_hint_chars=1200, prompt_lang="zh",
        format_suffix=None, measured=False,
        note="LongVA-7B（UHR-BAT 的基座，端点 8917）：Qwen2 底座 + LLaVA 式视觉塔，"
             "与 Qwen2.5-VL 系不同源；未实测",
    ),
    "qwen38-27b": VLMProfile(
        key="qwen38-27b", model_attr="qwen38_27b_model",
        # 256K 上下文，RAG 文本远不可能触顶 → 不设截断（None）
        packing="system_user", max_model_len=262144, max_user_text_chars=None,
        max_qa_pairs=None, backend_hint_chars=1200, prompt_lang="zh",
        format_suffix=None, measured=False,
        note="Qwen3.8-27B（通用大模型对照，端点 8890，他人部署）：多模态已实测确认"
             "（纯色图判别正确）；max_model_len=262144；"
             "2026-10-03 用户定案：思考保持**开启**（reasoning 独立字段、content 干净），"
             "max_tokens 已提到 2048 防止思考吃光预算",
    ),
    # ---- DeepSeek-flash（2026-10-03 用户要求加入；公网推理模型，多模态，1M 上下文）----
    "deepseek-flash": VLMProfile(
        key="deepseek-flash", model_attr="deepseek_flash_model",
        packing="system_user", max_model_len=1000000, max_user_text_chars=20000,
        max_qa_pairs=None, backend_hint_chars=1200, prompt_lang="zh",
        format_suffix=None, measured=False,
        note="DeepSeek-flash（api.deepseek.com，公网）：推理模型（reasoning_content 独立返回、"
             "content 干净）；max_tokens=2048（低于此值 reasoning 会吃光预算导致 content 为空）；"
             "1M 上下文已实测（266708 tokens 正常）；支持单图已实测",
    ),
}

# key 别名：MODEL_KEY 里的模型段 → profile key（大小写不敏感）
# "internVL" 是历史 key 的写法，对应 InternVL3.5-8B（改动它会破坏历史结果可比性）
PROFILE_ALIASES = {
    "internvl": "internvl3_5-8b",
    "internvl3_5-8b": "internvl3_5-8b",
    "internvl3_5_8b": "internvl3_5-8b",
    "internvl2_5-8b": "internvl2_5-8b",
    "internvl2_5_8b": "internvl2_5-8b",
    "internvl3-8b": "internvl3-8b",
    "imagerag": "imagerag",
    "geochat": "geochat",
    "skyeyegpt": "skyeyegpt",
    "minigptv2": "minigptv2",
    "tinygptv": "tinygptv",
    "sargpt": "sargpt",
    # 2026 年论文模型（模型段直接就是 profile 名，无历史别名）
    "rs-hyre-r1": "rs-hyre-r1",
    "uhr-bat": "uhr-bat",
    "geovista": "geovista",
    "qwen25vl-3b": "qwen25vl-3b",
    "qwen25vl-7b": "qwen25vl-7b",
    "longva-7b": "longva-7b",
    "qwen38-27b": "qwen38-27b",
    "deepseek-flash": "deepseek-flash",
}


# ============================== SC_post 复用 G0（2026-10-03 用户定案）==============================
# SC_post 的定义：视觉识别只在 G0 发生一次（**直接使用 G0 的结果**——因为这些视觉模型
# 上下文不够做 G1 的 agent 操作），再由 qwen3.8-27B 做纯文字 agent 加工
#（检索参考例子后二次文字加工），**不涉及再次识别图片**。
# 环境变量 POST_REUSE_G0=1 时启用；查不到行 id / G0 表缺行时回退"重跑一次视觉问答"（旧行为）并打警告。
_G0_SOURCES = {
    "geochat":   ("geochat",   "geochat"),
    "sargpt":    ("sargpt",    "sargpt"),
    "tinygptv":  ("tinygptv",  "tinygptv"),
    "skyeyegpt": ("skyeyegpt", "skyeyegpt"),
    "minigptv2": ("minigptv2", "minigptv2"),
}
_G0_CACHE: dict = {}
_G0_CACHE_LOCK = threading.Lock()
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_g0_answers(model_key: str, tag: str) -> dict:
    """读某模型最新一次**完整** G0 表的 id -> predicted（口径与表内存储一致，不做二次清洗）。"""
    cache_key = (model_key, tag)
    with _G0_CACHE_LOCK:
        if cache_key in _G0_CACHE:
            return _G0_CACHE[cache_key]
    table: dict = {}
    src = _G0_SOURCES.get(model_key)
    if src:
        subdir, g0key = src
        pat = os.path.join(_PROJECT_ROOT, "benchmark", "result", subdir, g0key, "*",
                           f"{g0key}_{tag}_benchmark*.csv")
        best = None
        for f in glob.glob(pat):
            if "_quarantine" in f:
                continue
            try:
                n = len(pd.read_csv(f, encoding="utf-8-sig", usecols=["id"]))
            except Exception:
                continue
            cur = (n, os.path.getmtime(f))
            if best is None or cur > best[0]:
                best = (cur, f)
        if best:
            df = pd.read_csv(best[1], encoding="utf-8-sig", dtype={"id": str})
            table = dict(zip(df["id"].astype(str), df["predicted"].fillna("").astype(str)))
            logger.info(f"[mainagent_vlm] _post 复用 G0：{g0key}_{tag} ← {best[1]}（{len(table)} 行）")
    with _G0_CACHE_LOCK:
        _G0_CACHE[cache_key] = table
    return table


# ============================== 变体（工具集 / 打包差异）==============================
@dataclass(frozen=True)
class VariantSpec:
    """变体语义（与历史模块一一对应）

    Attributes:
        tools: 第一步 ReAct agent 的工具集
        strip_dup_knowledge: 是否剥离 rag_rscsv 输出内置的 [RAG Retrieval Reference] 知识库段
                             （与独立知识库工具输出重复；老模块对 base/wof/wok 都做了剥离）
        drop_system: 视觉轮不发送 system（_-Format 的 wof 语义）
        backend: 走"后端化 RAG"：检索照旧，但先由 doubao-1.5-lite 二次加工成紧凑提示再喂视觉模型
        post_refine: 走"后置加工"：**视觉模型先仅凭图出答案**（G0 路径），
                     再由 doubao-1.5-lite 结合检索结果润色成最终答案。
                     与 backend 的区别是顺序相反——backend 是"先压缩检索再喂图"，
                     post_refine 是"先图答再加工"，专治上下文装不下 RAG 的小模型
                     （SAR-GPT 2600 tokens / TinyGPT-V 2048 tokens）。
        trace: get_last_trace 取哪个服务的检索轨迹（membership=隶属度 / slice=切片 / knowledge=知识库）
    """

    tools: tuple
    strip_dup_knowledge: bool
    drop_system: bool
    backend: bool
    post_refine: bool
    trace: str


# VariantSpec 字段顺序：(tools, strip_dup_knowledge, drop_system, backend, post_refine, trace)
VARIANTS: dict[str, VariantSpec] = {
    # base：知识库检索 + 隶属度切片检索 + 格式化输出
    "base": VariantSpec((rag_knowledge_context, rag_rscsv), True, False, False, False, "membership"),
    # _knowledge：仅阶段0 知识库检索（-Example）
    "knowledge": VariantSpec((rag_knowledge_context,), False, False, False, False, "knowledge"),
    # _rscsv：知识库检索 + 全量切片检索（隶属度混合检索降级）
    "rscsv": VariantSpec((rag_knowledge_context, rag_rscsv_rscsv), False, False, False, False, "slice"),
    # _wok：仅隶属度切片检索（-Prior，去掉知识库检索）
    "wok": VariantSpec((rag_rscsv,), True, False, False, False, "membership"),
    # _wof：工具同 base，但视觉轮不带 system prompt（-Format）
    "wof": VariantSpec((rag_knowledge_context, rag_rscsv), True, True, False, False, "membership"),
    # _backend：工具同 base，但检索文本先经 doubao-1.5-lite 压缩成紧凑提示
    "backend": VariantSpec((rag_knowledge_context, rag_rscsv), True, False, True, False, "membership"),
    # ---- _post 的三要素消融（2026-09-21）：在 _post 链路上分别摘掉一个要素 ----
    # -Examples：加工时只检索知识库，不给多视角解译范例
    "post_knowledge": VariantSpec((rag_knowledge_context,), False, False, False, True, "knowledge"),
    # -Format：加工提示词去掉输出格式约束，且视觉轮不带 system（同 base 档 _wof）
    "post_wof": VariantSpec((rag_knowledge_context, rag_rscsv), True, True, False, True, "membership"),
    # -Prior：加工时只检索隶属度切片，不给领域先验知识
    "post_wok": VariantSpec((rag_rscsv,), True, False, False, True, "membership"),
    # _post：**视觉模型先仅凭图出答案**，再由 doubao-1.5-lite 结合检索结果润色
    #        （专治上下文装不下 RAG 的小模型；检索工具与 base 相同）
    "post": VariantSpec((rag_knowledge_context, rag_rscsv), True, False, False, True, "membership"),
    # _post_rscsv：_post 链路的 G1 降级对照 —— 检索走**全量切片精确检索**
    #        （rag_rscsv_rscsv，不做隶属度路由），其余与 _post 完全一致。
    #        用途：在 _post 链路上复现「隶属度路由 vs 全量检索」的**加速-精度**权衡，
    #        与 SC 链的 _rscsv 严格同构。
    "post_rscsv": VariantSpec((rag_knowledge_context, rag_rscsv_rscsv), False, False, False, True, "slice"),
}

# MODEL_KEY 前缀与后缀（顺序：长后缀在前，避免 "_wof"/"_wok" 之类的短后缀误匹配）
# ⚠️ "_post_*" 必须排在 "_knowledge"/"_wof"/"_wok"/"_post" **之前**，否则
#    agent-text-sargpt_post_wof 会先被 "_wof" 匹配掉，解析成 (sargpt_post, wof)。
KEY_PREFIX = "agent-text-"
VARIANT_SUFFIXES = ("_post_knowledge", "_post_wof", "_post_wok", "_post_rscsv",
                    "_knowledge", "_backend", "_rscsv", "_wof", "_wok", "_post")


def parse_variant(variant_key: str) -> tuple[str, str]:
    """把 MODEL_KEY 解析成 (profile_key, variant_name)

    "agent-text-internvl2_5-8b_knowledge" → ("internvl2_5-8b", "knowledge")
    "agent-text-imagerag"                 → ("imagerag", "base")
    """
    if not variant_key.startswith(KEY_PREFIX):
        raise ValueError(f"变体名必须以 {KEY_PREFIX!r} 开头: {variant_key!r}")
    rest = variant_key[len(KEY_PREFIX):]
    for suffix in VARIANT_SUFFIXES:
        if rest.endswith(suffix):
            model_part = rest[: -len(suffix)]
            variant = suffix[1:]
            if model_part.lower() in PROFILE_ALIASES:
                return PROFILE_ALIASES[model_part.lower()], variant
    if rest.lower() in PROFILE_ALIASES:
        return PROFILE_ALIASES[rest.lower()], "base"
    raise ValueError(
        f"未知变体 {variant_key!r}：模型段须在 {sorted(set(PROFILE_ALIASES))} 中，"
        f"后缀须为 {VARIANT_SUFFIXES} 之一（或无后缀）"
    )


def limit_rag_qa(rag: str, max_pairs: int) -> str:
    """按 Q/A 对数量截断 RAG（与 agent/mainagent_tinygptv.py 的 _limit_rag_qa 逐字一致）

    'Q: ' 开头的片段视为一个切片对，最多保留前 max_pairs 个；非 Q/A 片段（参考资料、隶属度说明）全部保留。
    """
    parts = re.split(r"(?=Q: )", rag)
    qa_seen = 0
    kept = []
    for part in parts:
        if part.startswith("Q: "):
            if qa_seen >= max_pairs:
                continue
            qa_seen += 1
        kept.append(part)
    return "".join(kept)


def _model_instance(attr: str):
    """按 profile 的 model_attr 取模型实例（用 globals 取，避免 profile 表里写死实例对象）"""
    return globals()[attr]


class _BaseMainAgent(ThreadLocalRequestState):
    """通用两步式 agent（视觉模型 + 变体由 configure() 绑定的 _variant_key 决定）"""

    _variant_key: str = ""   # configure() 在子类上覆写

    def __init__(self):
        if not self._variant_key:
            raise RuntimeError(
                "mainagent_vlm.MainAgent 需先绑定变体："
                "请用 benchmark/models/main_agent.py 的 MainAgentClient（它会调 configure）；"
                "手工使用请 `MainAgent = mainagent_vlm.configure('agent-text-<模型>[_<变体>]')`"
            )
        self._init_request_state()   # per-request 状态放线程局部（并发复用同一实例）

        self.profile_key, self.variant_name = parse_variant(self._variant_key)
        self.profile = PROFILES[self.profile_key]
        self.variant = VARIANTS[self.variant_name]
        if not self.profile.measured:
            logger.warning(
                f"[mainagent_vlm] {self._variant_key}: profile {self.profile_key} 未实测（{self.profile.note}）"
            )
        if self.variant.drop_system and self.profile.packing != "system_user":
            # wof = 视觉轮不带 system；user_only 档本来就不发 system → wof 与 base 等价（不是 bug，是档位退化）
            logger.info(
                f"[mainagent_vlm] {self._variant_key}: packing=user_only 本就不发 system，"
                f"_wof 与 base 在打包上等价（该对照仅对 system_user 档有意义）"
            )

        self.tools = list(self.variant.tools)
        self.agent = create_agent(
            # 第一步工具调用 agent 统一走 step1_agent_model（2026-09-28 起为 qwen3.8-27B）
            model=step1_agent_model,
            tools=self.tools,
            system_prompt=load_system_prompts(),
            middleware=[log_before_model, monitor_tool],
        )
        self.vision_model = _model_instance(self.profile.model_attr)

    # ---------------- 第一步：收集 RAG 文本 ----------------
    def _build_agent_messages(self, query: str, history=None) -> list:
        """构造 agent（文本）输入消息：历史文本 + 当前问题"""
        messages = []
        for h in history or []:
            content = h.get("content", "")
            if h.get("role") == "user":
                messages.append(HumanMessage(content=content))
            else:
                messages.append(AIMessage(content=content))
        messages.append(HumanMessage(content=query))
        return messages

    def _collect_rag(self, query: str, history=None) -> str:
        """调第一步 agent 并抽取工具返回的检索文本（返回原始 RAG 文本，未做任何截断）"""
        agent_input = {"messages": self._build_agent_messages(query, history)}
        # 2026-10-06 护栏：部分"病理行"在健康隧道下会陷入无限工具循环（实测消息数 +2/轮、涨到 1300+，
        # cell 永不完成、且持续以巨型上下文烧 qwen38）。recursion_limit=1000 超步（≈2000 消息）——
        # 正常行 ≤20 轮、观测到的"重行"峰值 623 条消息，均远低于此；只终止真正的无限循环（该行
        # 以 GraphRecursionError 计失败行，cell 得以完成）。
        result = self.agent.invoke(agent_input, config={"recursion_limit": 1000})
        messages = result["messages"]

        rag_parts = []
        for msg in messages:
            if isinstance(msg, ToolMessage):
                content = msg.content
                if isinstance(content, list):
                    # 有些工具可能返回分段内容，统一转为字符串
                    text = " ".join(str(part) for part in content)
                else:
                    text = str(content)
                # 2026-10-12 SKIP_SLICE：判定须在剥离前（剥离后 [RAG Retrieval Reference] 前缀即消失，
                # 旧实现放在剥离后 → 对 strip_dup_knowledge=True 的档（base/wok）是静默 no-op）
                if os.environ.get("RAG_SKIP_SLICE") == "1" and text.lstrip().startswith("[RAG Retrieval Reference]"):
                    continue
                if self.variant.strip_dup_knowledge and text.startswith("[RAG Retrieval Reference]"):
                    # 剥离 rag_rscsv 内置的知识库段（与独立知识库工具输出重复），只留切片主体
                    marker = "\n\n==============================\n\n"
                    text = text.split(marker, 1)[1] if marker in text else text
                rag_parts.append(text)
        joined = "\n\n".join(rag_parts)
        # 2026-10-01 实验开关：把切片里的**具体方位**打码成 <location>。
        # 依据（报告 §12.4）：JL1 上检索到的切片是**别的图像对**问同一件事的近重复题，
        # 其答案带那些图像对的方位，模型直接照抄 ⇒ Where 类掉到 5.3%（不注入反而是 20.5%）。
        # 全量 1000 题实测：四个题型**全部为正**（总体 +2.4pp）。
        # 默认关闭，避免影响既有结论；开启：RAG_MASK_LOCATIONS=1
        if os.environ.get("RAG_MASK_LOCATIONS") == "1":
            joined = _mask_locations(joined)
        # 2026-10-03 实验开关：把切片截成只剩问题（去掉可照抄的答案断言）。
        # 与方位打码的区别：打码只去掉方位，本开关去掉**全部**具体断言（地物/数量/变化方向）。
        # 开启：RAG_Q_ONLY=1
        if os.environ.get("RAG_Q_ONLY") == "1":
            joined = _strip_answers(joined)
        return joined

    # ---------------- 第二步：打包 + 视觉模型出答案 ----------------
    def _invoke_text_model(self, prompt: str) -> str:
        """调 doubao-1.5-lite 做一次纯文本加工（抽成独立方法，便于测试注入替身）"""
        resp = step1_agent_model.invoke([HumanMessage(content=prompt)])
        return resp.content if isinstance(resp.content, str) else str(resp.content)

    def _backend_hint(self, query: str, rag_context: str) -> str:
        """后端化 RAG：让 doubao-1.5-lite 把检索内容压成一段紧凑提示（控制在档位预算内）"""
        budget = self.profile.backend_hint_chars
        prompt = BACKEND_PROMPT.format(
            budget=budget,
            question=query,
            rag=rag_context[:BACKEND_RAW_RAG_CHARS],
        )
        try:
            hint = self._invoke_text_model(prompt)
        except Exception as e:
            logger.error(f"[mainagent_vlm] _backend 二次加工失败，退化为截断原文: {e}", exc_info=True)
            return rag_context[:budget]
        hint = " ".join(hint.split()).strip()
        # 硬兜底：LLM 不遵守字符预算时按预算截断（保证视觉模型上下文不超限）
        hint = hint[:budget]
        logger.info(
            f"[mainagent_vlm] _backend 二次加工: 检索原文 {len(rag_context)} 字符 → 紧凑提示 {len(hint)} "
            f"字符（预算 {budget}；压缩比 {len(hint) / max(len(rag_context), 1):.1%}）"
        )
        return hint

    def _build_vision_messages(self, query: str, effective_context: str, image_parts: list) -> list:
        """按 profile 的 packing 策略打包视觉轮消息

        system_user：SystemMessage(prompts/agent_prompt.txt) + HumanMessage(问题+RAG+图片)
        user_only  ：HumanMessage(问题+RAG+图片)，RAG 与格式要求全在 user（模板无 system 分支）；
                     先截断（问题+RAG）再追加格式要求，保证格式指令不被截掉（与老 tinygptv 一致）

        引导语与格式要求的语言由 profile.prompt_lang 决定（实测见 FORMAT_SUFFIX_EN 处说明）。
        """
        if self.profile.prompt_lang == "en":
            intro = HINT_INTRO_EN if self.variant.backend else RAG_INTRO_EN
        else:
            intro = HINT_INTRO_ZH if self.variant.backend else RAG_INTRO_ZH

        if self.profile.packing == "user_only":
            user_text = query
            if effective_context:
                user_text += f"{intro}{effective_context}"
            cap = self.profile.max_user_text_chars
            if cap and len(user_text) > cap:
                user_text = user_text[:cap]
            user_text += self.profile.format_suffix or ""
            return [HumanMessage(content=[{"type": "text", "text": user_text}, *image_parts])]

        user_text = query
        if effective_context:
            user_text += f"{intro}{effective_context}"
        cap = self.profile.max_user_text_chars
        if cap and len(user_text) > cap:
            user_text = user_text[:cap]
        messages = []
        # 视觉轮 system 从 prompts/agent_prompt.txt 加载（_wof 变体不发 system）；user_only 档不加载
        if not self.variant.drop_system:
            messages.append(SystemMessage(content=load_agent_prompts()))
        messages.append(HumanMessage(content=[{"type": "text", "text": user_text}, *image_parts]))
        return messages

    _RAG_MARKERS = (RAG_INTRO_ZH, RAG_INTRO_EN)

    def _stream_vision_with_fallback(self, vision_messages):
        """视觉调用：上下文超限（400 maximum context length）时逐次砍半检索背景重试。

        2026-10-09 加（与 mainagent_internVL*.py 同款修复）：Qwen2.5-VL 系 rscsv 有
        单行在 8192 上限下 400（"input length exceeds model's maximum context"），
        旧实现直接写"视觉模型出错"占位行（判题计错）。现对超长行优雅降级——按检索
        背景标记切开 user 文本，背景逐次减半（1/2 → 1/4 → 全撤），最多重试 3 次；
        正常行第一次即成功，与旧行为完全一致。
        """
        def shrink(factor):
            msgs = []
            for m in vision_messages:
                if isinstance(m, HumanMessage) and isinstance(m.content, list):
                    parts = []
                    for item in m.content:
                        if isinstance(item, dict) and item.get("type") == "text":
                            txt = item.get("text", "")
                            for marker in self._RAG_MARKERS:
                                if marker and marker in txt:
                                    head, _, tail = txt.partition(marker)
                                    keep = tail[: max(1, int(len(tail) * factor))] if factor > 0 else ""
                                    parts.append({**item, "text": head + (marker + keep if keep else "")})
                                    break
                            else:
                                parts.append(item)
                        else:
                            parts.append(item)
                    msgs.append(HumanMessage(content=parts))
                else:
                    msgs.append(m)
            return msgs

        attempts = [vision_messages] + [shrink(f) for f in (0.5, 0.25, 0.0)]
        any_emitted = False
        for idx, msgs in enumerate(attempts):
            started = False
            emitted = 0
            try:
                for chunk in self.vision_model.stream(msgs):
                    started = True
                    c = getattr(chunk, "content", None)
                    if c:
                        emitted += len(c) if isinstance(c, str) else 1
                    yield chunk
                any_emitted = any_emitted or bool(emitted)
                # ⚠️ 2026-10-09 修：思考型/RL 模型在"被砍半的上下文"上可能回一个
                # **零内容的成功完成**（实测 rs-hyre-r1：1200 字符上下文 → finish=stop、
                # content 空）。旧逻辑把它当成功直接返回 → 整行落空。
                # 现改为：一个 chunk 内容都没产出时继续往下一档降级（0.5→0.25→0.0）。
                if emitted == 0 and idx < len(attempts) - 1:
                    continue
                break
            except Exception as e:
                s = str(e).lower()
                if started or idx == len(attempts) - 1 \
                        or ("context length" not in s and "maximum context" not in s
                            and "input length" not in s):
                    raise
        # 最后一档兜底：全档零内容且图是大图 → 缩到 ≤1024px 重试一次
        # （2026-10-09 实测：rs-hyre 端点对 2048²/4.4MB 大图静默空回（流式）或 500（非流式），
        #  缩到 768px 后正常作答；上下文降级对它无效——是图像尺寸问题不是文本长度问题。
        #  只影响"本已整行落空"的行，其余行一个字节都不变。）
        if not any_emitted:
            msgs2 = self._downscale_vision_images(msgs)   # msgs=最后一次降级后的消息（避免又带全上下文 400）
            if msgs2 is not None:
                for chunk in self.vision_model.stream(msgs2):
                    yield chunk

    @staticmethod
    def _downscale_vision_images(vision_messages, max_side=1024, min_bytes=1_500_000):
        """把消息里 ≥min_bytes 的大图缩到 max_side（JPEG q88）；无图可缩时返回 None。"""
        try:
            import io

            from PIL import Image
        except Exception:
            return None
        changed = False
        msgs = []
        for m in vision_messages:
            if isinstance(m, HumanMessage) and isinstance(m.content, list):
                parts = []
                for item in m.content:
                    uri = ""
                    if isinstance(item, dict) and item.get("type") == "image_url":
                        uri = (item.get("image_url") or {}).get("url", "")
                    if uri.startswith("data:") and ";base64," in uri:
                        try:
                            head, _, b64 = uri.partition(";base64,")
                            raw = base64.b64decode(b64)
                            if len(raw) < min_bytes:
                                parts.append(item)
                                continue
                            im = Image.open(io.BytesIO(raw))
                            if max(im.size) <= max_side:
                                parts.append(item)
                                continue
                            im = im.convert("RGB")
                            im.thumbnail((max_side, max_side))
                            buf = io.BytesIO()
                            im.save(buf, "JPEG", quality=88)
                            new_uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
                            parts.append({**item, "image_url": {**(item.get("image_url") or {}), "url": new_uri}})
                            changed = True
                            continue
                        except Exception:
                            pass
                    parts.append(item)
                msgs.append(HumanMessage(content=parts))
            else:
                msgs.append(m)
        return msgs if changed else None

    def execute_stream(self, query: str, image_file=None, history=None):
        """两步式执行：第一步收 RAG（文本）→ 第二步视觉模型多模态流式出答案"""
        # 图片 → 多模态 content（先编码，失败即返回，避免白跑一轮检索）
        image_parts = []
        if image_file is not None:
            try:
                if hasattr(image_file, "seek"):
                    image_file.seek(0)
                image_bytes = image_file.read()
                image_type = getattr(image_file, "type", "image/jpeg") or "image/jpeg"
                base64_image = base64.b64encode(image_bytes).decode("utf-8")
                image_parts.append(
                    {"type": "image_url", "image_url": {"url": f"data:{image_type};base64,{base64_image}"}}
                )
            except Exception as e:
                logger.error(f"[MainAgent] 读取图像数据失败: {e}", exc_info=True)
                yield "无法读取上传图像，请重试。"
                return

        # ================= _post 分支：顺序反转（先图答 → 再检索 → 文本加工）=================
        # 适用：上下文装不下 RAG 的小模型（SAR-GPT 2600 / TinyGPT-V 2048）。
        # 基模走 G0 路径（只喂图+问题，上下文天然够），检索资料改由 32k 上下文的
        # doubao-1.5-lite 消费并润色。见 POST_REFINE_PROMPT 处的说明。
        if self.variant.post_refine:
            yield from self._execute_post_refine(query, image_parts, history)
            return

        # ----- 第一步：doubao-1-5-lite agent 收集 RAG 信息（仅文本）-----
        try:
            rag_context = self._collect_rag(query, history)
        except Exception as e:
            logger.error(f"[MainAgent] Agent 调用失败: {e}", exc_info=True)
            yield f"执行出错：{str(e)}"
            return

        # 小模型对 Q/A 切片对数量敏感（≥10 对触发空输出）→ 按档位上限裁剪
        if self.profile.max_qa_pairs:
            rag_context = limit_rag_qa(rag_context, self.profile.max_qa_pairs)

        # ----- 第二步：确定真正喂给视觉模型的检索上下文 -----
        if self.variant.backend:
            # 后端化 RAG：原始检索文本不再进视觉 prompt，改由 doubao-1.5-lite 二次加工成紧凑提示
            effective_context = self._backend_hint(query, rag_context) if rag_context.strip() else ""
        else:
            effective_context = rag_context

        # get_rag_output() 返回"实际进入视觉提示的检索上下文"（IG/ID 度量的就是它；
        # 与老 tinygptv 档一致：返回的是 QA 裁剪后的文本，不含 user 文本截断）
        self._last_rag_context = effective_context   # mixin 提供的线程局部 property
        # 调试/取证用的 per-request 状态同样放线程局部（并发复用同一实例时不能落 self，
        # 那正是 benchmark 之前修掉的"上下文串扰"缺陷类型）
        self._req_local.last_raw_rag_context = rag_context

        vision_messages = self._build_vision_messages(query, effective_context, image_parts)
        self._req_local.last_vision_messages = vision_messages

        try:
            for chunk in self._stream_vision_with_fallback(vision_messages):
                if hasattr(chunk, "content") and chunk.content:
                    if isinstance(chunk.content, str):
                        yield chunk.content
                    elif isinstance(chunk.content, list):
                        # 极少数模型可能返回 list，按文本拼接
                        yield "".join(item.get("text", "") for item in chunk.content if isinstance(item, dict))
        except Exception as e:
            logger.error(f"[MainAgent] 视觉模型生成失败: {e}", exc_info=True)
            yield f"视觉模型出错：{str(e)}"

    # ---------------- _post 分支实现 ----------------
    def _vision_answer_once(self, query: str, image_parts: list) -> str:
        """`_post` 第一步：视觉模型**仅凭图与问题**出一次答案。

        ⚠️ 2026-10-03 用户定案（A 方案）：**这一步必须与 G0 完全一致**，因为 SC_post 的
        定义就是「先得到 G0，再用 Qwen3.8-27B 对 G0 结果做纯文字修改」。原实现走
        `_build_vision_messages(query, "", image_parts)`，在 system_user 档会额外带上
        `SystemMessage(prompts/agent_prompt.txt)`——比 G0 多一条 system，导致**无法直接复用
        已有的 G0 结果**（G0 用的是 `prompts/default_prompt.txt` = "Question: {question}"，
        无 system；见 benchmark/models/base_model.py 的调用）。

        故此处改为与 G0 逐项对齐：同 prompt 模板、同消息顺序（图在前、文在后）。
        需要复现改动前的旧 `_post` 结果时：设 `POST_STEP1_LEGACY=1`。
        """
        if os.environ.get("POST_STEP1_LEGACY") == "1":
            messages = self._build_vision_messages(query, "", image_parts)
        else:
            # 与 G0 对齐：DEFAULT_PROMPT 模板 + 图在前文在后（照抄 base_model.BaseAPIClient.call）
            text = prompt_config.DEFAULT_PROMPT.format(question=query)
            messages = [HumanMessage(content=[*image_parts, {"type": "text", "text": text}])]
        self._req_local.last_vision_messages = messages
        parts = []
        for chunk in self.vision_model.stream(messages):
            content = getattr(chunk, "content", None)
            if not content:
                continue
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                parts.append("".join(item.get("text", "") for item in content if isinstance(item, dict)))
        return "".join(parts).strip()

    def _g0_base_answer(self, query: str, image_parts: list) -> str:
        """POST_REUSE_G0=1：**直接使用当前行在 G0 表里的结果**（不再次识别图片）。

        2026-10-03 用户定案：SC_post 的定义就是「先得到 G0，再用 qwen3.8-27B 对 G0 结果
        做纯文字 agent 加工」。查不到（无行 id / G0 表缺该行）→ 回退重跑一次视觉问答并打警告。
        """
        row_id = get_current_row_id()
        tag = os.environ.get("DATASET_TAG", "val")
        if row_id:
            ans = _load_g0_answers(self.profile.key, tag).get(str(row_id), "")
            if ans.strip():
                return ans
        logger.warning(
            f"[mainagent_vlm] _post 复用 G0 未命中（profile={self.profile.key} "
            f"id={row_id} tag={tag}），回退到重跑一次视觉问答")
        return self._vision_answer_once(query, image_parts)

    def _execute_post_refine(self, query: str, image_parts: list, history=None):
        """SC_post：取 G0 结果（POST_REUSE_G0=1）→ 检索参考例子 → qwen3.8-27B 纯文字加工出最终答案。"""
        # 第一步：基模答案。
        # 2026-10-03 用户定案：**直接使用 G0 的结果**（视觉识别只在 G0 发生一次，
        # 不涉及再次识别图片）；POST_REUSE_G0=1 时按行 id 查 G0 表，未命中回退旧行为。
        try:
            if os.environ.get("POST_REUSE_G0") == "1":
                base_answer = self._g0_base_answer(query, image_parts)
            else:
                base_answer = self._vision_answer_once(query, image_parts)
        except Exception as e:
            logger.error(f"[MainAgent] _post 基模推理失败: {e}", exc_info=True)
            yield f"视觉模型出错：{str(e)}"
            return
        self._req_local.last_base_answer = base_answer

        # 第二步：检索（与 base 档同工具集；失败不致命——退化为直接输出基模答案）
        try:
            rag_context = self._collect_rag(query, history)
        except Exception as e:
            logger.error(f"[MainAgent] _post 检索失败，仅输出基模答案: {e}", exc_info=True)
            yield base_answer
            return

        if self.profile.max_qa_pairs:
            rag_context = limit_rag_qa(rag_context, self.profile.max_qa_pairs)

        # IG/ID 度量的仍是"进入最终答案的检索内容"，与其它档口径一致
        self._last_rag_context = rag_context
        self._req_local.last_raw_rag_context = rag_context

        if not rag_context.strip():
            yield base_answer
            return

        # 第三步：文本加工（32k 上下文，检索原文直接给，不截断到视觉模型的预算）
        # -Format 档（drop_system）用去掉输出格式约束的提示词，见 POST_REFINE_PROMPT_WOF
        tpl = POST_REFINE_PROMPT_WOF if self.variant.drop_system else POST_REFINE_PROMPT
        prompt = tpl.format(
            question=query,
            base_answer=base_answer or "（视觉模型未给出答案）",
            rag=rag_context[:POST_REFINE_RAW_RAG_CHARS],
        )
        try:
            refined = self._invoke_text_model(prompt)
        except Exception as e:
            logger.error(f"[MainAgent] _post 加工失败，回退基模答案: {e}", exc_info=True)
            yield base_answer
            return
        logger.info(
            f"[mainagent_vlm] _post 加工: 基模答案 {len(base_answer)} 字符 + 检索 "
            f"{len(rag_context)} 字符 → 最终 {len(refined)} 字符"
        )
        yield refined.strip() or base_answer

    # ---------------- 统计接口（与老模块语义一致）----------------
    def get_last_trace(self):
        """获取最后一次检索的过程记录（按变体取对应服务的轨迹，供 benchmark 检索耗时统计）"""
        if self.variant.trace == "knowledge":
            return _get_service("rag").get_last_trace()
        if self.variant.trace == "slice":
            return _get_service("rag_rscsv_service_rscsv").get_last_trace()
        return _get_service("rag_rscsv_service").get_last_trace()

    def get_tool_hit_stats(self):
        """隶属度命中统计（知识库/切片检索无隶属度命中概念 → 返回空）"""
        if self.variant.trace == "membership":
            from rag.services.membership_service import MembershipHybridService
            stats = MembershipHybridService.get_membership_stats_static()
            return {"rag_rscsv": stats["hit_rate"]}
        return {}

    def get_rag_output(self) -> str:
        """最后一次调用实际进入视觉提示的检索上下文（_backend 档为压缩后的紧凑提示）"""
        return getattr(self, "_last_rag_context", "")

    def get_raw_rag_output(self) -> str:
        """最后一次调用的原始检索文本（_backend 档用来核对压缩比；其它档与 get_rag_output 相同）"""
        return getattr(self._req_local, "last_raw_rag_context", "")

    def get_last_vision_messages(self) -> list:
        """最近一次视觉轮消息（调试/等价性测试用；线程局部）"""
        return getattr(self._req_local, "last_vision_messages", [])


def configure(variant_key: str) -> type:
    """把变体名绑定成一个 MainAgent 子类并返回（不改模块全局状态 → 同进程多变体不串扰）

    Args:
        variant_key: benchmark 的 MODEL_KEY，如 "agent-text-geochat_wok"

    Returns:
        可直接无参构造的 MainAgent 子类
    """
    profile_key, variant_name = parse_variant(variant_key)   # 早失败：配置错在建实例前就报错
    if profile_key not in PROFILES:
        raise ValueError(f"变体 {variant_key!r} 指向未注册的 profile {profile_key!r}")
    return type(
        "MainAgent",
        (_BaseMainAgent,),
        {
            "_variant_key": variant_key,
            "__doc__": f"两步式 agent（profile={profile_key}, variant={variant_name}，见 mainagent_vlm.PROFILES）",
        },
    )


# 默认导出：未 configure 时构造会给出明确报错（防止"忘了绑定变体"静默跑错模型）
MainAgent = _BaseMainAgent


if __name__ == "__main__":
    # 手工冒烟：python agent/mainagent_vlm.py [MODEL_KEY] [图像路径]
    import sys as _sys

    _key = _sys.argv[1] if len(_sys.argv) > 1 else "agent-text-imagerag"
    _img = _sys.argv[2] if len(_sys.argv) > 2 else ""
    _agent = configure(_key)()
    _query = "Is there evidence of water bodies, like ponds or streams, in this landscape?"
    _f = open(_img, "rb") if _img else None
    try:
        for _chunk in _agent.execute_stream(_query, image_file=_f):
            print(_chunk, end="", flush=True)
    finally:
        if _f:
            _f.close()
    print()

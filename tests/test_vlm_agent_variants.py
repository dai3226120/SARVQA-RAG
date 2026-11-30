# tests/test_vlm_agent_variants.py
"""回归测试：通用 profile 驱动的视觉模型 agent 变体（agent/mainagent_vlm.py + agent/mainagent_llm.py）

背景（2026-09-19 视觉模型变体矩阵）
--------------------------------------------------------------------------
40+ 个变体（8 视觉模型 × 5 变体 + _backend + 纯文本对照臂）收敛到两个通用模块，
靠 profile 表决定"用哪个视觉模型 / 怎么打包 / 截断预算多少"。收敛的代价是：
任何一个 profile 参数写错，影响的是一整列模型，而错误往往**静默**
（发出去的 prompt 依然 200，只是内容不对 / 关键指令被截掉）。

因此这里把"打包契约"钉死成测试：
1. tinygptv 档必须与老模块 agent/mainagent_tinygptv.py **逐字一致**（该档有历史结果，必须可比）；
2. user_only 档无论怎么截断，末尾的格式要求都不能被截掉（老 tinygptv 的核心教训）；
3. system_user 档的 _wof 必须真的不发 system 消息（-Format 消融的有效性）；
4. _backend 档必须把"原始检索文本"换成"压缩提示"（否则上下文容量问题没被解决）；
5. configure() 返回的是**变体绑定的类**，同进程多变体不串扰；
6. 未 configure 直接构造 MainAgent 必须报错（防止静默跑错模型）。

测试用替身（fake）替换 ReAct agent 与视觉模型，不联网、不落盘。
"""
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

import mainagent_tinygptv  # noqa: E402  (老模块：tinygptv 档的基准)
import mainagent_vlm
from mainagent_vlm import LEGACY_FORMAT_SUFFIX, PROFILES, parse_variant

# ---------------------------------------------------------------- 测试替身
QA_PAIR = (
    "Q: What is the SAR backscatter of calm water?\n"
    "A: Calm water surfaces act as specular reflectors and appear dark in SAR imagery.\n"
)
REFERENCE_HEAD = "参考资料：本段用于模拟知识库检索返回的通用遥感知识说明。\n"


def make_rag(n_pairs: int = 8, with_reference_prefix: bool = False) -> str:
    """构造一段典型 RAG 文本：可选 [RAG Retrieval Reference] 头 + 若干 Q/A 切片对"""
    body = REFERENCE_HEAD + QA_PAIR * n_pairs
    if with_reference_prefix:
        return "[RAG Retrieval Reference]\n" + body + "\n\n==============================\n\n切片正文"
    return body


class FakeGraph:
    """替身：第一步 ReAct agent（invoke 返回含 ToolMessage 的完整消息历史）"""

    def __init__(self, rag_text: str):
        self.rag_text = rag_text

    def invoke(self, _input):
        return {"messages": [
            AIMessage(content=""),
            ToolMessage(content=self.rag_text, tool_call_id="t1", name="rag_rscsv"),
        ]}


class FakeVision:
    """替身：视觉模型（记录收到的消息，回一段固定答案）"""

    def __init__(self):
        self.captured = []

    def stream(self, messages):
        self.captured.append(messages)
        yield AIMessage(content="a one-sentence answer")


def build_generic(variant_key: str, rag_text: str, hint=None):
    """构造通用模块的 agent 并接上替身；hint 给定时同时替换二次加工调用"""
    agent = mainagent_vlm.configure(variant_key)()
    agent.agent = FakeGraph(rag_text)
    agent.vision_model = FakeVision()
    if hint is not None:
        agent._invoke_text_model = lambda _prompt: hint
    return agent


def build_legacy_tinygptv(rag_text: str):
    """构造老 tinygptv 模块的 agent 并接上同一套替身"""
    agent = mainagent_tinygptv.MainAgent()
    agent.agent = FakeGraph(rag_text)
    agent.vision_model = FakeVision()
    return agent


def run(agent, query="Is there evidence of water bodies in this landscape?"):
    text = "".join(agent.execute_stream(query, image_file=None))
    return text, agent.vision_model.captured[-1]


# ---------------------------------------------------------------- 1. 与老模块逐字一致
def test_tinygptv_profile_matches_legacy_module_word_for_word():
    """通用模块的 tinygptv 档（base 变体）必须与 agent/mainagent_tinygptv.py 逐字一致

    ⚠️ 输入的 RAG 刻意**不带** "[RAG Retrieval Reference]" 头：老模块不剥离该段，
    新模块对含 rag_rscsv 的变体会剥离（见下一个测试），那是已知且有意为之的差异。
    本测试锁定的是其余全部打包细节（Q/A 裁剪、字符截断、格式要求位置、消息结构）。
    """
    rag = make_rag(n_pairs=8)
    legacy_text, legacy_msgs = run(build_legacy_tinygptv(rag))
    new_text, new_msgs = run(build_generic("agent-text-tinygptv", rag))

    assert legacy_text == new_text == "a one-sentence answer"
    assert len(legacy_msgs) == len(new_msgs) == 1
    assert isinstance(new_msgs[0], HumanMessage)
    # 逐字一致（消息条数 / 类型 / user 文本 / 无 system）
    assert new_msgs[0].content[0]["text"] == legacy_msgs[0].content[0]["text"]
    assert not any(isinstance(m, SystemMessage) for m in new_msgs)

    user_text = new_msgs[0].content[0]["text"]
    # ⚠️ tinygptv 档的格式要求必须逐字等于老模块原文（有历史结果，改一个字都不可比）
    assert PROFILES["tinygptv"].format_suffix == LEGACY_FORMAT_SUFFIX
    assert user_text.endswith(LEGACY_FORMAT_SUFFIX)
    # Q/A 裁剪到 5 对（第 6 对起不得出现）
    assert user_text.count("Q: ") == 5
    # 截断口径：问题+RAG 截到 3500 后再追加格式要求（与老模块 MAX_USER_TEXT_CHARS 一致）
    assert len(user_text) <= PROFILES["tinygptv"].max_user_text_chars + len(LEGACY_FORMAT_SUFFIX)


def test_tinygptv_profile_strips_duplicated_knowledge_section():
    """已知差异（有意）：新模块对含 rag_rscsv 的变体剥离内置知识库段，老模块不剥离

    剥离的是与独立知识库工具输出重复的段落（mainagent_internVL 的处理方式），
    对 3500 字符预算的小模型尤其重要（重复段会挤掉切片正文）。
    本测试把这个差异**钉死**，避免以后被误当成 bug 悄悄"修回去"。
    """
    rag = make_rag(n_pairs=8, with_reference_prefix=True)
    legacy_msgs = run(build_legacy_tinygptv(rag))[1]
    new_msgs = run(build_generic("agent-text-tinygptv", rag))[1]

    legacy_text = legacy_msgs[0].content[0]["text"]
    new_text = new_msgs[0].content[0]["text"]
    assert "[RAG Retrieval Reference]" in legacy_text          # 老模块原样保留
    assert "[RAG Retrieval Reference]" not in new_text         # 新模块剥离
    assert len(new_text) <= len(legacy_text)


# ---------------------------------------------------------------- 2. 截断不能吃掉格式要求
@pytest.mark.parametrize("model_key", ["agent-text-tinygptv", "agent-text-skyeyegpt",
                                       "agent-text-geochat", "agent-text-sargpt"])
def test_user_only_packing_never_truncates_format_instruction(model_key):
    """user_only 档：无论 RAG 多长，末尾格式要求必须保留，且总长不超预算"""
    profile = PROFILES[parse_variant(model_key)[0]]
    assert profile.packing == "user_only"
    _, msgs = run(build_generic(model_key, make_rag(n_pairs=400)))

    assert len(msgs) == 1 and isinstance(msgs[0], HumanMessage)
    user_text = msgs[0].content[0]["text"]
    assert user_text.endswith(profile.format_suffix)
    assert len(user_text) <= profile.max_user_text_chars + len(profile.format_suffix)


def test_geochat_uses_english_instructions():
    """geochat 档必须用英文引导语+英文格式要求

    实测（archive/tmp-scripts/wsb_probe_suffix_lang.py）：中文指令下 6/6 条答案变中文
    （语言与英文数据集答案错配 → cosine 被拉垮），英文指令下 0/6 中文。这个决策必须钉住，
    否则以后有人"统一多语言模板"时会静默把 geochat 的指标改坏。
    """
    profile = PROFILES["geochat"]
    assert profile.prompt_lang == "en"
    assert profile.format_suffix == mainagent_vlm.FORMAT_SUFFIX_EN
    assert not any("一" <= ch <= "鿿" for ch in profile.format_suffix)

    _, msgs = run(build_generic("agent-text-geochat", make_rag()))
    user_text = msgs[0].content[0]["text"]
    assert "The following retrieved background information" in user_text


# ---------------------------------------------------------------- 3. system_user：_wof 真的不发 system
@pytest.mark.parametrize("model_key", ["agent-text-imagerag", "agent-text-internvl2_5-8b"])
def test_wof_drops_system_for_system_user_profiles(model_key):
    """system_user 档：base 发 system（-Format 的对照基准），_wof 不发"""
    _, base_msgs = run(build_generic(model_key, make_rag()))
    _, wof_msgs = run(build_generic(f"{model_key}_wof", make_rag()))

    assert isinstance(base_msgs[0], SystemMessage)
    assert len(base_msgs) == 2 and isinstance(base_msgs[1], HumanMessage)
    assert not any(isinstance(m, SystemMessage) for m in wof_msgs)
    # 只有 system 的差异：user 文本必须一致（否则 _wof 消融就不干净了）
    assert base_msgs[1].content[0]["text"] == wof_msgs[0].content[0]["text"]


# ---------------------------------------------------------------- 4. _backend 换掉原始检索文本
@pytest.mark.parametrize("model_key", ["agent-text-imagerag", "agent-text-tinygptv"])
def test_backend_replaces_raw_rag_with_compact_hint(model_key):
    """_backend 档：视觉 prompt 里必须是压缩提示（不是原始检索文本），且长度不超预算"""
    profile = PROFILES[parse_variant(model_key)[0]]
    rag = make_rag(n_pairs=200)
    hint = "资料提示：" + "compact-hint " * 50
    agent = build_generic(f"{model_key}_backend", rag, hint=hint)
    _, msgs = run(agent)

    user_text = next(m for m in msgs if isinstance(m, HumanMessage)).content[0]["text"]
    assert "compact-hint" in user_text                     # 送进去的是压缩提示
    assert "What is the SAR backscatter of calm water" not in user_text  # 原始检索文本没进去
    assert "提炼的提示" in user_text or "condensed hint" in user_text
    assert len(agent.get_rag_output()) <= profile.backend_hint_chars
    assert len(agent.get_raw_rag_output()) > len(agent.get_rag_output())


def test_backend_hard_truncates_hint_when_llm_ignores_budget():
    """LLM 不守字符预算时，模块必须自己按预算硬截断（否则视觉模型照样超上下文）"""
    profile = PROFILES["tinygptv"]
    agent = build_generic("agent-text-tinygptv_backend", make_rag(),
                          hint="x" * (profile.backend_hint_chars * 3))
    run(agent)
    assert len(agent.get_rag_output()) <= profile.backend_hint_chars


def test_backend_skips_second_pass_when_no_retrieval_text():
    """没有检索文本时不做多余的二次加工调用（省一次 LLM 往返）"""
    agent = build_generic("agent-text-imagerag_backend", rag_text="")
    called = []
    agent._invoke_text_model = lambda p: called.append(p) or "不该被调用"
    run(agent)
    assert called == []
    assert agent.get_rag_output() == ""


# ---------------------------------------------------------------- 5. 变体名解析
@pytest.mark.parametrize("key,expected", [
    ("agent-text-imagerag", ("imagerag", "base")),
    ("agent-text-imagerag_backend", ("imagerag", "backend")),
    ("agent-text-internvl2_5-8b_knowledge", ("internvl2_5-8b", "knowledge")),  # 模型段含下划线
    ("agent-text-internvl3-8b_rscsv", ("internvl3-8b", "rscsv")),
    ("agent-text-internVL_wok", ("internvl3_5-8b", "wok")),                    # 历史写法
    ("agent-text-tinygptv_wof", ("tinygptv", "wof")),
    ("agent-text-sargpt", ("sargpt", "base")),
])
def test_parse_variant_matrix(key, expected):
    assert parse_variant(key) == expected


@pytest.mark.parametrize("bad", ["imagerag", "agent-text-nosuchmodel", "agent-text-imagerag_unknown"])
def test_parse_variant_rejects_unknown(bad):
    with pytest.raises(ValueError):
        parse_variant(bad)


# ---------------------------------------------------------------- 6. configure 语义
def test_configure_binds_variant_without_global_state_bleed():
    """两个变体在同一进程里必须互不串扰（这就是 configure 返回类、而非改模块全局的原因）"""
    cls_a = mainagent_vlm.configure("agent-text-imagerag")
    cls_b = mainagent_vlm.configure("agent-text-geochat")
    a, b = cls_a(), cls_b()

    assert a._variant_key == "agent-text-imagerag"
    assert b._variant_key == "agent-text-geochat"
    assert a.profile.packing == "system_user" and b.profile.packing == "user_only"
    assert a.profile.max_user_text_chars != b.profile.max_user_text_chars


def test_unconfigured_main_agent_raises():
    """忘了绑定变体时立刻报错，而不是用默认模型静默跑出一批错结果"""
    with pytest.raises(RuntimeError, match="configure"):
        mainagent_vlm.MainAgent()


# ---------------------------------------------------------------- 7. 纯文本对照臂
def test_llm_text_arms_differ_only_by_retrieval():
    """llm-direct/llm-rag 必须：同一模型、都不看图、唯一差异是检索开关"""
    import mainagent_llm

    direct = mainagent_llm.configure("llm-direct")()
    rag = mainagent_llm.configure("llm-rag")()

    assert direct.tools == []                       # 不检索
    assert [t.name for t in rag.tools] == ["rag_knowledge_context", "rag_rscsv"]  # 与 agent 系列同款工具
    # 同一个 doubao-1.5-lite 实例（纯文本臂不另开模型，保证与视觉臂的第一步 agent 一致）
    assert direct.model is rag.model


def test_llm_text_arms_drop_image():
    """纯文本臂必须不带图（image_file 传进来也要丢掉）"""
    import io

    import mainagent_llm

    agent = mainagent_llm.configure("llm-direct")()
    sent = {}

    class _FakeStreamGraph:
        def stream(self, _input, stream_mode=None):
            sent["messages"] = _input["messages"]
            yield {"messages": [AIMessage(content="ok")]}

    agent.agent = _FakeStreamGraph()
    list(agent.execute_stream("Question: any water?", image_file=io.BytesIO(b"fake-image-bytes")))

    content = sent["messages"][-1].content
    assert isinstance(content, list) and content[0]["type"] == "text"
    assert not any(part.get("type") == "image_url" for part in content)


def test_llm_text_arm_configure_rejects_unknown_variant():
    import mainagent_llm

    with pytest.raises(ValueError):
        mainagent_llm.configure("llm-something")


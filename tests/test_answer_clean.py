# -*- coding: utf-8 -*-
"""答案净化层单测（2026-10-03 用户定案）。

用例全部取自**真实污染形态**（SAR-TEXT val 矩阵实测扫描，见
docs/reports/2026-10-03-两部分任务矩阵与思考污染分析.md §4）：
  - InternVL3.5 的 `<think>…</think>` 与 `step N … answer:` 形态
  - qwen38-27b / minigptv2 的 `… **reasoning:** … [**final answer:** X]` 形态
  - geovista / qwen25vl-3b 的 ReAct 回声（`*thought:* / *action:*`）
  - 拒答（无正文可留 → 回退原文）与"文风类"（不纳入净化，原样通过）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.answer_clean import clean_answer, clean_enabled  # noqa: E402


def test_internvl35_think_block_stripped():
    t = ("<think> okay, the user is asking if the sar image shows agricultural fields near the buildings. "
         "let me look through the references… there are mentions of agricultural fields near structures. </think> "
         "yes, the sar image shows patches of farmland or open fields with vegetation near the buildings.")
    out = clean_answer(t)
    assert out.startswith("yes, the sar image shows patches of farmland")
    assert "<think" not in out


def test_step_answer_extract():
    t = ("step 1: analyze the image for water bodies. step 2: confirm their absence in the image.  "
         "answer: no water bodies visible")
    assert clean_answer(t) == "no water bodies visible"


def test_final_answer_tail_priority():
    t = ("yes, there are agricultural fields or cultivated land visible near the buildings. "
         "**reasoning:** 1. **image observation:** the preliminary answer confirms… 3. **conclusion:** … "
         "**final answer:** yes, there are agricultural fields or cultivated land visible near the buildings.")
    assert clean_answer(t) == "yes, there are agricultural fields or cultivated land visible near the buildings."


def test_reasoning_tail_cut():
    t = ("this is a desert landscape. **reasoning:** the initial answer correctly identifies the terrain "
         "as a desert based on the visual evidence.")
    assert clean_answer(t) == "this is a desert landscape."


def test_answer_marker_within_head():
    t = ("based on the provided sar image and the retrieved context, here is the answer: "
         "**yes, there is visible vegetation near the parking area.** **reasoning:** * visual evidence: …")
    assert clean_answer(t) == "yes, there is visible vegetation near the parking area."


def test_react_echo_cut():
    t = ("the buildings in the campus-like area are clearly clustered together, forming a dense grid pattern "
         "typical of such institutional layouts. *thought:* the visual evidence shows… *action:* conclude… "
         "*feedback:* the visual analysis confirms… *rethinking:* no further refinement needed.")
    assert clean_answer(t) == ("the buildings in the campus-like area are clearly clustered together, "
                               "forming a dense grid pattern typical of such institutional layouts.")


def test_react_head_label_extracts_body():
    # 行首 ReAct 标签形态（qwen38_rscsv 实测残留行）：标签后到下一个 "*action:*" 之间即正文
    t = ("thought:** the sar image shows an irregular, organic mosaic of bright wavy channels interlaced "
         "with dark rough terrain, lacking any geometric field, road, or building patterns. "
         "**action:** cross-check with references on vegetation, topography, and land cover. "
         "**feedback:** the high-similarity slices confirm a predominantly natural scene.")
    assert clean_answer(t) == ("the sar image shows an irregular, organic mosaic of bright wavy channels "
                               "interlaced with dark rough terrain, lacking any geometric field, road, "
                               "or building patterns.")


def test_refusal_extracts_label_body():
    # 行首标签 + 拒答：取标签后的段（去掉 action/feedback 尾巴）——仍是拒答，但结构上更干净
    t = ("thinking: to identify distinct roof types or materials in a residential area using remote sensing, "
         "we would typically look for patterns… i cannot provide a definitive answer. "
         "action: i will need more specific data or tools. feedback: please provide more details.")
    assert clean_answer(t) == ("to identify distinct roof types or materials in a residential area using "
                               "remote sensing, we would typically look for patterns… i cannot provide a "
                               "definitive answer.")


def test_header_thinking_block_with_header_answer_extracted():
    # "### thinking … ### acting … ### feedback … ### answer <正文>"（InternVL3.5 ReAct 章节块）
    t = ("### thinking the user is asking about the appearance of a dirt road. ### acting "
         "to answer this question, i need to consider the properties of sar imagery. ### feedback "
         "dirt roads usually appear brighter in sar images. ### answer "
         "in sar images, dirt roads typically appear brighter than the surrounding fields due to "
         "their rougher surface and higher backscatter.")
    assert clean_answer(t) == ("in sar images, dirt roads typically appear brighter than the "
                               "surrounding fields due to their rougher surface and higher backscatter.")


def test_header_thinking_block_falls_back():
    # "### thinking the user is asking…"（标题式、整体是思考）→ 不提正文，回退原文
    t = ("### thinking the user is asking about the presence of vehicles in parking lots. "
         "the references provided do not directly address this question.")
    assert clean_answer(t) == t


def test_answer_tag_takes_priority():
    t = "<think>foo thinking</think> <answer>bar final</answer> trailing"
    assert clean_answer(t) == "bar final"


def test_think_only_falls_back():
    # 剥完只剩空 → 回退原文（不产出空答案）
    t = "<think>only thinking, no answer</think>"
    assert clean_answer(t) == t


def test_clean_answer_untouched():
    t = "yes, the dense vegetation on the right side of the image has been cleared."
    assert clean_answer(t) == t


def test_douche_style_untouched():
    # "文风类"（用户定案不纳入）：'to determine X, we analyze the image: …' 不剥
    t = ("to determine this, we analyze the image (a high-contrast, likely satellite view of a solar array): "
         "the distinct, linear arrangement of panels suggests ground-mounted photovoltaics.")
    assert clean_answer(t) == t


def test_switch_default_off():
    old = os.environ.pop("ANSWER_CLEAN", None)
    try:
        assert clean_enabled() is False
        os.environ["ANSWER_CLEAN"] = "1"
        assert clean_enabled() is True
    finally:
        os.environ.pop("ANSWER_CLEAN", None)
        if old is not None:
            os.environ["ANSWER_CLEAN"] = old


if __name__ == "__main__":
    import traceback
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  PASS {name}")
            except AssertionError:
                fails += 1
                print(f"  FAIL {name}")
                traceback.print_exc()
    print(f"\n{'ALL PASS' if not fails else f'{fails} FAILED'}")
    sys.exit(1 if fails else 0)

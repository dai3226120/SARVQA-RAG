# -*- coding: utf-8 -*-
"""答案净化层（2026-10-03 用户定案）。

原则：模型有思考模式（think/reason）一律保持**开启**；思考输出只是过程输出，
**不进 answer 列**——answer 只落"模型最终输出"。

只处理**结构化标记**（用户定案，"文风/拒答"类不纳入）：
  1. `<answer>…</answer>`         → 取其中内容
  2. `<think>…</think>`（成对）   → 剥掉；若剥完为空则回退原文（不能产出空答案）
  3. `final answer:`（最后一次）   → 取其后内容
  4. 过程段标记（steps / reasoning: / *thought:* / ### thinking / chain of thought 等）：
       - 标记前有正文 → 取标记前正文；其内若还有 `answer:` → 取最后一个 `answer:` 之后
       - 标记在开头（如纯 ReAct/拒答）→ 尝试取最后一个 `answer:` 之后；否则回退原文
默认**不生效**：只有 `ANSWER_CLEAN=1` 时才由调用方应用（项目复现铁律）。

设计要点：
  - 纯函数、零依赖（除 re/os），便于单测与 dry-run 抽样。
  - 抽取结果一律非空才采用；任何一步抽空都回退到上一层文本 → 最坏情况 = 原文。
  - 不做自由文本启发式剥离（"let me…" 之类不剥）。
"""
import os
import re

# 1) <answer>…</answer>
_ANSWER_TAG = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)
# 2) <think>…</think>（只剥成对；未闭合的残留标签在第二步单独清）
_THINK_TAG = re.compile(r"<think>.*?</think>", re.S | re.I)
_THINK_LEFTOVER = re.compile(r"</?think>", re.I)
# 3) final answer:（大小写不敏感，含 **final answer:** 装饰）
_FINAL = re.compile(r"final\s+answer\s*[:：]", re.I)
# 4) 过程段标记（顺序无关，取最早出现者）
# ⚠️ 预测表里的文本是**单行**的（写入前 "\n" 已被换成空格，见 predictor.clean_special_chars），
#    所以不依赖 \n 锚点；`### thinking` 这类标题式用"串首或空白之后"识别。
_PROC_MARKERS = re.compile(
    r"\breasoning\s*[:：]"
    r"|here'?s\s+(?:the\s+)?reasoning"
    r"|reasoning\s+process"
    r"|chain[ -]of[ -]thought"
    r"|step[- ]?by[- ]?step"
    r"|\bstep\s*\d"
    r"|\*{0,2}(?:thought|action|feedback|rethinking)\*{0,2}\s*[:：]"
    r"|(?:^|\s)#{1,6}\s*(?:thinking|reasoning|thought)\b"
    r"|\bthinking\s*[:：]",
    re.I)
# 答案标记（用于"过程段之前/之后取 answer:"）
_ANSWER_MARK = re.compile(r"\banswer\s*[:：]", re.I)
# 标题式答案标记（"### answer <正文>"，无冒号；InternVL3.5 的 ReAct 章节块会出现）
_HEAD_ANSWER = re.compile(r"#{1,6}\s*answer\b\s*[:：]?", re.I)


def _last_answer_end(t: str):
    """返回最后一个"答案标记"结束位置（冒号式 与 标题式 取最靠后者）；无则 None。"""
    ends = [m.end() for m in _ANSWER_MARK.finditer(t)] + [m.end() for m in _HEAD_ANSWER.finditer(t)]
    return max(ends) if ends else None
# 行首 ReAct 标签（如 "thought:** <正文> **action:** …"）——冒号后的段落通常就是正文
_REACT_HEAD = re.compile(r"^\s*\*{0,2}(?:thought|thinking|observation|analysis)\*{0,2}\s*[:：]\s*", re.I)


def clean_enabled() -> bool:
    """净化层总开关（默认关，跑批时显式开）。"""
    return os.environ.get("ANSWER_CLEAN", "0").strip() not in ("", "0", "false", "False")


def _strip_deco(t: str) -> str:
    """去首尾空白与装饰性 ** / * / # 。"""
    return t.strip().strip("*# \t\r\n").strip()


def _cut_process(t: str):
    """在文本中找过程段标记并按规则截取；返回 None 表示无法净化（应回退）。"""
    m = _PROC_MARKERS.search(t)
    if not m:
        return None
    head = _strip_deco(t[:m.start()])
    if head:
        # 标记前有正文：其内若含 answer 标记 → 取最后一个之后
        ae = _last_answer_end(head)
        if ae is not None:
            tail = _strip_deco(head[ae:])
            if tail:
                return tail
        return head
    # 标记在开头（纯过程/ReAct 回声/拒答）：尝试 answer 标记之后的尾巴
    ae = _last_answer_end(t)
    if ae is not None:
        tail = _strip_deco(t[ae:])
        if tail and not _PROC_MARKERS.search(tail):
            return tail
    # 行首 ReAct 标签（"thought:** <正文> **action:** …"）：取标签后到下一个过程标记之间的段
    mh = _REACT_HEAD.match(t)
    if mh:
        nxt = _PROC_MARKERS.search(t, mh.end())
        body = _strip_deco(t[mh.end(): nxt.start() if nxt else len(t)])
        if len(body) >= 15:
            return body
    return None


def clean_answer(text):
    """从模型原始输出抽取"最终输出"。任何一步抽空 → 回退上一层，最坏 = 原文原样。"""
    if text is None:
        return text
    raw = str(text)
    if not raw.strip():
        return raw  # 空输出交给上层既有逻辑处理，不在这里造空

    # 1) <answer>…</answer>
    m = _ANSWER_TAG.search(raw)
    if m and m.group(1).strip():
        return _strip_deco(m.group(1))

    t = raw
    # 2) 剥 <think>…</think>（成对）与残留标签
    t2 = _THINK_LEFTOVER.sub(" ", _THINK_TAG.sub(" ", t))
    if t2.strip() != t.strip():
        t = t2.strip()
        if not t:
            return raw  # 只剩思考 → 回退原文（不能产出空答案）

    # 3) final answer:（最后一次出现之后）
    if _FINAL.search(t):
        tail = _strip_deco(_FINAL.split(t)[-1])
        if tail:
            r = _cut_process(tail)
            return r if r else tail

    # 4) 过程段截断
    r = _cut_process(t)
    if r:
        return r

    # 5) 无结构化标记 → 回退：未剥过 think 时**逐字原文**（不去装饰，避免改写无可净化内容的行）；
    #    剥过 think 的行返回剥后文本。
    return raw if t is raw else _strip_deco(t)

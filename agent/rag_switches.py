# -*- coding: utf-8 -*-
"""legacy agent 家族的注入三开关（RAG_MASK_LOCATIONS / RAG_Q_ONLY / RAG_SKIP_SLICE）。

2026-10-12 从 mainagent.py 的内联实现抽为共享模块，按架构分两层使用：

- doubao 族（mainagent.py / mainagent_rscsv.py / mainagent_wok.py / mainagent_wof.py）：
  **单轮 ReAct** —— 答案模型（doubao-seed-2.0-mini）带图直接在循环里读工具原文，
  唯一有效过滤层是**工具返回时**（wrap_tools_with_switches）。
  实测（Where-100，2026-10-12）：装配层两臂 18%/22% ≈ 基线 19%（无效）；
  工具层 mask 19%→30%（p=0.027）、skip 19%→40%（p=0.0008）。

- internVL 族（mainagent_internVL*.py）：**两步式** —— q38 文本 agent 收集检索，
  InternVL3.5 只看到装配后的文本 → 与 mainagent_vlm._collect_rag 同层（装配层），
  直接调用下面的 mask_locations / strip_answers / limit_qa。

mainagent_vlm.py 保留自己的同款内联实现（本次未合并，避免动已验证代码；
两处 regex 与行为一致）。
"""
import os
import re

from langchain_core.tools import StructuredTool

# 与 mainagent_vlm._LOC_PATTERN 完全一致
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
_SLICE_QA_PATTERN = re.compile(r"^(Q:\s*.+?)\s+A:\s.*$")

_SWITCH_KEYS = ("RAG_SKIP_SLICE", "RAG_Q_ONLY", "RAG_MASK_LOCATIONS")


def qonly_enabled() -> bool:
    """2026-10-13 专项落地：Q_ONLY 对工具层**默认开启**（留逃生门：RAG_Q_ONLY=0 关闭）。
    依据：doubao Where 重灾区专项——切片去"可照抄的答案断言"（保留问题形态当示例），
    where100: 19→51（vs mask 口径 +21pp, p=0.0015）；smoke100 全型无损（总体 57→60=G0）。"""
    return os.environ.get("RAG_Q_ONLY", "1") != "0"


def switches_enabled() -> bool:
    return qonly_enabled() or os.environ.get("RAG_SKIP_SLICE") == "1" or os.environ.get("RAG_MASK_LOCATIONS") == "1"


def mask_locations(text: str) -> str:
    """把文本里的具体方位词替换成 `<location>`（逐行处理，保持换行结构）。"""
    return "\n".join(_LOC_PATTERN.sub("<location>", ln) for ln in str(text).split("\n"))


def strip_answers(text: str) -> str:
    """把 "Q: ... A: ..." 行截成只剩问题（去掉可照抄的答案断言）。"""
    return "\n".join(
        (_SLICE_QA_PATTERN.sub(r"\1", ln) if _SLICE_QA_PATTERN.match(ln) else ln)
        for ln in str(text).split("\n"))


def limit_qa(rag: str, max_pairs: int) -> str:
    """限制 QA 对数量（max_pairs=0 即丢弃全部 QA 对，保留非 QA 部分）。"""
    parts = re.split(r"(?=Q: )", rag)
    kept, seen = [], 0
    for part in parts:
        if part.startswith("Q: "):
            if seen >= max_pairs:
                continue
            seen += 1
        kept.append(part)
    return "".join(kept)


def wrap_tool_with_switches(t):
    """把三开关作用在**工具返回值**上（doubao 单轮 ReAct 的唯一有效层）。"""
    def _fn(**kwargs):
        out = t.invoke(kwargs)
        s = out if isinstance(out, str) else str(out)
        if os.environ.get("RAG_SKIP_SLICE") == "1":
            s = limit_qa(s, 0)
        if qonly_enabled():
            s = strip_answers(s)
        if os.environ.get("RAG_MASK_LOCATIONS") == "1":
            s = mask_locations(s)
        return s
    return StructuredTool(
        name=t.name,
        description=t.description,
        args_schema=getattr(t, "args_schema", None),
        func=_fn,
    )


def wrap_tools_with_switches(tools):
    """仅在任一开关开启时，把切片工具（名字以 rag_rscsv 开头）包一层；默认原样返回。

    知识库工具（rag_knowledge_context）不动 —— 与 2026-10-12 已验证的臂保持一致。
    """
    if not switches_enabled():
        return tools
    return [
        wrap_tool_with_switches(t) if getattr(t, "name", "").startswith("rag_rscsv") else t
        for t in tools
    ]

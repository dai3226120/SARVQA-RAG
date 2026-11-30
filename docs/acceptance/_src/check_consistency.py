# -*- coding: utf-8 -*-
"""跨文档一致性检查：编号、关键数字、模板要素、结论口径。"""
import json
import os
import sys

from docx import Document

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(BASE, "..", "..", ".."))
OUT = os.path.join(ROOT, "docs", "acceptance")

DOCS = {
    "doc00": "00_文档清单.docx",
    "doc01": "01_需求规格说明书.docx",
    "doc02": "02_概要设计说明书.docx",
    "doc03": "03_详细设计说明书.docx",
    "doc04": "04_数据库设计说明书.docx",
    "doc05": "05_接口设计说明书.docx",
    "doc06": "06_测试方案.docx",
    "doc07": "07_测试用例.docx",
    "doc08": "08_测试报告.docx",
}

FR = [f"FR-{i}" for i in range(1, 12)]
NFR = [f"NFR-{i}" for i in range(1, 8)]
TC = [f"TC-{i}" for i in range(1, 18)]
DS = [f"DS-{i:02d}" for i in range(1, 15)]
IFS = ([f"IF-EXT-{i:02d}" for i in range(1, 8)] +
       [f"IF-INT-{i:02d}" for i in range(1, 11)] +
       [f"IF-DATA-{i:02d}" for i in range(1, 6)])
MODS = [f"M{i}" for i in range(1, 9)]
NUMBERS = ["0.041", "88.8", "1.66", "31,100"]


def doc_text(path):
    d = Document(path)
    parts = [p.text for p in d.paragraphs]
    for t in d.tables:
        for row in t.rows:
            for cell in row.cells:
                parts.append(cell.text)
    return "\n".join(parts)


def main():
    texts = {}
    for key, fn in DOCS.items():
        p = os.path.join(OUT, fn)
        if not os.path.exists(p):
            print("MISSING", fn)
            return 1
        texts[key] = doc_text(p)

    errors = []
    warnings = []

    # 模板要素
    for key, fn in DOCS.items():
        t = texts[key]
        for token in ["面向意图识别的遥感问答语义补全原型系统", "V1.0", "2026-10-17", "修订记录"]:
            if token not in t:
                errors.append(f"{fn}: 缺少模板要素「{token}」")
        if "目" not in t:
            errors.append(f"{fn}: 缺少目录")

    # 编号覆盖
    for token in FR + NFR:
        if token not in texts["doc01"]:
            errors.append(f"doc01 缺少需求编号 {token}")
        if token not in texts["doc08"]:
            errors.append(f"doc08 缺少需求编号 {token}")
    for token in TC:
        if token not in texts["doc07"]:
            errors.append(f"doc07 缺少用例编号 {token}")
        if token not in texts["doc08"]:
            errors.append(f"doc08 缺少用例编号 {token}")
    for token in DS:
        if token not in texts["doc04"]:
            errors.append(f"doc04 缺少数据实体编号 {token}")
    for token in IFS:
        if token not in texts["doc05"]:
            errors.append(f"doc05 缺少接口编号 {token}")
    for token in MODS:
        if token not in texts["doc02"]:
            errors.append(f"doc02 缺少模块编号 {token}")

    # 关键数字
    for token in NUMBERS:
        for key in ["doc01", "doc08"]:
            if token not in texts[key]:
                errors.append(f"{DOCS[key]} 缺少关键数字 {token}")

    # 结论口径
    if not (("16 条通过" in texts["doc08"]) or ("通过 16 条" in texts["doc08"])) or "94.1" not in texts["doc08"]:
        errors.append("doc08 未写真实通过率口径（16 条通过 / 94.1%）")
    if "部分验证" not in texts["doc08"]:
        errors.append("doc08 未出现“部分验证”")
    if "17/17" in texts["doc08"]:
        for line in texts["doc08"].splitlines():
            if "17/17" in line and ("不采用" not in line and "不使用" not in line and "不得" not in line):
                warnings.append("doc08 出现 17/17，需确认上下文是否已说明不采用该口径")

    # 明文密钥检查（不应出现完整 key；只做关键词告警）
    for key, t in texts.items():
        for kw in ["Bearer sk-", "api_key: sk-", "AKID"]:
            if kw in t:
                errors.append(f"{DOCS[key]} 可能包含明文密钥片段")

    report = {"errors": errors, "warnings": warnings}
    json.dump(report, open(os.path.join(BASE, "build", "consistency_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())

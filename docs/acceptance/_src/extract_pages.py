# -*- coding: utf-8 -*-
"""把 pass1 docx 转成 PDF，提取每个标题的正文页码，写入 page_maps.json。"""
import json
import os
import re
import subprocess
import sys

import fitz

BASE = os.path.dirname(os.path.abspath(__file__))
PASS1 = os.path.join(BASE, "build", "pass1")
HEADINGS = os.path.join(BASE, "build", "headings.json")
OUT = os.path.join(BASE, "build", "page_maps.json")
SOFFICE = r"C:\Program Files\LibreOffice\program\soffice.exe"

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


def norm(s):
    return re.sub(r"\s+", "", s or "")


def convert(docx_path):
    subprocess.run(
        [SOFFICE, "--headless", "--convert-to", "pdf", "--outdir", PASS1, docx_path],
        check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return os.path.splitext(docx_path)[0] + ".pdf"


def body_start_page(doc):
    for i in range(doc.page_count):
        if "第1页" in norm(doc[i].get_text("text")):
            return i
    return None


def find_heading(doc, start_page, heading, last_page):
    hn = norm(heading)
    if not hn:
        return None
    for idx in range(start_page, doc.page_count):
        page_no = idx - start_page + 1
        if page_no < last_page:
            continue
        page = doc[idx]
        for block in page.get_text("blocks"):
            bt = norm(block[4])
            if not bt:
                continue
            if bt.startswith(hn):
                return page_no
            if len(bt) >= 5 and hn.startswith(bt[:min(len(bt), 16)]):
                return page_no
        if hn in norm(page.get_text("text")):
            return page_no
    return None


def main():
    headings = json.load(open(HEADINGS, encoding="utf-8"))
    page_maps = {}
    warnings = []
    for key, filename in DOCS.items():
        if key not in headings:
            continue
        docx_path = os.path.join(PASS1, filename)
        if not os.path.exists(docx_path):
            warnings.append(f"{key}: pass1 docx 不存在")
            continue
        pdf_path = convert(docx_path)
        doc = fitz.open(pdf_path)
        bs = body_start_page(doc)
        if bs is None:
            warnings.append(f"{key}: 未找到正文起始页")
            doc.close()
            continue
        mapping = {}
        last_page = 1
        for h in headings[key]:
            page = find_heading(doc, bs, h["text"], last_page)
            if page is None:
                warnings.append(f"{key}: 未定位标题「{h['text']}」")
                mapping[h["text"]] = "??"
            else:
                mapping[h["text"]] = page
                last_page = page
        page_maps[key] = mapping
        print(f"{key}: pages={doc.page_count} body_start={bs + 1} headings={len(mapping)}")
        doc.close()
    json.dump(page_maps, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("written", OUT)
    if warnings:
        print("WARNINGS:")
        for w in warnings:
            print(" -", w)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

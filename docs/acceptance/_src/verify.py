# -*- coding: utf-8 -*-
"""校验最终 docx：可打开、页数、目录页码、关键编号与数字一致性。"""
import json
import os
import re
import subprocess
import sys

import fitz
from docx import Document as DocxDocument

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(BASE, "..", "..", ".."))
OUT_DIR = os.path.join(ROOT, "docs", "acceptance")
PDF_DIR = os.path.join(BASE, "build", "final_pdf")
os.makedirs(PDF_DIR, exist_ok=True)
SOFFICE = r"C:\Program Files\LibreOffice\program\soffice.exe"
HEADINGS = os.path.join(BASE, "build", "headings.json")
PAGE_MAPS = os.path.join(BASE, "build", "page_maps.json")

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

KEY_TOKENS = [
    "FR-1", "FR-2", "FR-3", "FR-4", "FR-5", "FR-6", "FR-7", "FR-8", "FR-9", "FR-10", "FR-11",
    "NFR-1", "NFR-2", "NFR-3", "NFR-4", "NFR-5", "NFR-6", "NFR-7",
    "TC-1", "TC-2", "TC-3", "TC-4", "TC-5", "TC-6", "TC-7", "TC-8", "TC-9", "TC-10",
    "TC-11", "TC-12", "TC-13", "TC-14", "TC-15", "TC-16", "TC-17",
    "0.041", "88.8", "1.66", "31,100", "0.415", "0.663",
]


def norm(s):
    return re.sub(r"\s+", "", s or "")


def convert(docx_path):
    subprocess.run(
        [SOFFICE, "--headless", "--convert-to", "pdf", "--outdir", PDF_DIR, docx_path],
        check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return os.path.join(PDF_DIR, os.path.splitext(os.path.basename(docx_path))[0] + ".pdf")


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
    page_maps = json.load(open(PAGE_MAPS, encoding="utf-8"))
    report = {}
    mismatches = []
    missing_tokens = {}
    for key, filename in DOCS.items():
        docx_path = os.path.join(OUT_DIR, filename)
        if not os.path.exists(docx_path):
            report[key] = {"error": "docx 不存在"}
            continue
        # 1) docx 可打开
        try:
            d = DocxDocument(docx_path)
            n_paras = len(d.paragraphs)
            n_tables = len(d.tables)
        except Exception as e:
            report[key] = {"error": f"python-docx 打不开: {e}"}
            continue
        # 2) PDF 页数与标题页码
        pdf_path = convert(docx_path)
        doc = fitz.open(pdf_path)
        bs = body_start_page(doc)
        pages = doc.page_count
        actual = {}
        last = 1
        for h in headings[key]:
            page = find_heading(doc, bs, h["text"], last) if bs is not None else None
            actual[h["text"]] = page
            if page:
                last = page
        expected = page_maps.get(key, {})
        bad = [h["text"] for h in headings[key] if actual.get(h["text"]) != expected.get(h["text"])]
        if bad:
            mismatches.append({"doc": key, "headings": bad[:10], "count": len(bad)})
        # 3) 关键 token
        full = "\n".join(doc[i].get_text("text") for i in range(doc.page_count))
        missing = [t for t in KEY_TOKENS if t not in full]
        if missing:
            missing_tokens[key] = missing
        report[key] = {
            "bytes": os.path.getsize(docx_path),
            "paragraphs": n_paras,
            "tables": n_tables,
            "pdf_pages": pages,
            "body_start_pdf_page": (bs + 1) if bs is not None else None,
            "headings": len(headings[key]),
            "toc_page_mismatches": len(bad),
            "key_tokens_missing": missing,
        }
        doc.close()
    out = {
        "docs": report,
        "toc_mismatches": mismatches,
        "missing_tokens": missing_tokens,
        "total_pages": sum(v.get("pdf_pages", 0) for v in report.values()),
    }
    json.dump(out, open(os.path.join(BASE, "build", "verify_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if not mismatches else 1


if __name__ == "__main__":
    sys.exit(main())

import os
import re
import subprocess
import zipfile
import shutil
from lxml import etree

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE)

W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
NS = {'w': W}
TOTAL = 9072


def qn(tag):
    return '{%s}%s' % (W, tag)


def make_reference():
    default = '_ref_default.docx'
    with open(default, 'wb') as f:
        subprocess.run(['pandoc', '--print-default-data-file', 'reference.docx'],
                       stdout=f, check=True)

    with zipfile.ZipFile(default, 'r') as zin:
        items = [(i, zin.read(i.filename)) for i in zin.infolist()]
    data = {i.filename: d for i, d in items}

    styles = data['word/styles.xml'].decode('utf-8')
    new_defaults = '''<w:docDefaults>
    <w:rPrDefault>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="宋体" w:cs="Times New Roman" />
        <w:sz w:val="21" />
        <w:szCs w:val="21" />
        <w:lang w:val="en-US" w:eastAsia="zh-CN" w:bidi="ar-SA" />
      </w:rPr>
    </w:rPrDefault>
    <w:pPrDefault>
      <w:pPr>
        <w:spacing w:after="120" w:line="360" w:lineRule="auto" />
      </w:pPr>
    </w:pPrDefault>
  </w:docDefaults>'''
    styles = re.sub(r'<w:docDefaults>.*?</w:docDefaults>', new_defaults, styles, flags=re.S)

    def set_heading(style_id, size):
        nonlocal styles
        m = re.search(r'(<w:style [^>]*w:styleId="%s".*?)(<w:rPr>.*?</w:rPr>)' % style_id, styles, re.S)
        if not m:
            return
        rpr = ('<w:rPr>'
               '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="黑体" w:cs="Times New Roman" />'
               '<w:b /><w:bCs />'
               '<w:color w:val="000000" />'
               f'<w:sz w:val="{size}" /><w:szCs w:val="{size}" />'
               '</w:rPr>')
        styles = styles[:m.start()] + m.group(1) + rpr + styles[m.end():]

    for sid, size in [('Heading1', 32), ('Heading2', 28), ('Heading3', 24), ('Title', 36)]:
        set_heading(sid, size)

    m = re.search(r'(<w:style [^>]*w:styleId="Table".*?<w:tblPr>)(.*?)(</w:tblPr>)', styles, re.S)
    if m:
        borders = ('<w:tblBorders>'
                   '<w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
                   '<w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
                   '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
                   '<w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
                   '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
                   '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
                   '</w:tblBorders>')
        styles = styles[:m.start(2)] + borders + m.group(2) + styles[m.end(2):]

    new_source = '''<w:style w:type="paragraph" w:customStyle="1" w:styleId="SourceCode">
    <w:name w:val="Source Code" />
    <w:basedOn w:val="Normal" />
    <w:link w:val="VerbatimChar" />
    <w:pPr>
      <w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto" />
      <w:wordWrap w:val="on" />
    </w:pPr>
    <w:rPr>
      <w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:eastAsia="宋体" w:cs="Consolas" />
      <w:sz w:val="18" />
      <w:szCs w:val="18" />
    </w:rPr>
  </w:style>'''
    if 'w:styleId="SourceCode"' in styles:
        styles = re.sub(r'<w:style [^>]*w:styleId="SourceCode".*?</w:style>',
                        new_source, styles, flags=re.S)
    else:
        styles = styles.replace('</w:styles>', new_source + '\n</w:styles>')

    m = re.search(r'(<w:style [^>]*w:styleId="VerbatimChar".*?)(<w:rPr>.*?</w:rPr>)', styles, re.S)
    if m:
        rpr = ('<w:rPr>'
               '<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:eastAsia="宋体" w:cs="Consolas" />'
               '<w:sz w:val="18" /><w:szCs w:val="18" />'
               '</w:rPr>')
        styles = styles[:m.start()] + m.group(1) + rpr + styles[m.end():]

    data['word/styles.xml'] = styles.encode('utf-8')

    doc = data['word/document.xml'].decode('utf-8')
    sect = ('<w:sectPr>'
            '<w:pgSz w:w="11906" w:h="16838" />'
            '<w:pgMar w:top="1417" w:right="1417" w:bottom="1417" w:left="1417" '
            'w:header="851" w:footer="992" w:gutter="0" />'
            '</w:sectPr>')
    doc = re.sub(r'<w:sectPr\s*/>', sect, doc)
    data['word/document.xml'] = doc.encode('utf-8')

    with zipfile.ZipFile('_ref_cn.docx', 'w', zipfile.ZIP_DEFLATED) as zout:
        for info, _ in items:
            zout.writestr(info, data[info.filename])
    print('reference built')


def fix_tables(path):
    tmp = path + '.tmp'
    with zipfile.ZipFile(path, 'r') as zin:
        items = [(i, zin.read(i.filename)) for i in zin.infolist()]
    data = {i.filename: d for i, d in items}
    root = etree.fromstring(data['word/document.xml'])

    for tbl in root.findall('.//w:tbl', NS):
        prev = tbl.getprevious()
        if prev is not None and prev.tag == qn('p'):
            pPr = prev.find('w:pPr', NS)
            if pPr is None:
                pPr = etree.Element(qn('pPr'))
                prev.insert(0, pPr)
            if pPr.find('w:keepNext', NS) is None:
                pPr.insert(0, etree.Element(qn('keepNext')))

        rows = tbl.findall('w:tr', NS)
        if not rows:
            continue
        ncols = max(len(r.findall('w:tc', NS)) for r in rows)
        if ncols <= 0:
            continue
        colw = TOTAL // ncols

        tblPr = tbl.find('w:tblPr', NS)
        if tblPr is None:
            tblPr = etree.Element(qn('tblPr'))
            tbl.insert(0, tblPr)
        tblW = tblPr.find('w:tblW', NS)
        if tblW is None:
            tblW = etree.SubElement(tblPr, qn('tblW'))
        tblW.set(qn('type'), 'dxa')
        tblW.set(qn('w'), str(TOTAL))
        layout = tblPr.find('w:tblLayout', NS)
        if layout is None:
            layout = etree.SubElement(tblPr, qn('tblLayout'))
        layout.set(qn('type'), 'fixed')

        grid = tbl.find('w:tblGrid', NS)
        if grid is None:
            grid = etree.Element(qn('tblGrid'))
            tbl.insert(1, grid)
        for child in list(grid):
            grid.remove(child)
        for _ in range(ncols):
            gc = etree.SubElement(grid, qn('gridCol'))
            gc.set(qn('w'), str(colw))

        for ri, row in enumerate(rows):
            trPr = row.find('w:trPr', NS)
            if trPr is None:
                trPr = etree.Element(qn('trPr'))
                row.insert(0, trPr)
            if trPr.find('w:cantSplit', NS) is None:
                etree.SubElement(trPr, qn('cantSplit'))
            if ri == 0 and trPr.find('w:tblHeader', NS) is None:
                etree.SubElement(trPr, qn('tblHeader'))
            for tc in row.findall('w:tc', NS):
                tcPr = tc.find('w:tcPr', NS)
                if tcPr is None:
                    tcPr = etree.Element(qn('tcPr'))
                    tc.insert(0, tcPr)
                tcW = tcPr.find('w:tcW', NS)
                if tcW is None:
                    tcW = etree.Element(qn('tcW'))
                    tcPr.insert(0, tcW)
                tcW.set(qn('type'), 'dxa')
                tcW.set(qn('w'), str(colw))

    # keep each figure caption (paragraph before an image) with its image,
    # and center every image paragraph (formulas and figures)
    for p in root.findall('.//w:p', NS):
        if p.find('.//w:drawing', NS) is not None:
            prev = p.getprevious()
            if prev is not None and prev.tag == qn('p'):
                pPr = prev.find('w:pPr', NS)
                if pPr is None:
                    pPr = etree.Element(qn('pPr'))
                    prev.insert(0, pPr)
                if pPr.find('w:keepNext', NS) is None:
                    pPr.insert(0, etree.Element(qn('keepNext')))

            pPr = p.find('w:pPr', NS)
            if pPr is None:
                pPr = etree.Element(qn('pPr'))
                p.insert(0, pPr)
            jc = pPr.find('w:jc', NS)
            if jc is None:
                jc = etree.SubElement(pPr, qn('jc'))
            jc.set(qn('val'), 'center')

    data['word/document.xml'] = etree.tostring(root, xml_declaration=True,
                                               encoding='UTF-8', standalone=True)
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as zout:
        for info, _ in items:
            zout.writestr(info, data[info.filename])
    shutil.move(tmp, path)
    print(path, 'tables fixed')


def main():
    make_reference()
    files = [
        ('2026-10-23-技术交底书-专利③-遥感问答聚类切片知识库构建方法.md',
         '2026-10-23-技术交底书-专利③-遥感问答聚类切片知识库构建方法.docx'),
        ('2026-10-23-技术交底书-专利②-隶属度驱动的遥感问答意图识别与分阶段检索方法.md',
         '2026-10-23-技术交底书-专利②-隶属度驱动的遥感问答意图识别与分阶段检索方法.docx'),
    ]
    for md, docx in files:
        subprocess.run(['pandoc', md, '-f', 'markdown', '-t', 'docx',
                        '--reference-doc=_ref_cn.docx', '-o', docx], check=True)
        fix_tables(docx)
        print('built', docx)


if __name__ == '__main__':
    main()

const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType,
  Header, Footer, PageNumber, Table, TableRow, TableCell,
  WidthType, BorderStyle, ImageRun, PageBreak, VerticalAlign, ShadingType,
  SectionType,
} = require("docx");

const PAGE_W = 11906;
const MARGIN_LR = 1701;
const MARGIN_TB = 1440;
const CONTENT_W = PAGE_W - MARGIN_LR * 2; // 8504

const CN = { ascii: "Times New Roman", eastAsia: "宋体", hAnsi: "Times New Roman", cs: "Times New Roman" };
const CN_H = { ascii: "Times New Roman", eastAsia: "黑体", hAnsi: "Times New Roman", cs: "Times New Roman" };
const MONO = { ascii: "Consolas", eastAsia: "宋体", hAnsi: "Consolas", cs: "Consolas" };

const BLACK = "000000";
const GRAY = "595959";

function parseInline(text, opts = {}) {
  const parts = String(text).split("**");
  return parts.map((part, i) => new TextRun({
    text: part,
    font: opts.mono ? MONO : CN,
    size: opts.size || 24,
    bold: i % 2 === 1 || !!opts.bold,
    color: opts.color,
  })).filter((r) => r);
}

function p(text, opts = {}) {
  return new Paragraph({
    alignment: opts.align || AlignmentType.JUSTIFIED,
    spacing: { line: opts.line || 360, before: opts.before || 0, after: opts.after || 0 },
    indent: opts.indent === false ? undefined : { firstLine: opts.firstLine === undefined ? 480 : opts.firstLine },
    children: parseInline(text, { size: opts.size || 24, bold: opts.bold, color: opts.color }),
  });
}

function h1(text, first = false) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    pageBreakBefore: !first,
    spacing: { before: 240, after: 180 },
    children: [new TextRun({ text, font: CN_H, size: 32, bold: true })],
  });
}

function h2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    spacing: { before: 240, after: 120 },
    children: [new TextRun({ text, font: CN_H, size: 28, bold: true })],
  });
}

function h3(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_3,
    spacing: { before: 180, after: 100 },
    children: [new TextRun({ text, font: CN_H, size: 24, bold: true })],
  });
}

function bullet(text, level = 0) {
  return new Paragraph({
    bullet: { level },
    spacing: { line: 340, before: 0, after: 0 },
    indent: { left: 480 + level * 360, hanging: 240 },
    children: parseInline(text),
  });
}

function numbered(text, n) {
  return new Paragraph({
    spacing: { line: 340, before: 0, after: 0 },
    indent: { left: 480, hanging: 480 },
    children: parseInline(`（${n}）${text}`),
  });
}

function normalizeWidths(weights) {
  const sum = weights.reduce((a, b) => a + b, 0);
  return weights.map((w) => Math.floor((w / sum) * CONTENT_W));
}

function cellContent(value, opts = {}) {
  const values = Array.isArray(value) ? value : [value];
  return values.map((v) => new Paragraph({
    alignment: opts.align || AlignmentType.LEFT,
    spacing: { line: opts.line || 300, before: 20, after: 20 },
    children: parseInline(String(v), { size: opts.size || 21, bold: !!opts.bold }),
  }));
}

function table(spec) {
  const {
    headers, rows, weights, aligns = [], caption, fontSize = 21,
    headerFill = "E7E6E6", firstColBold = false, compact = false,
  } = spec;
  const widths = normalizeWidths(weights || headers.map(() => 1));
  const margins = compact ? { top: 20, bottom: 20, left: 50, right: 50 } : { top: 50, bottom: 50, left: 70, right: 70 };
  const line = compact ? 240 : 300;
  const headerRow = new TableRow({
    tableHeader: true,
    cantSplit: true,
    children: headers.map((t, i) => new TableCell({
      width: { size: widths[i], type: WidthType.DXA },
      verticalAlign: VerticalAlign.CENTER,
      shading: { type: ShadingType.CLEAR, fill: headerFill },
      margins,
      borders: {
        top: { style: BorderStyle.SINGLE, size: 12, color: BLACK },
        bottom: { style: BorderStyle.SINGLE, size: 8, color: BLACK },
        left: { style: BorderStyle.NONE }, right: { style: BorderStyle.NONE },
      },
      children: cellContent(t, { align: AlignmentType.CENTER, size: fontSize, bold: true, line }),
    })),
  });
  const bodyRows = rows.map((r, ri) => new TableRow({
    cantSplit: true,
    children: r.map((t, i) => new TableCell({
      width: { size: widths[i], type: WidthType.DXA },
      verticalAlign: VerticalAlign.CENTER,
      margins,
      borders: {
        bottom: ri === rows.length - 1
          ? { style: BorderStyle.SINGLE, size: 12, color: BLACK }
          : { style: BorderStyle.NONE },
        top: { style: BorderStyle.NONE },
        left: { style: BorderStyle.NONE },
        right: { style: BorderStyle.NONE },
      },
      children: cellContent(t, { align: aligns[i] || AlignmentType.LEFT, size: fontSize, bold: firstColBold && i === 0, line }),
    })),
  }));
  const elements = [];
  if (caption) {
    elements.push(new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 120, after: 60 },
      keepNext: true,
      children: [new TextRun({ text: caption, font: CN, size: 20 })],
    }));
  }
  elements.push(new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: widths,
    rows: [headerRow, ...bodyRows],
  }));
  elements.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
  return elements;
}

function pngSize(file) {
  const buf = fs.readFileSync(file);
  return { width: buf.readUInt32BE(16), height: buf.readUInt32BE(20) };
}

function image(spec) {
  const { file, caption, widthCm = 15.0 } = spec;
  const { width, height } = pngSize(file);
  let wCm = widthCm;
  let hCm = (widthCm * height) / width;
  if (hCm > 19.0) { hCm = 19.0; wCm = (hCm * width) / height; }
  const elements = [new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 120, after: 60 },
    keepNext: true,
    children: [new ImageRun({
      type: "png",
      data: fs.readFileSync(file),
      transformation: { width: Math.round(wCm * 37.795), height: Math.round(hCm * 37.795) },
    })],
  })];
  if (caption) {
    elements.push(new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 0, after: 180 },
      children: [new TextRun({ text: caption, font: CN, size: 20 })],
    }));
  }
  return elements;
}

function codeBlock(lines, caption) {
  const paras = lines.map((line) => new Paragraph({
    spacing: { line: 280, before: 0, after: 0 },
    children: [new TextRun({ text: line || " ", font: MONO, size: 19 })],
  }));
  const elements = [new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: [CONTENT_W],
    rows: [new TableRow({ children: [new TableCell({
      width: { size: CONTENT_W, type: WidthType.DXA },
      shading: { type: ShadingType.CLEAR, fill: "F7F7F7" },
      margins: { top: 100, bottom: 100, left: 120, right: 120 },
      borders: {
        top: { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" },
        bottom: { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" },
        left: { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" },
        right: { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" },
      },
      children: paras,
    })]})],
  })];
  if (caption) {
    elements.push(new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 80, after: 160 },
      children: [new TextRun({ text: caption, font: CN, size: 20 })],
    }));
  }
  return elements;
}

function note(text) {
  return new Paragraph({
    spacing: { line: 320, before: 80, after: 80 },
    indent: { left: 240, right: 240 },
    shading: { type: ShadingType.CLEAR, fill: "FFF8E1" },
    border: {
      left: { style: BorderStyle.SINGLE, size: 18, color: "BF9000" },
    },
    children: parseInline(`注：${text}`, { size: 21, color: "7F6000" }),
  });
}

function tocRow(text, page, level) {
  const left = level === 1 ? 0 : (level === 2 ? 420 : 840);
  return new TableRow({ children: [
    new TableCell({
      width: { size: CONTENT_W - 900, type: WidthType.DXA },
      borders: { top: { style: BorderStyle.NONE }, bottom: { style: BorderStyle.NONE }, left: { style: BorderStyle.NONE }, right: { style: BorderStyle.NONE } },
      margins: { top: 30, bottom: 30, left: 0, right: 0 },
      children: [new Paragraph({
        spacing: { line: 320 },
        indent: { left },
        children: [new TextRun({ text, font: CN, size: 23, bold: level === 1 })],
      })],
    }),
    new TableCell({
      width: { size: 900, type: WidthType.DXA },
      borders: { top: { style: BorderStyle.NONE }, bottom: { style: BorderStyle.NONE }, left: { style: BorderStyle.NONE }, right: { style: BorderStyle.NONE } },
      margins: { top: 30, bottom: 30, left: 0, right: 0 },
      children: [new Paragraph({
        alignment: AlignmentType.RIGHT,
        spacing: { line: 320 },
        children: [new TextRun({ text: String(page), font: CN, size: 23 })],
      })],
    }),
  ]});
}

function makeCover(meta) {
  const rows = [
    ["文档编号", meta.docNo],
    ["文档版本", meta.version],
    ["编制日期", meta.date],
    ["编制人", meta.author],
    ["学　　号", meta.studentId],
    ["学　　院", meta.school],
    ["专　　业", meta.major],
    ["指导教师", meta.advisor],
    ["单　　位", meta.organization],
  ];
  const infoRows = rows.map(([k, v]) => new TableRow({ children: [
    new TableCell({
      width: { size: 2200, type: WidthType.DXA },
      borders: { top: { style: BorderStyle.NONE }, bottom: { style: BorderStyle.NONE }, left: { style: BorderStyle.NONE }, right: { style: BorderStyle.NONE } },
      children: [new Paragraph({ alignment: AlignmentType.RIGHT, spacing: { line: 360 },
        children: [new TextRun({ text: k, font: CN, size: 24 })] })],
    }),
    new TableCell({
      width: { size: 4400, type: WidthType.DXA },
      borders: { top: { style: BorderStyle.NONE }, bottom: { style: BorderStyle.SINGLE, size: 4, color: "A6A6A6" }, left: { style: BorderStyle.NONE }, right: { style: BorderStyle.NONE } },
      children: [new Paragraph({ alignment: AlignmentType.LEFT, spacing: { line: 360 },
        children: [new TextRun({ text: v, font: CN, size: 24 })] })],
    }),
  ]}));
  return [
    new Paragraph({ spacing: { before: 1500, after: 240 }, alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: meta.projectName, font: CN_H, size: 40, bold: true })] }),
    new Paragraph({ spacing: { after: 200 }, alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "软件验收文档", font: CN_H, size: 30 })] }),
    new Paragraph({ spacing: { before: 500, after: 1000 }, alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: meta.title, font: CN_H, size: 44, bold: true })] }),
    new Table({ width: { size: 6600, type: WidthType.DXA }, columnWidths: [2200, 4400], rows: infoRows, alignment: AlignmentType.CENTER }),
    new Paragraph({ spacing: { before: 1000 }, alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: meta.date, font: CN, size: 24 })] }),
  ];
}

function makeRevision(meta) {
  return [
    new Paragraph({ spacing: { before: 240, after: 240 }, alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "修 订 记 录", font: CN_H, size: 30, bold: true })] }),
    ...table({
      headers: ["版本", "日期", "修订人", "修订说明"],
      rows: [["V1.0", meta.date, meta.author, "首次发布"]],
      weights: [2, 3, 2, 7],
      aligns: [AlignmentType.CENTER, AlignmentType.CENTER, AlignmentType.CENTER, AlignmentType.LEFT],
      caption: "表 0-1　文档修订记录",
    }),
    new Paragraph({ spacing: { before: 240 }, children: [new PageBreak()] }),
  ];
}

function makeToc(headings, pageMap) {
  const tocRows = headings.map((h) => tocRow(h.text, pageMap[h.text] || "00", h.level));
  return [
    new Paragraph({ spacing: { before: 240, after: 240 }, alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "目　　录", font: CN_H, size: 30, bold: true })] }),
    new Table({ width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: [CONTENT_W - 900, 900], rows: tocRows }),
  ];
}

function makeHeader(meta) {
  return new Header({ children: [new Paragraph({
    alignment: AlignmentType.CENTER,
    border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" } },
    spacing: { after: 40 },
    children: [new TextRun({ text: `${meta.projectName} · ${meta.title}`, font: CN, size: 18, color: GRAY })],
  })] });
}

function makeFooter() {
  return new Footer({ children: [new Paragraph({
    alignment: AlignmentType.CENTER,
    children: [
      new TextRun({ text: "第 ", font: CN, size: 18 }),
      new TextRun({ children: [PageNumber.CURRENT], font: CN, size: 18 }),
      new TextRun({ text: " 页", font: CN, size: 18 }),
    ],
  })] });
}

function collectHeadings(blocks) {
  return blocks
    .filter((b) => b.type === "h1" || b.type === "h2")
    .map((b) => ({ text: b.text, level: b.type === "h1" ? 1 : 2 }));
}

function blockToElements(block, state) {
  switch (block.type) {
    case "h1": {
      const first = !state.seenH1;
      state.seenH1 = true;
      return [h1(block.text, first)];
    }
    case "h2": return [h2(block.text)];
    case "h3": return [h3(block.text)];
    case "p": return [p(block.text, block.opts || {})];
    case "bullet": return [bullet(block.text, block.level || 0)];
    case "num": return [numbered(block.text, block.n)];
    case "table": return table(block);
    case "image": return image(block);
    case "code": return codeBlock(block.lines, block.caption);
    case "note": return [note(block.text)];
    case "pagebreak": return [new Paragraph({ children: [new PageBreak()] })];
    case "spacer": return [new Paragraph({ spacing: { before: block.size || 200 }, children: [] })];
    default: throw new Error(`unknown block type: ${block.type}`);
  }
}

async function buildDocument(meta, blocks, pageMap = {}) {
  const headings = collectHeadings(blocks);
  const state = { seenH1: false };
  const body = [];
  for (const block of blocks) {
    body.push(...blockToElements(block, state));
  }
  const doc = new Document({
    features: { updateFields: true },
    styles: {
      default: {
        document: { run: { font: CN, size: 24 }, paragraph: { spacing: { line: 360 } } },
        heading1: { run: { font: CN_H, size: 32, bold: true } },
        heading2: { run: { font: CN_H, size: 28, bold: true } },
        heading3: { run: { font: CN_H, size: 24, bold: true } },
      },
    },
    sections: [
      {
        properties: { page: { margin: { top: MARGIN_TB, bottom: MARGIN_TB, left: MARGIN_LR, right: MARGIN_LR } } },
        headers: { default: new Header({ children: [new Paragraph("")] }) },
        footers: { default: new Footer({ children: [new Paragraph("")] }) },
        children: [
          ...makeCover(meta),
          new Paragraph({ children: [new PageBreak()] }),
          ...makeRevision(meta),
          ...makeToc(headings, pageMap),
        ],
      },
      {
        properties: {
          type: SectionType.NEXT_PAGE,
          page: { pageNumbers: { start: 1 }, margin: { top: MARGIN_TB, bottom: MARGIN_TB, left: MARGIN_LR, right: MARGIN_LR } },
        },
        headers: { default: makeHeader(meta) },
        footers: { default: makeFooter() },
        children: body,
      },
    ],
  });
  return Packer.toBuffer(doc);
}

const B = {
  h1: (text) => ({ type: "h1", text }),
  h2: (text) => ({ type: "h2", text }),
  h3: (text) => ({ type: "h3", text }),
  p: (text, opts) => ({ type: "p", text, opts }),
  bullet: (text, level = 0) => ({ type: "bullet", text, level }),
  num: (text, n) => ({ type: "num", text, n }),
  table: (spec) => ({ type: "table", ...spec }),
  image: (spec) => ({ type: "image", ...spec }),
  code: (lines, caption) => ({ type: "code", lines, caption }),
  note: (text) => ({ type: "note", text }),
  pagebreak: () => ({ type: "pagebreak" }),
  spacer: (size) => ({ type: "spacer", size }),
};

module.exports = {
  CN, CN_H, MONO, CONTENT_W, AlignmentType, BorderStyle,
  p, h1, h2, h3, bullet, numbered, table, image, codeBlock, note,
  collectHeadings, buildDocument, B,
};

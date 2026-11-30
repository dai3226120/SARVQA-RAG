const fs = require("fs");
const path = require("path");
const { DOC_SPECS, PROJECT, AUTHOR, DATE, STUDENT_ID, ORG, SCHOOL, MAJOR, ADVISOR } = require("./common");
const { buildDocument, collectHeadings } = require("./lib");

const ROOT = path.join(__dirname, "..", "..", ".."); // repo root
const OUT_DIR = path.join(ROOT, "docs", "acceptance");
const BUILD_DIR = path.join(__dirname, "build");
const PASS1_DIR = path.join(BUILD_DIR, "pass1");

const passArg = process.argv.indexOf("--pass");
const PASS = passArg >= 0 ? process.argv[passArg + 1] : "2";
const onlyArg = process.argv.indexOf("--only");
const ONLY = onlyArg >= 0 ? process.argv[onlyArg + 1] : null;

function metaFor(spec) {
  return {
    projectName: PROJECT.name,
    title: spec.title,
    docNo: spec.docNo,
    version: "V1.0",
    date: DATE,
    author: AUTHOR,
    studentId: STUDENT_ID,
    organization: ORG,
    school: SCHOOL,
    major: MAJOR,
    advisor: ADVISOR,
  };
}

async function main() {
  const pageMapsPath = path.join(BUILD_DIR, "page_maps.json");
  const pageMaps = PASS === "2" && fs.existsSync(pageMapsPath)
    ? JSON.parse(fs.readFileSync(pageMapsPath, "utf8"))
    : {};
  if (PASS === "1") fs.mkdirSync(PASS1_DIR, { recursive: true });
  else fs.mkdirSync(OUT_DIR, { recursive: true });

  const headingsOut = {};
  for (const spec of DOC_SPECS) {
    if (ONLY && spec.key !== ONLY) continue;
    const modPath = path.join(__dirname, "content", `${spec.key}.js`);
    const build = require(modPath);
    const blocks = build();
    const headings = collectHeadings(blocks);
    headingsOut[spec.key] = headings;
    const pageMap = pageMaps[spec.key] || {};
    const buf = await buildDocument(metaFor(spec), blocks, pageMap);
    const target = PASS === "1"
      ? path.join(PASS1_DIR, spec.file)
      : path.join(OUT_DIR, spec.file);
    fs.writeFileSync(target, buf);
    console.log(`[pass ${PASS}] ${spec.file}  headings=${headings.length}  bytes=${buf.length}`);
  }
  if (PASS === "1") {
    fs.writeFileSync(path.join(BUILD_DIR, "headings.json"), JSON.stringify(headingsOut, null, 2), "utf8");
    console.log("headings.json written");
  }
}

main().catch((e) => { console.error(e); process.exit(1); });

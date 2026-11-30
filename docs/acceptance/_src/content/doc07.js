const { AlignmentType, B } = require("../lib");
const { FR, NFR, TC, tcStatusCount, PROJECT } = require("../common");

function tcDetail(t, idx) {
  return B.table({
    headers: ["项目", "内容"],
    rows: [
      ["用例编号", t.id],
      ["用例名称", t.name],
      ["覆盖需求", t.covers.join("、")],
      ["优先级", t.priority],
      ["前置条件", t.preconditions],
      ["测试步骤", t.steps.map((s, i) => `（${i + 1}）${s}`)],
      ["预期结果", t.expected],
      ["实际结果", t.actual],
      ["结论", t.status],
      ["证据", t.evidence.join("；")],
      ["备注", t.note || "—"],
    ],
    weights: [2.2, 7.8],
    aligns: [AlignmentType.CENTER, AlignmentType.LEFT],
    caption: `表 4-${idx}　${t.id} ${t.name}`,
    fontSize: 18,
    compact: true,
  });
}

module.exports = function build() {
  const c = tcStatusCount();
  return [
    B.h1("1 说明"),
    B.h2("1.1 编写目的"),
    B.p("本文件给出原型系统验收测试的 17 条详细用例，逐条列明覆盖需求、前置条件、测试步骤、预期结果、实际结果、结论与证据，作为测试执行与测试报告的依据。"),
    B.h2("1.2 编号规则"),
    B.p("用例编号为 TC-1~TC-17，与论文 §7.7、2.7/2.8 实测记录保持一致。TC-16、TC-17 为引用第六章实测的指标用例，不重复执行；其余 15 条为 2026-10-16 至 2026-10-17 真机执行。"),
    B.h2("1.3 执行状态定义"),
    B.table({
      headers: ["状态", "定义", "计入通过数"],
      rows: [
        ["通过", "实际结果与预期结果一致，证据完整", "是"],
        ["部分验证", "主路径通过，但某个分支/条件未能稳定构造或未覆盖", "否"],
        ["失败", "实际结果与预期结果不一致", "否"],
        ["未执行", "因环境或依赖缺失未执行", "否"],
        ["通过（引用第六章实测）", "指标来自第六章既有实测，未在本次浏览器验收中重跑", "是"],
      ],
      weights: [2.8, 7.0, 2.2],
      aligns: [AlignmentType.LEFT, AlignmentType.LEFT, AlignmentType.CENTER],
      caption: "表 1-1　执行状态定义",
      fontSize: 20,
    }),
    B.h2("1.4 参考资料"),
    B.bullet("《测试方案》（SARVQA-TPL-06）V1.0。"),
    B.bullet("《需求规格说明书》（SARVQA-SRS-01）V1.0。"),
    B.bullet("docs/reports/2026-10-16-答辩PPT修改-照做版.md 2.7/2.8 节。"),
    B.bullet("archive/tmp-scripts/ppt_acceptance/acceptance_result.json、app.log、16 张截图。"),

    B.h1("2 用例设计方法"),
    B.h2("2.1 等价类与边界"),
    B.p("对模型选择、阈值、slice_k、图片格式等输入划分等价类，并覆盖边界值（阈值 0.0/0.25/1.0、slice_k 1/10/200、7 种图片扩展名、空会话/有会话/换图）。"),
    B.h2("2.2 场景法"),
    B.p("按用户任务组织正常路径：切换模型→上传图片→提问→查看检索过程→追问→换图新建会话→查看统计。每条场景至少覆盖一个 FR。"),
    B.h2("2.3 异常注入"),
    B.p("通过损坏图片、不可达端点、低隶属度问题注入异常，验证 FR-11 的降级与恢复能力。异常注入不修改生产代码，仅通过输入或端点配置构造。"),
    B.h2("2.4 覆盖策略"),
    B.p("17 条用例覆盖 FR-1~FR-11 与 NFR-1~NFR-7。覆盖关系见 §5；每条高优先级 FR 至少有一条主用例，异常分支由 TC-2、TC-14、TC-15 覆盖。"),

    B.h1("3 用例清单"),
    B.p("17 条用例的清单如表 3-1 所示。结论列与《测试报告》§3 的统计一致。"),
    B.table({
      headers: ["编号", "用例名称", "覆盖需求", "优先级", "结论"],
      rows: TC.map((t) => [t.id, t.name, t.covers.join("、"), t.priority, t.status]),
      weights: [1.4, 5.2, 3.0, 1.4, 3.4],
      aligns: [AlignmentType.CENTER, AlignmentType.LEFT, AlignmentType.LEFT, AlignmentType.CENTER, AlignmentType.LEFT],
      caption: "表 3-1　测试用例清单",
      compact: true,
      fontSize: 19,
    }),

    B.h1("4 详细用例"),
    B.p("以下逐条给出用例详情。实际结果与结论均来自真机执行或第六章既有实测，未做改写。"),
    ...TC.flatMap((t, i) => [B.h3(`${t.id} ${t.name}`), tcDetail(t, i + 1)]),

    B.h1("5 需求覆盖矩阵"),
    B.p("需求覆盖矩阵如表 5-1 所示。FR-1~FR-11 与 NFR-1~NFR-7 均有至少一条用例覆盖；未覆盖项为零。"),
    B.table({
      headers: ["需求", "名称", "覆盖用例", "备注"],
      rows: [
        ...FR.map((f) => [f.id, f.name, f.tcs.join("、"), f.id === "FR-1" ? "TC-2 为部分验证" : ""]),
        ...NFR.map((n) => [n.id, n.name, n.tcs.join("、"), n.status === "部分验证" ? "部分验证" : (n.id === "NFR-6" ? "代理指标" : "")]),
      ],
      weights: [1.4, 3.6, 4.0, 3.0],
      aligns: [AlignmentType.CENTER, AlignmentType.LEFT, AlignmentType.LEFT, AlignmentType.LEFT],
      caption: "表 5-1　需求覆盖矩阵",
      compact: true,
      fontSize: 19,
    }),

    B.h1("6 执行记录汇总"),
    B.p(`本次共设计用例 ${c.total} 条：通过 ${c.pass} 条，部分验证 ${c.partial} 条，失败 ${c.fail} 条。严格通过率为 ${c.strictRate}%（部分验证不计入通过）。其中 TC-16、TC-17 为引用第六章实测，其余 15 条为真机执行。`),
    B.table({
      headers: ["统计项", "数量", "说明"],
      rows: [
        ["用例总数", String(c.total), "TC-1~TC-17"],
        ["通过", String(c.pass), "含 TC-16、TC-17 引用实测"],
        ["部分验证", String(c.partial), "TC-2：切换失败保持原模型分支未能稳定构造"],
        ["失败", String(c.fail), "无"],
        ["严格通过率", c.strictRate + "%", "通过数 / 总数"],
        ["真机执行", "15", "TC-1~TC-15"],
        ["引用实测", "2", "TC-16、TC-17"],
      ],
      weights: [3.0, 2.0, 7.0],
      aligns: [AlignmentType.LEFT, AlignmentType.CENTER, AlignmentType.LEFT],
      caption: "表 6-1　执行记录汇总",
      fontSize: 20,
    }),
    B.p("执行环境：Windows 11、Python 3.14.4、Streamlit 1.57.0、Chromium headless；真机执行日期 2026-10-16 至 2026-10-17；NFR-6 补测日期 2026-10-17。"),

    B.h1("7 证据索引"),
    B.p("用例证据的存放位置如表 7-1 所示。证据文件位于 archive/tmp-scripts/ppt_acceptance/ 与 docs/acceptance/_src/evidence/。"),
    B.table({
      headers: ["证据", "路径", "说明"],
      rows: [
        ["验收 JSON（ARK 轮）", "archive/tmp-scripts/ppt_acceptance/acceptance_result.json", "17 条脚本结果"],
        ["验收 JSON（生产轮）", "archive/tmp-scripts/ppt_acceptance/acceptance_result_prod.json", "生产链路结果"],
        ["运行日志", "archive/tmp-scripts/ppt_acceptance/app.log", "工具调用、检索耗时、异常栈"],
        ["初始界面截图", "shot_initial.png", "主界面"],
        ["文本模型降级", "shot_tc3_textmodel.png", "FR-2 / TC-3"],
        ["阈值调节", "shot_tc4_threshold.png", "FR-3 / TC-4"],
        ["命中路径", "shot_tc6_hit.png", "FR-4 / TC-6"],
        ["降级路径", "shot_tc7_fallback.png", "FR-4 / TC-7"],
        ["损坏图片", "shot_tc15_corrupt.png", "FR-11 / TC-14"],
        ["端点不可达", "shot_tc16_endpoint_down.png", "FR-11 / TC-15"],
        ["NFR-6 计时", "docs/acceptance/_src/evidence/nfr6_first_token.json", "10 次流式首 token"],
        ["指标来源", "docs/reports/2026-10-16-论文全面复查-照做版-第二轮.md", "0.041 秒/次、88.8%"],
        ["质量代价来源", "docs/reports/2026-09-30-论文修改-照做版.md", "1.66 个百分点"],
      ],
      weights: [3.2, 7.4, 5.0],
      aligns: [AlignmentType.LEFT, AlignmentType.LEFT, AlignmentType.LEFT],
      caption: "表 7-1　证据索引",
      fontSize: 18,
    }),
  ];
};

const { AlignmentType, B } = require("../lib");
const { IF_EXT, IF_INT, IF_DATA } = require("../common");

function extTable(x, idx) {
  return B.table({
    headers: ["项目", "内容"],
    rows: [
      ["接口编号", x.id],
      ["接口名称", x.name],
      ["提供方", x.provider],
      ["协议", x.protocol],
      ["端点", x.endpoint],
      ["模型", x.model],
      ["鉴权", x.auth],
      ["请求", x.request],
      ["响应", x.response],
      ["超时", x.timeout],
      ["重试", x.retry],
      ["关联需求", x.reqs.join("、")],
      ["备注", x.notes || "—"],
    ],
    weights: [2.2, 7.8],
    aligns: [AlignmentType.CENTER, AlignmentType.LEFT],
    caption: `表 3-${idx}　${x.id} ${x.name}接口说明`,
    fontSize: 19,
  });
}

function intTable(x, idx) {
  return B.table({
    headers: ["项目", "内容"],
    rows: [
      ["接口编号", x.id],
      ["接口名称", x.name],
      ["调用方", x.caller],
      ["提供方", x.provider],
      ["签名", x.signature],
      ["请求", x.request],
      ["响应", x.response],
      ["异常", x.errors],
      ["关联需求", x.reqs.join("、")],
    ],
    weights: [2.2, 7.8],
    aligns: [AlignmentType.CENTER, AlignmentType.LEFT],
    caption: `表 4-${idx}　${x.id} ${x.name}接口说明`,
    fontSize: 19,
  });
}

function dataTable(x, idx) {
  return B.table({
    headers: ["项目", "内容"],
    rows: [
      ["接口编号", x.id],
      ["接口名称", x.name],
      ["方向", x.direction],
      ["存储", x.store],
      ["键", x.key],
      ["字段", x.fields],
      ["约束", x.constraints],
      ["关联需求", x.reqs.join("、")],
    ],
    weights: [2.2, 7.8],
    aligns: [AlignmentType.CENTER, AlignmentType.LEFT],
    caption: `表 5-${idx}　${x.id} ${x.name}接口说明`,
    fontSize: 19,
  });
}

module.exports = function build() {
  return [
    B.h1("1 引言"),
    B.h2("1.1 编写目的"),
    B.p("本文件定义原型系统的外部接口、内部接口与数据接口，给出协议、端点、请求/响应、异常、超时与关联需求，作为开发联调、测试用例与验收证据的接口基线。"),
    B.h2("1.2 范围"),
    B.p("范围为 agent/mainapp.py 在线链路实际调用的接口，包括 7 个外部模型接口、10 个内部模块接口与 5 个数据接口。离线 benchmark 的判题接口、OSS 传输接口不在本文件范围内。"),
    B.h2("1.3 术语与缩略语"),
    B.p("SSE、OpenAI Chat Completions、DashScope、Bearer、超时、重试等术语见《需求规格说明书》§1.4。"),
    B.h2("1.4 参考资料"),
    B.bullet("《需求规格说明书》（SARVQA-SRS-01）V1.0 §5。"),
    B.bullet("《详细设计说明书》（SARVQA-LLD-03）V1.0 §2。"),
    B.bullet("config/model.yml、config/chroma.yml、model/factory.py、agent/agent_registry.py。"),

    B.h1("2 接口总览"),
    B.h2("2.1 接口分类"),
    B.p("接口按调用边界分为三类：IF-EXT 为系统与外部模型/嵌入服务之间的接口；IF-INT 为 UI、Agent、检索服务、模型工厂之间的进程内调用；IF-DATA 为系统对 Chroma、CSV、Session State 与配置的读写。"),
    B.h2("2.2 接口清单"),
    B.p("全部接口清单如表 2-1 所示。每个接口的详细说明见 §3~§5。"),
    B.table({
      headers: ["类别", "编号", "名称", "关联需求"],
      rows: [
        ...IF_EXT.map((x) => ["外部", x.id, x.name, x.reqs.join("、")]),
        ...IF_INT.map((x) => ["内部", x.id, x.name, x.reqs.join("、")]),
        ...IF_DATA.map((x) => ["数据", x.id, x.name, x.reqs.join("、")]),
      ],
      weights: [1.2, 2.2, 6.2, 5.0],
      aligns: [AlignmentType.CENTER, AlignmentType.CENTER, AlignmentType.LEFT, AlignmentType.LEFT],
      caption: "表 2-1　接口清单",
      compact: true,
      fontSize: 18,
    }),

    B.h1("3 外部接口"),
    B.p("外部接口共 7 个：6 个在线模型接口与 1 个本地嵌入模型接口。模型接口以 OpenAI Chat Completions 为主，Qwen3-Max 使用 DashScope 封装；本地嵌入模型为进程内调用，不经过 HTTP。"),
    ...IF_EXT.flatMap((x, i) => [B.h3(`${x.id} ${x.name}`), extTable(x, i + 1)]),

    B.h1("4 内部接口"),
    B.p("内部接口共 10 个，覆盖 UI 到 Agent、Agent 到检索工具、检索服务到知识库/索引、UI 到统计/参数等调用。内部接口均为 Python 进程内调用，参数与返回值以类型签名与数据结构约定为准。"),
    ...IF_INT.flatMap((x, i) => [B.h3(`${x.id} ${x.name}`), intTable(x, i + 1)]),

    B.h1("5 数据接口"),
    B.p("数据接口共 5 个，覆盖 Chroma、CSV、Session State、日志与配置。Chroma 与 CSV 为只读/读写文件接口，Session State 为进程内读写，配置为只读。"),
    ...IF_DATA.flatMap((x, i) => [B.h3(`${x.id} ${x.name}`), dataTable(x, i + 1)]),

    B.h1("6 接口安全与容错"),
    B.h2("6.1 鉴权"),
    B.bullet("云端模型使用 Bearer API Key；密钥应通过 .env 或环境变量注入，不得写入代码或文档。"),
    B.bullet("内网 vLLM 端点默认无鉴权，仅适用于受控网络；不得直接暴露到公网。"),
    B.bullet("本期无用户登录与角色权限；所有访问者共享同一进程与会话隔离边界。"),
    B.h2("6.2 超时与重试"),
    B.p("超时以模型工厂实际生效值为准：Doubao Seed 120 秒、step1_agent_model 180 秒、Qwen3.7-Plus 30 秒；InternVL/TinyGPT-V 未显式传 timeout。当前链路无显式重试；端点不可达时由 UI 捕获并提示（TC-15）。配置文件中部分超时项未生效（KI-02）。"),
    B.h2("6.3 错误码与提示"),
    B.table({
      headers: ["场景", "接口层表现", "UI 表现", "处理"],
      rows: [
        ["模型端点不可达", "连接异常/超时", "“视觉模型出错：Request timed out.”", "捕获、记录、清空暂存图、恢复参数"],
        ["模型返回 4xx", "HTTP 4xx / 上游错误文本", "主区显示错误", "捕获并提示，不崩溃"],
        ["检索异常", "Python 异常", "检索面板显示错误", "工具包装层捕获"],
        ["图片损坏", "渲染异常", "预览失败提示/纯文本降级", "捕获并继续问答"],
        ["配置缺失", "KeyError/初始化异常", "启动或调用失败", "修复配置后重试"],
      ],
      weights: [3.2, 3.6, 4.2, 4.0],
      aligns: [AlignmentType.LEFT, AlignmentType.LEFT, AlignmentType.LEFT, AlignmentType.LEFT],
      caption: "表 6-1　接口错误与提示",
      fontSize: 19,
    }),
    B.h2("6.4 幂等与并发"),
    B.p("模型接口为无状态调用，同一请求可重试；检索接口对同一 query/参数返回确定性结果（FAISS 精确检索）。Session State 与类级统计不是线程安全的 per-session 上下文，并发多会话存在串号风险（KI-04）。"),

    B.h1("7 接口清单汇总"),
    B.p("接口数量与覆盖需求汇总如表 7-1 所示。"),
    B.table({
      headers: ["类别", "数量", "编号范围", "覆盖需求"],
      rows: [
        ["外部接口", String(IF_EXT.length), "IF-EXT-01~07", "FR-1、FR-9、NFR-5、NFR-6"],
        ["内部接口", String(IF_INT.length), "IF-INT-01~10", "FR-1~FR-11、NFR-1~NFR-7"],
        ["数据接口", String(IF_DATA.length), "IF-DATA-01~05", "FR-3~FR-11、NFR-1、NFR-4"],
      ],
      weights: [2.2, 1.6, 3.2, 7.0],
      aligns: [AlignmentType.LEFT, AlignmentType.CENTER, AlignmentType.LEFT, AlignmentType.LEFT],
      caption: "表 7-1　接口数量与覆盖需求",
      fontSize: 20,
    }),
  ];
};

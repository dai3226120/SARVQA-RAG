const path = require("path");
const evidence = require(path.join(__dirname, "evidence", "evidence.json"));

const PROJECT = evidence.project;
const AUTHOR = PROJECT.author;
const DATE = PROJECT.date;
const STUDENT_ID = PROJECT.student_id;
const ORG = PROJECT.organization;
const SCHOOL = "软件学院";
const MAJOR = "软件工程";
const ADVISOR = "葛宁　教授";

const DOC_SPECS = [
  { key: "doc00", file: "00_文档清单.docx", docNo: "SARVQA-ACC-00", title: "软件验收文档清单", short: "文档清单" },
  { key: "doc01", file: "01_需求规格说明书.docx", docNo: "SARVQA-SRS-01", title: "需求规格说明书", short: "需求规格说明书" },
  { key: "doc02", file: "02_概要设计说明书.docx", docNo: "SARVQA-HLD-02", title: "概要设计说明书", short: "概要设计说明书" },
  { key: "doc03", file: "03_详细设计说明书.docx", docNo: "SARVQA-LLD-03", title: "详细设计说明书", short: "详细设计说明书" },
  { key: "doc04", file: "04_数据库设计说明书.docx", docNo: "SARVQA-DBD-04", title: "数据库设计说明书", short: "数据库设计说明书" },
  { key: "doc05", file: "05_接口设计说明书.docx", docNo: "SARVQA-ICD-05", title: "接口设计说明书", short: "接口设计说明书" },
  { key: "doc06", file: "06_测试方案.docx", docNo: "SARVQA-TPL-06", title: "测试方案", short: "测试方案" },
  { key: "doc07", file: "07_测试用例.docx", docNo: "SARVQA-TCS-07", title: "测试用例", short: "测试用例" },
  { key: "doc08", file: "08_测试报告.docx", docNo: "SARVQA-TR-08", title: "测试报告", short: "测试报告" },
];

const FR = [
  {
    id: "FR-1", name: "模型选择与切换", priority: "高",
    desc: "侧边栏按“分组: 名称”展示可选模型（多模态 4 个、文本 3 个）；用户选择后重建 agent 实例，切换成功才更新当前模型，失败时保留原模型并给出提示。",
    input: "模型 key（下拉框选项）",
    process: "调用 agent_registry.build_agent(key) 构建 agent；成功写入 agent_info；异常时捕获并保留原 agent_info。",
    output: "当前模型实例、界面提示、后续轮次的模型行为",
    acceptance: "下拉框包含 7 个模型；切换后新问题由新模型回答；切换失败不破坏当前会话。",
    code: "agent/mainapp.py:130-148；agent/agent_registry.py:17-59",
    design: "§4.2、§5.2", ifs: ["IF-INT-01", "IF-INT-02", "IF-INT-08"], tcs: ["TC-1", "TC-2"],
  },
  {
    id: "FR-2", name: "文本模型图像降级提示", priority: "中",
    desc: "当所选模型 supports_image=False 且当前会话或待发送区存在图片时，提示“当前模型不支持图像，将仅用文本回答”。",
    input: "当前模型能力标识、图片存在性",
    process: "读取 agent_info.agent.supports_image；检查 session.image 与 staged_image；条件成立时在侧边栏渲染警告。",
    output: "侧边栏警告提示；后续回答以文本方式进行",
    acceptance: "选择文本模型且存在图片时出现提示；选择多模态模型时不出现。",
    code: "agent/mainapp.py:150-153",
    design: "§4.2、§5.1", ifs: ["IF-INT-01"], tcs: ["TC-3"],
  },
  {
    id: "FR-3", name: "检索参数在线可调", priority: "高",
    desc: "侧边栏提供 fit_threshold 滑杆（0.0~1.0，步长 0.05，默认 0.25）与 slice_k 数值框（1~200，默认 10）；每轮提问时注入运行期参数，轮次结束自动恢复。",
    input: "fit_threshold、slice_k",
    process: "set_runtime_params(**params) 注入检索服务；检索服务读取运行期参数；finally 中 clear_runtime_params() 恢复默认。",
    output: "本轮检索使用新参数；下一轮恢复默认配置",
    acceptance: "调参后同一问题判定可翻转；新会话或下一轮恢复 0.25/10；参数不残留。",
    code: "agent/mainapp.py:155-164, 373-374, 437；membership_service.py:325-336, 424-425",
    design: "§4.5、§5.3", ifs: ["IF-INT-04", "IF-INT-10"], tcs: ["TC-4", "TC-5"],
  },
  {
    id: "FR-4", name: "检索过程可视化", priority: "高",
    desc: "侧边栏“本次检索过程”展示命中/降级判定、μ_max 与阈值对比、参数回显、阶段0/1/2 明细与总耗时；主区召回切片卡片显示得分与 slice_id。",
    input: "RetrievalTrace（阶段、判定、μ、切片、耗时）",
    process: "从当前会话最后一轮 turn['trace'] 读取；渲染阶段0 RAG 参考、阶段1 类别明细表、阶段2 切片列表；无 trace 时显示“本轮无检索调用”。",
    output: "可视化检索面板、召回切片卡片",
    acceptance: "命中/降级标记正确；阶段1 明细可展开；阶段2 在降级时展示保留切片；无新检索时不显示旧 trace。",
    code: "agent/mainapp.py:166-174, 202-252, 256-267",
    design: "§4.5、§5.4", ifs: ["IF-INT-04", "IF-INT-09"], tcs: ["TC-6", "TC-7", "TC-10"],
  },
  {
    id: "FR-5", name: "会话级统计", priority: "中",
    desc: "侧边栏“会话统计”显示隶属度命中率（命中数/总调用数）与平均检索耗时，统计范围随会话隔离。",
    input: "会话 id、检索调用记录",
    process: "MembershipHybridService.get_session_stats_static() + ToolLatencyTracker.get_session_stats()；mainapp 在切换会话时同步统计范围。",
    output: "命中率、平均检索耗时（ms）",
    acceptance: "命中率=命中数/总调用数；平均耗时为该会话均值；切换会话后统计随之变化。",
    code: "agent/mainapp.py:99-104, 176-186；membership_service.py:243-252, 359-396；middleware.py:16-100",
    design: "§4.5、§5.4", ifs: ["IF-INT-09"], tcs: ["TC-8"],
  },
  {
    id: "FR-6", name: "多会话管理", priority: "高",
    desc: "支持新建会话、会话列表（名称+轮数）、切换会话；上传新图或缺会话时自动新建；同图追问沿用当前会话。",
    input: "用户操作、图片字节、会话 id",
    process: "new_session() 创建会话；handle_prompt() 比较图片字节判定是否新建；侧边栏会话列表渲染与切换。",
    output: "会话列表、当前会话、轮数",
    acceptance: "新建会话回到空态；新图自动新建会话；同图追问轮数递增且不新建；会话切换正常。",
    code: "agent/mainapp.py:107-116, 188-199, 376-383",
    design: "§4.1、§5.5", ifs: ["IF-INT-01", "IF-INT-02"], tcs: ["TC-9"],
  },
  {
    id: "FR-7", name: "会话流渲染", priority: "高",
    desc: "最新一轮在上；每轮含用户消息（图+文）→召回切片卡片→AI 回答→行尾状态；切片卡片显示得分徽标与 slice_id，超 200 字折叠。",
    input: "sessions[turns]",
    process: "render_main() 倒序渲染轮次；render_turn() 渲染用户消息、切片区、回答与状态；render_slice_card() 渲染卡片与展开器。",
    output: "聊天流界面",
    acceptance: "轮次倒序；卡片含徽标与编号；超长内容可展开；行尾显示命中/降级与耗时。",
    code: "agent/mainapp.py:256-267, 270-301, 304-318",
    design: "§4.1、§5.5", ifs: ["IF-INT-09"], tcs: ["TC-10", "TC-12"],
  },
  {
    id: "FR-8", name: "图片上传与预览", priority: "高",
    desc: "底部固定栏支持 png/jpg/jpeg/bmp/gif/tif/tiff 单文件上传；暂存后显示缩略图与文件名；可清除待发送图片。",
    input: "图片文件（单文件）",
    process: "file_uploader 的 on_change 回调写入 staged_image；底部栏渲染缩略图与文件名；清除按钮清空 staged_image。",
    output: "缩略图、文件名、清除按钮",
    acceptance: "7 种扩展名可上传；预览出现；清除后待发送图片消失；损坏图片不崩溃。",
    code: "agent/mainapp.py:322-333, 336-367",
    design: "§4.1、§5.5", ifs: ["IF-INT-02", "IF-DATA-03"], tcs: ["TC-11", "TC-14"],
  },
  {
    id: "FR-9", name: "流式问答", priority: "高",
    desc: "回答经 execute_stream(prompt, image_file, history) 流式产出并逐块渲染；执行状态显示“思考中/完成/出错”。",
    input: "prompt、image_file、history",
    process: "st.status('思考中...') + placeholder.markdown 逐块渲染；finally 更新状态；异常时记录错误并显示出错。",
    output: "流式文本、状态提示",
    acceptance: "回答逐块出现；状态由思考中变为完成；异常时显示错误且不崩溃。",
    code: "agent/mainapp.py:404-430；mainagent.py:120-174；mainagent_internVL.py:135, 187-198",
    design: "§4.3、§4.4、§5.6", ifs: ["IF-INT-02", "IF-EXT-01", "IF-EXT-02", "IF-EXT-03"], tcs: ["TC-12", "TC-15"],
  },
  {
    id: "FR-10", name: "多轮上下文传递", priority: "高",
    desc: "会话内历史（user/assistant 交替）随每轮提问传入 agent；图片只在最新轮传入。",
    input: "sessions[turns]",
    process: "handle_prompt() 构造 history 列表；agent 将 history 转换为消息序列；最新轮附加图片。",
    output: "带多轮历史的 prompt/消息序列",
    acceptance: "第二轮回答可利用第一轮上下文；轮数递增；历史不跨会话混用。",
    code: "agent/mainapp.py:388-392；mainagent.py:70-95；mainagent_internVL.py:50-60",
    design: "§4.3、§4.4、§5.6", ifs: ["IF-INT-02"], tcs: ["TC-13"],
  },
  {
    id: "FR-11", name: "容错与降级", priority: "高",
    desc: "① 用户消息图片渲染失败→降级为纯文本且不阻断问答；② agent 执行异常→记录并提示错误，同时恢复运行期参数、清空暂存图；③ 图片预览失败→提示不崩溃；④ 本轮未触发新检索→不显示上一轮 trace。",
    input: "异常事件、图片字节、trace 变化",
    process: "render_turn 的 render_error 分支；try/except/finally；prev_trace 与当前 trace 比较；预览失败捕获异常。",
    output: "错误提示、降级渲染、恢复后的参数与图片状态",
    acceptance: "损坏图片可继续问答；端点不可达时显示错误且不崩溃；参数恢复；无新检索不显示旧 trace。",
    code: "agent/mainapp.py:274-277, 351-352, 410-413, 431-438, 445-446",
    design: "§4.1、§5.7", ifs: ["IF-INT-02", "IF-INT-09", "IF-DATA-03"], tcs: ["TC-14", "TC-15"],
  },
];

const NFR = evidence.nfr.map((n) => {
  const meta = {
    "NFR-1": { design: "§4.5、§5.3", ifs: ["IF-INT-04", "IF-INT-06"], tcs: ["TC-16"] },
    "NFR-2": { design: "§4.5、§5.3", ifs: ["IF-INT-04"], tcs: ["TC-16"] },
    "NFR-3": { design: "§4.5、§5.3", ifs: ["IF-INT-04", "IF-INT-07"], tcs: ["TC-17"] },
    "NFR-4": { design: "§4.6、§5.3", ifs: ["IF-DATA-01", "IF-INT-06"], tcs: ["TC-16"] },
    "NFR-5": { design: "§4.2、§5.2", ifs: ["IF-INT-01", "IF-INT-08"], tcs: ["TC-1"] },
    "NFR-6": { design: "§4.3、§4.4、§5.6", ifs: ["IF-INT-02", "IF-EXT-01"], tcs: ["TC-12"] },
    "NFR-7": { design: "§4.1、§5.7", ifs: ["IF-INT-02", "IF-INT-09"], tcs: ["TC-5", "TC-15"] },
  }[n.id];
  return { ...n, ...meta };
});

const TC = evidence.test_cases;
const KI = evidence.known_issues;

const MODULES = [
  {
    id: "M1", name: "用户交互模块", file: "agent/mainapp.py",
    resp: "侧边栏模型选择、检索参数、检索过程、会话统计、会话列表；主区会话流；底部图片上传与提问输入；Session State 与运行期参数管理。",
    inputs: "用户输入、图片文件、模型选择、参数调整",
    outputs: "界面渲染、agent 调用、会话/参数状态",
    deps: "M2、M5、M6、M7、M8",
    reqs: ["FR-1", "FR-2", "FR-3", "FR-4", "FR-5", "FR-6", "FR-7", "FR-8", "FR-9", "FR-10", "FR-11"],
  },
  {
    id: "M2", name: "智能体注册与调度", file: "agent/agent_registry.py",
    resp: "维护 7 个在线模型的注册表；按模型 key 构建对应 agent；统一模型名称、分组与能力标识。",
    inputs: "模型 key",
    outputs: "agent 实例（MainAgent 或 MainAgentInternVL）",
    deps: "M3、M4、M8",
    reqs: ["FR-1", "NFR-5"],
  },
  {
    id: "M3", name: "一步式 ReAct 智能体", file: "agent/mainagent.py",
    resp: "LangGraph ReAct 循环；调用检索工具；构造带工具结果的 Prompt；流式输出最终回答；支持带图与纯文本两种模式。",
    inputs: "prompt、image_file、history、工具集",
    outputs: "回答文本流、工具调用轨迹",
    deps: "M5、M6、M7、M8",
    reqs: ["FR-9", "FR-10", "NFR-6"],
  },
  {
    id: "M4", name: "两步式视觉智能体", file: "agent/mainagent_internVL.py",
    resp: "第一步由文本 agent 收集 RAG 结果；第二步由视觉模型基于检索上下文回答；最终视觉回答流式输出。",
    inputs: "prompt、image_file、history",
    outputs: "视觉回答文本流",
    deps: "M5、M6、M7、M8",
    reqs: ["FR-9", "FR-10", "NFR-6"],
  },
  {
    id: "M5", name: "隶属度混合检索服务", file: "agent/rag/services/membership_service.py",
    resp: "三阶段串行检索编排；类别中心余弦相似度与 Softmax 隶属度；阈值判定；命中路径类内 top-k；会话级统计与 trace。",
    inputs: "query、fit_threshold、slice_k、会话 id",
    outputs: "RetrievalResult、RetrievalTrace、会话统计",
    deps: "M6、M7、M8",
    reqs: ["FR-3", "FR-4", "FR-5", "NFR-1", "NFR-2", "NFR-3", "NFR-7"],
  },
  {
    id: "M6", name: "知识库检索服务", file: "agent/rag/services/knowledge_service.py",
    resp: "阶段0 知识库向量检索；候选扩召回、相关性阈值过滤、去重；返回检索上下文。",
    inputs: "query、k、threshold",
    outputs: "知识库上下文片段列表",
    deps: "M8、Chroma",
    reqs: ["FR-4"],
  },
  {
    id: "M7", name: "精确向量索引与切片服务", file: "agent/rag/core/exact_index.py、agent/rag/services/slice_service.py",
    resp: "从 Chroma 分页导出向量并构建 FAISS IndexFlatIP；全量精确 top-k 与限定簇检索；切片结果组装。",
    inputs: "query 向量、k、簇范围",
    outputs: "切片列表（slice_id、得分、内容）",
    deps: "M8、Chroma、FAISS",
    reqs: ["FR-4", "NFR-1", "NFR-3", "NFR-4"],
  },
  {
    id: "M8", name: "模型工厂与配置", file: "model/factory.py、config/*.yml",
    resp: "创建 ChatOpenAI/ChatTongyi 等模型实例；加载嵌入模型；读取端点、超时、温度、最大 token 等配置。",
    inputs: "配置键、环境变量",
    outputs: "模型实例、嵌入模型实例",
    deps: "外部模型服务、本地嵌入模型",
    reqs: ["FR-1", "FR-9", "NFR-5", "NFR-6"],
  },
];

const IF_EXT = [
  {
    id: "IF-EXT-01", name: "Doubao Seed 2.0 Mini", provider: "火山引擎 ARK",
    protocol: "HTTPS / OpenAI Chat Completions", endpoint: "https://ark.cn-beijing.volces.com/api/v3",
    model: "doubao-seed-2-0-mini-260428", auth: "Bearer API Key（环境变量 DOUBAO_SEED_API_KEY）",
    request: "messages、stream、max_tokens、temperature；图像以多模态消息传入",
    response: "SSE chunk（流式）或 JSON（非流式）", timeout: "120 s（工厂硬编码）", retry: "无显式重试",
    reqs: ["FR-1", "FR-9", "NFR-6"], notes: "默认模型；thinking 模式启用",
  },
  {
    id: "IF-EXT-02", name: "InternVL3.5-8B / InternVL2-8B", provider: "vLLM（192.168.0.253）",
    protocol: "HTTP / OpenAI Chat Completions", endpoint: "http://192.168.0.253:8923/v1",
    model: "internvl3_5-8b / OpenGVLab/InternVL2-8B", auth: "无（内网）",
    request: "messages、stream、temperature；图像以多模态消息传入",
    response: "SSE chunk 或 JSON", timeout: "未显式传 timeout（model.yml 的 internvl_timeout 未生效）", retry: "无显式重试",
    reqs: ["FR-1", "FR-9"], notes: "InternVL3.5 显式 max_tokens=1024；InternVL2-8B 未显式传 max_tokens",
  },
  {
    id: "IF-EXT-03", name: "TinyGPT-V", provider: "vLLM（192.168.0.253）",
    protocol: "HTTP / OpenAI Chat Completions", endpoint: "http://192.168.0.253:8934/v1",
    model: "tinygptv", auth: "无（内网）",
    request: "messages、stream、max_tokens、temperature、stop/top_p/repetition_penalty（可选）",
    response: "SSE chunk 或 JSON", timeout: "工厂未显式传 timeout", retry: "无显式重试",
    reqs: ["FR-1", "FR-9"], notes: "max_tokens=256；上下文预算按 3500 字符/5 对截断",
  },
  {
    id: "IF-EXT-04", name: "step1_agent_model / qwen3.8-27b", provider: "vLLM 多实例端点池",
    protocol: "HTTP / OpenAI Chat Completions",
    endpoint: "http://10.200.32.5:8890/8912/8913/v1；http://192.168.0.253:8931/8932/8938/v1",
    model: "qwen3.8-27b", auth: "无（内网）",
    request: "messages、stream、max_tokens、temperature；enable_thinking=false",
    response: "SSE chunk 或 JSON", timeout: "180 s（STEP1_AGENT_TIMEOUT 可覆盖）", retry: "无显式重试",
    reqs: ["FR-1", "FR-9"], notes: "“Doubao 1.5 Lite” UI 标签实际映射到该模型（KI-01）",
  },
  {
    id: "IF-EXT-05", name: "Qwen3-Max", provider: "阿里云 DashScope",
    protocol: "DashScope ChatTongyi（OpenAI 兼容封装）", endpoint: "DashScope 服务端点（由 ChatTongyi 管理）",
    model: "qwen3-max", auth: "DASHSCOPE_API_KEY",
    request: "messages、stream", response: "SSE chunk 或 JSON", timeout: "未显式配置", retry: "无显式重试",
    reqs: ["FR-1", "FR-9"], notes: "文本模型，不支持图像",
  },
  {
    id: "IF-EXT-06", name: "Qwen3.7-Plus", provider: "阿里云 MaaS",
    protocol: "HTTPS / OpenAI Chat Completions",
    endpoint: "https://llm-dap1vggtvuse02vt.cn-beijing.maas.aliyuncs.com/api/v1",
    model: "qwen3.7-plus", auth: "Bearer API Key",
    request: "messages、stream、temperature=0.7", response: "SSE chunk 或 JSON", timeout: "30 s（工厂硬编码）", retry: "无显式重试",
    reqs: ["FR-1", "FR-9"], notes: "文本模型，不支持图像",
  },
  {
    id: "IF-EXT-07", name: "本地嵌入模型 bge-small-en-v1.5", provider: "本地 HuggingFace",
    protocol: "进程内 Python 调用", endpoint: "不适用（本地模型）",
    model: "BAAI/bge-small-en-v1.5", auth: "不适用",
    request: "文本列表", response: "384 维归一化向量", timeout: "不适用", retry: "不适用",
    reqs: ["FR-3", "FR-4", "NFR-1", "NFR-4"], notes: "device=auto；RTX 4060 Laptop GPU",
  },
];

const IF_INT = [
  {
    id: "IF-INT-01", name: "UI → AgentRegistry.build_agent", caller: "mainapp.render_sidebar", provider: "agent_registry.build_agent",
    signature: "build_agent(model_key: str) -> Agent",
    request: "模型 key（7 个注册项之一）", response: "MainAgent 或 MainAgentInternVL 实例",
    errors: "未知 key 抛 KeyError；构建失败抛异常，UI 保留原模型", reqs: ["FR-1", "NFR-5"],
  },
  {
    id: "IF-INT-02", name: "UI → Agent.execute_stream", caller: "mainapp.handle_prompt", provider: "MainAgent.execute_stream / MainAgentInternVL.execute_stream",
    signature: "execute_stream(prompt, image_file=None, history=None) -> Iterator[str]",
    request: "prompt 文本、image_file（可选）、history（user/assistant 交替）",
    response: "回答文本片段迭代器；agent 内部维护工具调用与 trace", errors: "模型/网络异常向上抛出，由 UI 捕获", reqs: ["FR-9", "FR-10", "FR-11"],
  },
  {
    id: "IF-INT-03", name: "Agent → 检索工具", caller: "MainAgent/MainAgentInternVL", provider: "tools/agent_tools.py",
    signature: "rag_knowledge_context(query) / rag_rscsv(query) / rag_rscsv_rscsv(query)",
    request: "query 文本", response: "检索上下文文本（含切片内容）",
    errors: "检索异常由工具包装层捕获并返回错误文本", reqs: ["FR-4", "FR-9"],
  },
  {
    id: "IF-INT-04", name: "UI/工具 → MembershipHybridService", caller: "rag_rscsv 工具", provider: "MembershipHybridService.retrieve_membership_slices",
    signature: "retrieve_membership_slices(query, fit_threshold=None, slice_k=None) -> RetrievalResult",
    request: "query、fit_threshold、slice_k（运行期参数优先）", response: "RetrievalResult（切片、trace、判定、统计）",
    errors: "嵌入/检索异常向上抛出", reqs: ["FR-3", "FR-4", "NFR-1", "NFR-2", "NFR-3"],
  },
  {
    id: "IF-INT-05", name: "MembershipService → KnowledgeRagService", caller: "MembershipHybridService", provider: "KnowledgeRagService.retrieve_context",
    signature: "retrieve_context(query, k=5, threshold=0.20) -> list[ContextChunk]",
    request: "query、k、相关性阈值", response: "知识库上下文片段列表",
    errors: "Chroma/嵌入异常向上抛出", reqs: ["FR-4"],
  },
  {
    id: "IF-INT-06", name: "MembershipService → ExactVectorIndex", caller: "MembershipHybridService", provider: "ExactVectorIndex.search / search_in_clusters",
    signature: "search(q_vec, k) -> list[(slice_id, score)]；search_in_clusters(q_vec, cluster_ids, k)",
    request: "查询向量、k、簇范围", response: "切片 id 与余弦得分列表",
    errors: "索引未就绪时触发构建；FAISS 异常向上抛出", reqs: ["FR-4", "NFR-1", "NFR-3", "NFR-4"],
  },
  {
    id: "IF-INT-07", name: "MembershipService → SliceService", caller: "MembershipHybridService", provider: "slice_service.retrieve_basic_slices",
    signature: "retrieve_basic_slices(query, k) -> list[Slice]",
    request: "query、k", response: "全量切片检索结果",
    errors: "检索异常向上抛出", reqs: ["FR-4", "NFR-3"],
  },
  {
    id: "IF-INT-08", name: "Registry/服务 → ModelFactory", caller: "agent_registry / services", provider: "model/factory.py",
    signature: "create_model(key) / create_embedding()",
    request: "模型 key、配置", response: "LangChain ChatModel / Embeddings 实例",
    errors: "配置缺失或依赖冲突时抛异常", reqs: ["FR-1", "FR-9", "NFR-5"],
  },
  {
    id: "IF-INT-09", name: "UI → 统计与 Trace", caller: "mainapp.render_sidebar / render_trace", provider: "MembershipHybridService / ToolLatencyTracker",
    signature: "get_session_stats_static(session_id) / get_session_stats(session_id) / set_current_session(session_id)",
    request: "会话 id", response: "命中率、平均耗时、RetrievalTrace",
    errors: "无统计时返回零值", reqs: ["FR-4", "FR-5", "FR-7", "NFR-7"],
  },
  {
    id: "IF-INT-10", name: "UI → 运行期参数", caller: "mainapp.handle_prompt", provider: "rag_rscsv_service",
    signature: "set_runtime_params(**params) / clear_runtime_params()",
    request: "fit_threshold、slice_k", response: "无返回值；影响本轮检索",
    errors: "未知参数忽略或抛异常（以实现为准）", reqs: ["FR-3", "NFR-7"],
  },
];

const IF_DATA = [
  {
    id: "IF-DATA-01", name: "Chroma 向量库读取", direction: "读", store: "agent/chroma_db/chroma.sqlite3",
    key: "collection + 向量/元数据", fields: "slice_id、cluster_id、slice_content、embedding、collection metadata",
    constraints: "切片/类别中心/日志集合显式 cosine；知识库集合未显式设置 hnsw:space", reqs: ["FR-4", "NFR-4"],
  },
  {
    id: "IF-DATA-02", name: "CSV 数据读取", direction: "读", store: "agent/data/*.csv、dataset_split/*.csv",
    key: "id / slice_id / chunk_id", fields: "见数据库设计说明书数据字典",
    constraints: "UTF-8；CSV 为历史/离线导出，在线库规模以 Chroma 为准", reqs: ["FR-3", "NFR-4"],
  },
  {
    id: "IF-DATA-03", name: "Session State 读写", direction: "读写", store: "Streamlit 进程内存",
    key: "agent_info、sessions、active_session_id、staged_image、params",
    fields: "见数据库设计说明书 §5", constraints: "进程内、刷新/重启丢失；不跨用户共享", reqs: ["FR-5", "FR-6", "FR-8", "FR-10", "FR-11"],
  },
  {
    id: "IF-DATA-04", name: "日志与证据读取", direction: "读", store: "agent/data/rag_feedback_logs.csv、rag_error_logs.csv",
    key: "(id, question)", fields: "question、retrieved_slices、predicted_text、correct、timestamp",
    constraints: "离线/评测链路使用；mainapp 在线问答不写入", reqs: ["FR-4", "NFR-1"],
  },
  {
    id: "IF-DATA-05", name: "配置读取", direction: "读", store: "config/*.yml、.env",
    key: "YAML 键 / 环境变量", fields: "模型端点、模型名、超时、温度、检索阈值、集合名",
    constraints: "密钥应由环境变量注入；model.yml 存在明文密钥（KI-09）", reqs: ["FR-1", "FR-3", "NFR-5", "NFR-6"],
  },
];

const DATA_ENTITIES = [
  {
    id: "DS-01", name: "sar_slices_collection", type: "Chroma collection", path: "agent/chroma_db",
    fields: "slice_id、cluster_id、slice_content、embedding[384]",
    size: "50,160 条（SAR 簇 0-49：31,100；JL1 簇 50-99：19,060）",
    key: "slice_id", metric: "cosine", lifecycle: "在线检索库；由切片构建流程写入",
    notes: "NFR-4 口径取 SAR 31,100 条",
  },
  {
    id: "DS-02", name: "sar_cluster_centers", type: "Chroma collection", path: "agent/chroma_db",
    fields: "cluster_id、center_vector[384]、source_version、source_md5",
    size: "100 条", key: "cluster_id", metric: "cosine", lifecycle: "类别中心由切片向量按簇求平均后归一化生成",
    notes: "ID 为 str(cluster_id)",
  },
  {
    id: "DS-03", name: "agent（知识库）", type: "Chroma collection", path: "agent/chroma_db",
    fields: "chunk_id、content、meta_Knowledge_Base、meta_Main_Topic、meta_Sub_Section、meta_Sub_Sub_Section、meta_Detail_Section",
    size: "10,683 条", key: "chunk_id", metric: "未显式设置（Chroma 默认）", lifecycle: "SAR-TEXT 知识库",
    notes: "KI-03：未显式设置 hnsw:space",
  },
  {
    id: "DS-04", name: "agent_jl1（知识库）", type: "Chroma collection", path: "agent/chroma_db",
    fields: "同 DS-03", size: "8,248 条", key: "chunk_id", metric: "未显式设置（Chroma 默认）",
    lifecycle: "JL1 知识库；由 DATASET_TAG 选择", notes: "KI-03 同上",
  },
  {
    id: "DS-05", name: "rag_test_logs", type: "Chroma collection", path: "agent/chroma_db",
    fields: "question、retrieved_slices、predicted_text、correct、timestamp",
    size: "13,432 条", key: "日志 id", metric: "cosine", lifecycle: "历史问答日志库；在线主链路不写",
    notes: "离线/遗留链路使用",
  },
  {
    id: "DS-06", name: "sar_slices.csv", type: "CSV 文件", path: "agent/data/sar_slices.csv",
    fields: "slice_id、cluster_id、slice_content", size: "174,435 数据行",
    key: "slice_id", metric: "不适用", lifecycle: "历史/全量切片导出",
    notes: "与在线 Chroma 条数不一致（KI-07）",
  },
  {
    id: "DS-07", name: "SAR-VQA-180375.csv / SAR-VQA-1000.csv", type: "CSV 文件", path: "agent/data/",
    fields: "id、image、question、answer", size: "180,375 / 1,000 数据行",
    key: "id（允许重复）", metric: "不适用", lifecycle: "评测数据集",
    notes: "id 为图像 id；val 有 564 行重复 id",
  },
  {
    id: "DS-08", name: "val.csv / val500.csv", type: "CSV 文件", path: "dataset_split/",
    fields: "id、image、question、answer", size: "5,000 / 500 数据行",
    key: "id + question", metric: "不适用", lifecycle: "验证集；NFR-1/2 口径",
    notes: "val500 为固定 500 子集",
  },
  {
    id: "DS-09", name: "rag_feedback_logs.csv", type: "CSV 文件", path: "agent/data/rag_feedback_logs.csv",
    fields: "id、question、retrieved_slices、retrieved_slices_content、predicted_text、correct、correctness_score、timestamp",
    size: "671,060 数据行", key: "(id, question)", metric: "不适用", lifecycle: "离线反馈/评测日志",
    notes: "mainapp 在线问答不写入",
  },
  {
    id: "DS-10", name: "rag_error_logs.csv", type: "CSV 文件", path: "agent/data/rag_error_logs.csv",
    fields: "id、question、retrieved_slices、correctness_score、predicted_text、ground_truth、llm_judge、timestamp",
    size: "7,729 数据行", key: "id", metric: "不适用", lifecycle: "离线判题错误日志",
    notes: "",
  },
  {
    id: "DS-11", name: "knowledge_chunks.csv", type: "CSV 文件", path: "knowledge_chunks.csv、agent/knowledge_chunks.csv",
    fields: "chunk_id、content、meta_*", size: "13,271 / 3,024 数据行",
    key: "chunk_id", metric: "不适用", lifecycle: "知识库历史导出",
    notes: "与 Chroma agent 10,683 条不一致（KI-07）",
  },
  {
    id: "DS-12", name: "cluster_centers-180375.csv", type: "CSV 文件", path: "agent/data/cluster_centers-180375.csv",
    fields: "cluster_id、slice_count、source_version、source_md5、center_vector",
    size: "500 数据行", key: "cluster_id", metric: "不适用", lifecycle: "旧 500 类中心导出",
    notes: "当前在线为 100 类",
  },
  {
    id: "DS-13", name: "Session State", type: "进程内状态", path: "Streamlit 进程内存",
    fields: "agent_info、sessions、active_session_id、staged_image、params",
    size: "随会话数增长", key: "session id", metric: "不适用", lifecycle: "进程内、刷新/重启丢失",
    notes: "sessions = [{id, name, image, turns}]",
  },
  {
    id: "DS-14", name: "类级统计状态", type: "进程内状态", path: "MembershipHybridService / ToolLatencyTracker",
    fields: "_session_stats、_last_trace_by_session、_current_session_id",
    size: "随会话数增长", key: "session id", metric: "不适用", lifecycle: "进程内、重启丢失",
    notes: "KI-04：_current_session_id 为类级全局",
  },
];

function byId(arr, id) {
  return arr.find((x) => x.id === id);
}

function tcStatusCount() {
  const pass = TC.filter((t) => t.status === "通过" || t.status === "通过（引用第六章实测）").length;
  const partial = TC.filter((t) => t.status === "部分验证").length;
  const fail = TC.filter((t) => t.status === "失败").length;
  return { total: TC.length, pass, partial, fail, strictRate: ((pass / TC.length) * 100).toFixed(1) };
}

function traceRows() {
  return [...FR, ...NFR].map((r) => [
    r.id,
    r.name,
    r.design || "—",
    (r.ifs || []).join("、") || "—",
    (r.tcs || []).join("、") || "—",
    r.status || "已实现",
  ]);
}

module.exports = {
  evidence, PROJECT, AUTHOR, DATE, STUDENT_ID, ORG, SCHOOL, MAJOR, ADVISOR,
  DOC_SPECS, FR, NFR, TC, KI, MODULES, IF_EXT, IF_INT, IF_DATA, DATA_ENTITIES,
  byId, tcStatusCount, traceRows,
};

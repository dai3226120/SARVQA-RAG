# 软件验收文档集（V1.0）

面向意图识别的遥感问答语义补全原型系统 · 软件验收文档集
编制日期：2026-10-17　编制人：戴威（ZF2221119）　学院：软件学院　专业：软件工程　指导教师：葛宁 教授

## 1. 交付物

| 文件 | 内容 |
|---|---|
| `00_文档清单.docx` | 文档集索引、阅读顺序、编号规则、一致性约定 |
| `01_需求规格说明书.docx` | FR-1~FR-11、NFR-1~NFR-7、接口/数据需求、验收标准 |
| `02_概要设计说明书.docx` | 五层架构、M1~M8 模块、数据流、部署、容错 |
| `03_详细设计说明书.docx` | 模块级函数、关键算法、界面截图、异常与配置 |
| `04_数据库设计说明书.docx` | Chroma 集合、CSV 数据字典、Session State、一致性 |
| `05_接口设计说明书.docx` | IF-EXT-01~07、IF-INT-01~10、IF-DATA-01~05 |
| `06_测试方案.docx` | 测试目标/范围/策略/环境/准入准出/风险 |
| `07_测试用例.docx` | TC-1~TC-17 详细用例与执行记录 |
| `08_测试报告.docx` | 结果统计、指标验证、缺陷、结论、追溯矩阵 |

共 9 个 `.docx`，统一模板：封面、修订记录、静态目录（正文页码）、页眉页脚、三线表、图表题注。

## 2. 结论口径（重要）

- **用例统计**：17 条用例中，**16 条通过、1 条部分验证（TC-2）、0 条失败**；严格通过率 **94.1%**（部分验证不计入通过）。
- **引用实测**：TC-16、TC-17 引用第六章既有实测，未在本次浏览器验收中重跑。
- **非功能指标**：NFR-1~NFR-5 达标；NFR-6 模型端点首 token p50=0.415 s、p95=0.663 s（10 次），满足 ≤2 s，但整链首 token 未仪器化测量；NFR-7 部分验证（参数恢复与异常不中断通过，并发会话隔离未测）。
- **验收结论**：**通过验收（有条件）**。条件：① 交付前完成 KI-09 明文密钥轮换与迁移；② 下一版本补齐 NFR-6 整链测量与 NFR-7 并发隔离测试；③ 修复 KI-03、KI-04、KI-11 后复测相关用例。
- **不使用的表述**：“17/17 全部通过”“100% 通过”。

## 3. 如何重新生成

依赖：
- Node.js + `docx`（已在本机 `C:\Users\戴威\node_modules`）
- LibreOffice（`C:\Program Files\LibreOffice\program\soffice.exe`）
- Python 3 + `PyMuPDF`、`python-docx`

命令（在 `docs/acceptance/_src` 下）：

```bash
# 1) 生成占位目录的第一遍 docx
NODE_PATH="C:/Users/戴威/node_modules" node build.js --pass 1

# 2) 转 PDF 并提取每个标题的正文页码
C:/ProgramData/anaconda3/python.exe -X utf8 extract_pages.py

# 3) 用真实页码生成最终 docx
NODE_PATH="C:/Users/戴威/node_modules" node build.js --pass 2

# 4) 校验页数、目录页码、关键编号/数字
C:/ProgramData/anaconda3/python.exe -X utf8 verify.py

# 5) 跨文档一致性
C:/ProgramData/anaconda3/python.exe -X utf8 check_consistency.py
```

## 4. 源文件结构

```
docs/acceptance/
├─ 00_文档清单.docx ... 08_测试报告.docx      # 交付物
├─ README.md                                  # 本文件
└─ _src/
   ├─ build.js                                # 两遍构建入口
   ├─ lib.js                                  # 统一 docx 模板与块渲染
   ├─ common.js                               # 元数据、FR/NFR/TC/KI、模块/接口/数据实体
   ├─ content/doc00.js ... doc08.js            # 各文档内容模块
   ├─ evidence/evidence.json                   # 需求/用例/环境/已知问题（唯一事实源）
   ├─ evidence/nfr6_first_token.json           # NFR-6 原始计时
   ├─ diagrams/make_diagrams.py                # 6 张设计图
   ├─ assets/diagrams/*.png                    # 设计图
   ├─ assets/screenshots/*.png                 # 6 张真机截图
   ├─ extract_pages.py                         # 目录页码提取
   ├─ verify.py                                # docx/PDF 校验
   ├─ check_consistency.py                     # 跨文档一致性
   └─ build/                                   # 中间产物（pass1、PDF、校验报告）
```

## 5. 修改指引

- 改需求/用例/指标：优先改 `_src/evidence/evidence.json`，再改 `_src/common.js` 中的展示字段。
- 改章节文字/表格：改 `_src/content/doc0X.js`。
- 改模板（字体、页边距、表题位置、页眉页脚）：改 `_src/lib.js`。
- 任何改动后按 §3 重新跑完整流水线；`verify.py` 会检查目录页码是否与正文一致。
- 所有截图取自 2026-10-16 真机验收；NFR-6 计时取自 2026-10-17。不得用示意图替代真实截图。

## 6. 已知限制

文档如实记录实现，不美化已知问题。KI-01~KI-12 的完整清单见 `08_测试报告.docx` §6.2，重点包括：

- KI-09（高）：`config/model.yml` 存在明文 API Key 且被 git 跟踪，交付前必须轮换。
- KI-03（中）：知识库 collection 未显式设置 `hnsw:space`，距离度量待确认。
- KI-04（中）：`_current_session_id` 为类级全局，并发多会话可能串号。
- KI-10（中）：NFR-6 仅测模型端点，整链首 token 未仪器化。
- KI-11（中）：TC-2 的“切换失败保持原模型”分支未能稳定构造。

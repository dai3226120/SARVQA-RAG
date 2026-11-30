# -*- coding: utf-8 -*-
"""生成验收文档所需的 6 张设计图（统一风格，200 dpi PNG）。"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
from matplotlib.font_manager import FontProperties

FONT = r"C:\Windows\Fonts\simhei.ttf"
OUT = r"C:\vibe coding\SARVQA-RAG-trae\docs\acceptance\_src\assets\diagrams"
os.makedirs(OUT, exist_ok=True)

C = {
    "blue":   ("#EAF2FB", "#2F5597"),
    "green":  ("#E2F0D9", "#548235"),
    "orange": ("#FCE4D6", "#C55A11"),
    "yellow": ("#FFF2CC", "#BF9000"),
    "gray":   ("#EDEDED", "#595959"),
    "purple": ("#EDE7F6", "#5B3A8A"),
    "red":    ("#FBE5E5", "#C00000"),
}


def fp(size, bold=False):
    return FontProperties(fname=FONT, size=size, weight="bold" if bold else "normal")


def new_ax(w=12, h=7.2):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def box(ax, x, y, w, h, text, color="blue", fs=9, bold=False, rounded=True, lw=1.2):
    fc, ec = C[color]
    style = "round,pad=0.25,rounding_size=1.2" if rounded else "square,pad=0.25"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontproperties=fp(fs, bold), linespacing=1.35, zorder=3)


def arrow(ax, x1, y1, x2, y2, text="", color="#595959", lw=1.3, ls="-", fs=8, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                                 color=color, lw=lw, linestyle=ls, shrinkA=1, shrinkB=1,
                                 connectionstyle=f"arc3,rad={rad}", zorder=2))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.0, text, ha="center", va="bottom",
                fontproperties=fp(fs), color=color, zorder=3)


def diamond(ax, cx, cy, w, h, text, fs=8.5):
    fc, ec = C["yellow"]
    ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)],
                         closed=True, fc=fc, ec=ec, lw=1.3, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontproperties=fp(fs), linespacing=1.25, zorder=3)


# ---------------------------------------------------------------- 图 1 总体架构
def diagram_architecture():
    fig, ax = new_ax(12, 7.2)
    bands = [
        (80, 13, "应用层", "blue", [
            (4, "模型选择与切换"), (21, "检索参数调节"), (38, "多会话管理"),
            (55, "检索过程可视化"), (72, "流式问答与容错"),
        ]),
        (62, 13, "智能体层", "green", [
            (8, "Agent Registry\n注册与构建"), (34, "MainAgent\n一步式 ReAct"),
            (60, "MainAgentInternVL\n两步式视觉问答"),
        ]),
        (44, 13, "检索层", "orange", [
            (4, "KnowledgeRagService\n阶段0 知识库检索"), (30, "MembershipHybridService\n阶段1 隶属度判定"),
            (56, "ExactVectorIndex\n+ SliceService\n阶段2 全量切片检索"),
        ]),
        (26, 13, "数据层", "purple", [
            (4, "Chroma 向量库\n切片/类别中心/知识库"), (30, "CSV 与配置\n知识/评测/日志"),
            (56, "Session State\n会话与运行期参数"),
        ]),
        (8, 13, "基础支撑层", "gray", [
            (4, "bge-small-en-v1.5\n384 维嵌入"), (30, "FAISS IndexFlatIP\n全量精确检索"),
            (56, "vLLM / ARK / DashScope\n模型服务"),
        ]),
    ]
    for y, h, name, color, items in bands:
        fc, ec = C[color]
        ax.add_patch(FancyBboxPatch((2, y), 96, h, boxstyle="round,pad=0.3,rounding_size=1.0",
                                    fc=fc, ec=ec, lw=1.0, alpha=0.35, zorder=1))
        ax.text(3.2, y + h / 2, name, ha="center", va="center", rotation=90,
                fontproperties=fp(9, True), color=ec)
        for x, text in items:
            bw = 15 if len(items) == 5 else 21
            box(ax, x + 3, y + 1.2, bw, h - 2.4, text, color=color, fs=7.6)
    # 层间箭头
    for x in (17, 44, 71):
        arrow(ax, x, 80, x, 75.2)
        arrow(ax, x, 62, x, 57.2)
        arrow(ax, x, 44, x, 39.2)
        arrow(ax, x, 26, x, 21.2)
    ax.text(50, 97.5, "面向意图识别的遥感问答语义补全原型系统总体架构",
            ha="center", va="center", fontproperties=fp(12, True))
    fig.savefig(os.path.join(OUT, "01_architecture.png"), dpi=200, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 图 2 模块组成
def diagram_modules():
    fig, ax = new_ax(12, 7.2)
    box(ax, 33, 86, 34, 9, "M1 用户交互模块\nagent/mainapp.py", "blue", fs=8.5, bold=True)
    box(ax, 33, 71, 34, 9, "M2 智能体注册与调度\nagent/agent_registry.py", "blue", fs=8.5, bold=True)
    box(ax, 8, 53, 36, 11, "M3 一步式 ReAct 智能体\nagent/mainagent.py", "green", fs=8.5, bold=True)
    box(ax, 56, 53, 36, 11, "M4 两步式视觉智能体\nagent/mainagent_internVL.py", "green", fs=8.5, bold=True)
    box(ax, 4, 33, 27, 11, "M5 隶属度混合检索\nmembership_service.py", "orange", fs=8, bold=True)
    box(ax, 36, 33, 27, 11, "M6 知识库检索\nknowledge_service.py", "orange", fs=8, bold=True)
    box(ax, 68, 33, 28, 11, "M7 精确向量索引\n+ 切片服务", "orange", fs=8, bold=True)
    box(ax, 33, 15, 34, 10, "M8 模型工厂与配置\nmodel/factory.py + config/*.yml", "gray", fs=8.5, bold=True)
    box(ax, 4, 4, 27, 8, "Chroma 向量库", "purple", fs=8)
    box(ax, 36, 4, 27, 8, "CSV / 配置文件", "purple", fs=8)
    box(ax, 68, 4, 28, 8, "外部模型服务", "purple", fs=8)
    arrow(ax, 50, 86, 50, 80)
    arrow(ax, 43, 71, 26, 64)
    arrow(ax, 57, 71, 74, 64)
    for x in (17, 50, 82):
        arrow(ax, x, 53, x, 44)
    arrow(ax, 44, 15, 44, 12)
    arrow(ax, 56, 15, 82, 12)
    arrow(ax, 20, 33, 20, 27, "读写")
    arrow(ax, 77, 33, 77, 27, "调用")
    ax.text(50, 98, "模块组成与依赖关系", ha="center", va="center", fontproperties=fp(12, True))
    fig.savefig(os.path.join(OUT, "02_modules.png"), dpi=200, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 图 3 三阶段检索流程
def diagram_retrieval():
    fig, ax = new_ax(8.6, 9.2)
    box(ax, 30, 92, 40, 6, "用户问题 q（+ 影像 I）", "blue", fs=8.5, bold=True)
    box(ax, 30, 83, 40, 6, "语义编码：q → e(q) ∈ R^384", "blue", fs=8.5)
    box(ax, 18, 73, 64, 7, "阶段0　知识库检索（agent / agent_jl1）\ntop-k=5，相关性阈值 0.20", "green", fs=8)
    box(ax, 12, 61, 76, 9, "阶段1　类别中心相似度 + Softmax 隶属度\nμ_c = softmax(cos(e(q), h_c)/τ)，τ=0.02", "orange", fs=8.2)
    diamond(ax, 50, 49, 46, 10, "μ_max ≥ fit_threshold ?\n（默认 0.25）", fs=8)
    box(ax, 8, 30, 36, 11, "命中路径\n归属类别集合 {c | μ_c ≥ 阈值}\n类内 top slice_k（默认 10）", "green", fs=8)
    box(ax, 56, 30, 36, 11, "降级路径\n阶段2　全量切片 FAISS\nIndexFlatIP 精确 top-k", "orange", fs=8)
    box(ax, 30, 17, 40, 7, "召回切片集合 R\n（slice_id / 得分 / 内容）", "blue", fs=8.5)
    box(ax, 24, 6, 52, 7, "输出：检索上下文 → Prompt 构造", "gray", fs=8.5, bold=True)
    arrow(ax, 50, 92, 50, 89)
    arrow(ax, 50, 83, 50, 80)
    arrow(ax, 50, 73, 50, 70)
    arrow(ax, 50, 61, 50, 54)
    arrow(ax, 27, 49, 26, 41, "是")
    arrow(ax, 73, 49, 74, 41, "否")
    arrow(ax, 26, 30, 40, 24)
    arrow(ax, 74, 30, 60, 24)
    arrow(ax, 50, 17, 50, 13)
    ax.text(4, 49, "判定", ha="center", va="center", fontproperties=fp(8), color="#BF9000")
    fig.savefig(os.path.join(OUT, "03_retrieval_flow.png"), dpi=200, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 图 4 会话时序
def diagram_sequence():
    fig, ax = new_ax(12, 7.6)
    parts = ["用户", "Streamlit UI", "Agent", "Tools", "MembershipService", "Chroma/FAISS", "模型服务"]
    xs = [7, 21, 35, 49, 63, 78, 93]
    for x, name in zip(xs, parts):
        box(ax, x - 6.2, 91, 12.4, 6, name, "blue", fs=7.4, bold=True)
        ax.plot([x, x], [10, 91], color="#A6A6A6", lw=0.9, ls="--", zorder=1)
    msgs = [
        (0, 1, "输入问题 + 图片", 86),
        (1, 2, "execute_stream(prompt, image, history)", 80),
        (2, 3, "工具调用 rag_rscsv", 74),
        (3, 4, "retrieve_membership(query, params)", 68),
        (4, 5, "阶段0/1/2 向量检索", 62),
        (5, 4, "候选切片与得分", 56),
        (4, 3, "RetrievalTrace + 切片", 50),
        (3, 2, "检索上下文", 44),
        (2, 6, "构造 Prompt，流式请求", 38),
        (6, 2, "chunk, chunk, ...", 32),
        (2, 1, "yield 回答片段", 26),
        (1, 0, "渲染回答与检索过程", 20),
        (1, 1, "finally: 恢复运行期参数 / 清空暂存图", 14),
    ]
    for a, b, text, y in msgs:
        if a == b:
            ax.annotate("", xy=(xs[a] + 3, y), xytext=(xs[a], y),
                        arrowprops=dict(arrowstyle="-|>", color="#595959", lw=1.1))
            ax.text(xs[a] + 4, y + 0.8, text, ha="left", va="bottom", fontproperties=fp(7.2))
            continue
        arrow(ax, xs[a], y, xs[b], y, color="#595959", lw=1.0)
        mid = (xs[a] + xs[b]) / 2
        ax.text(mid, y + 0.8, text, ha="center", va="bottom", fontproperties=fp(6.9))
    fig.savefig(os.path.join(OUT, "04_sequence.png"), dpi=200, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 图 5 数据模型
def diagram_data_model():
    fig, ax = new_ax(12, 7.6)
    box(ax, 3, 70, 28, 17, "DS-01 sar_slices_collection\nslice_id / cluster_id / slice_content\nembedding[384] / cosine", "purple", fs=7.2, bold=True)
    box(ax, 36, 78, 27, 12, "DS-02 sar_cluster_centers\ncluster_id / center_vector[384]\nsource_version / source_md5", "purple", fs=7.2, bold=True)
    box(ax, 69, 70, 28, 17, "DS-03/04 知识库\nagent（10,683）\nagent_jl1（8,248）", "purple", fs=7.2, bold=True)
    box(ax, 3, 45, 28, 15, "DS-06/07/08 CSV\nsar_slices.csv / SAR-VQA-*.csv\nval.csv / val500.csv", "blue", fs=7.2, bold=True)
    box(ax, 36, 45, 27, 15, "DS-09/10 日志 CSV\nrag_feedback_logs.csv\nrag_error_logs.csv", "blue", fs=7.2, bold=True)
    box(ax, 69, 45, 28, 15, "DS-05 rag_test_logs\nquestion / retrieved_slices\npredicted_text / timestamp", "blue", fs=7.2, bold=True)
    box(ax, 3, 20, 28, 14, "DS-13 Session State\nagent_info / sessions\nactive_session_id / staged_image / params", "green", fs=7.2, bold=True)
    box(ax, 36, 20, 27, 14, "DS-14 类级统计\nMembershipHybridService\nToolLatencyTracker", "green", fs=7.2, bold=True)
    box(ax, 69, 20, 28, 14, "配置\nconfig/*.yml\n.env", "gray", fs=7.2, bold=True)
    # 逻辑关联
    ax.plot([31, 36], [78, 82], color="#7F7F7F", ls="--", lw=1.1)
    ax.text(33.5, 81, "cluster_id", ha="center", fontproperties=fp(7))
    ax.plot([31, 69], [76, 76], color="#7F7F7F", ls="--", lw=1.1)
    ax.plot([31, 69], [52, 52], color="#7F7F7F", ls="--", lw=1.1)
    ax.plot([17, 17], [45, 34], color="#7F7F7F", ls="--", lw=1.1)
    ax.plot([50, 50], [45, 34], color="#7F7F7F", ls="--", lw=1.1)
    ax.plot([83, 83], [45, 34], color="#7F7F7F", ls="--", lw=1.1)
    ax.text(50, 93, "数据实体与逻辑关联（非关系型存储）", ha="center", va="center", fontproperties=fp(12, True))
    ax.text(50, 8, "说明：实线框为实际存储；虚线表示业务键/字段的逻辑关联，非外键约束。",
            ha="center", va="center", fontproperties=fp(7.6))
    fig.savefig(os.path.join(OUT, "05_data_model.png"), dpi=200, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 图 6 部署
def diagram_deployment():
    fig, ax = new_ax(12, 7.6)
    box(ax, 3, 72, 26, 18, "用户浏览器\nChromium / Edge\nStreamlit 前端", "blue", fs=8, bold=True)
    box(ax, 37, 60, 30, 30, "Streamlit 应用进程\nmainapp.py :8501\nPython 3.14.4\nlangchaintext 环境", "green", fs=8.2, bold=True)
    box(ax, 3, 38, 26, 18, "本地存储\nagent/chroma_db\nchroma.sqlite3 ≈1.54 GB\nCSV / 配置文件", "purple", fs=7.6, bold=True)
    box(ax, 37, 30, 30, 18, "本地嵌入模型\nbge-small-en-v1.5\n384 维 / GPU 推理\nRTX 4060 Laptop", "orange", fs=7.8, bold=True)
    box(ax, 74, 72, 23, 18, "ARK 云服务\nDoubao Seed 2.0 Mini\nHTTPS / OpenAI 兼容", "gray", fs=7.6, bold=True)
    box(ax, 74, 48, 23, 18, "vLLM 模型服务\nInternVL3.5/2-8B :8923\nTinyGPT-V :8934", "gray", fs=7.6, bold=True)
    box(ax, 74, 24, 23, 18, "qwen38 端点池\n10.200.32.5:8890/8912/8913\n192.168.0.253:8931/8932/8938", "gray", fs=7.2, bold=True)
    box(ax, 37, 8, 30, 14, "DashScope / 阿里云 MaaS\nQwen3-Max / Qwen3.7-Plus", "gray", fs=7.6, bold=True)
    arrow(ax, 29, 81, 37, 81, "HTTPS\n:8501", fs=7)
    arrow(ax, 37, 70, 29, 52, "本地文件读写", fs=7)
    arrow(ax, 52, 60, 52, 48, "进程内调用", fs=7)
    arrow(ax, 67, 82, 74, 82, "HTTPS", fs=7)
    arrow(ax, 67, 72, 74, 58, "HTTP /v1", fs=7)
    arrow(ax, 67, 64, 74, 36, "HTTP /v1", fs=7)
    arrow(ax, 60, 30, 60, 22, "HTTP /v1", fs=7)
    ax.text(50, 97, "原型系统部署视图", ha="center", va="center", fontproperties=fp(12, True))
    fig.savefig(os.path.join(OUT, "06_deployment.png"), dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    diagram_architecture()
    diagram_modules()
    diagram_retrieval()
    diagram_sequence()
    diagram_data_model()
    diagram_deployment()
    print("done")

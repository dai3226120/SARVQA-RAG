import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

# 添加项目根目录到Python路径（根据实际项目结构调整）
sys.path.append(os.path.abspath("."))
from utils.path_tool import get_abs_path

# 导入语义缓存系统中的核心类
from rag.membership.cache_system import SemanticCacheSystem, Config
from rag.core.config import rag_config

# ==============================================
# 1. 配置参数与初始化系统
# ==============================================
# 目标查询问题
TARGET_QUESTION = "Are there any agricultural fields or cultivated land visible near the buildings?"

# 日志文件路径（替换为实际路径）
LOG_FILE_PATH = get_abs_path("agent/data/rag_feedback_logs.csv")

# ⚠️ 不能靠 `system.log_path = ...` 来"强制指定日志路径"。
#    SemanticCacheSystem / LogManager 内部读的是 rag_config.log_path
#    （= get_abs_path(f"{rag_config.data_path}/{rag_config.log_name}")，只读 property），
#    给它赋值只会在该实例上挂一个**游离属性**，实际加载的仍是 rag_config 那份数据 ——
#    结果就是这个脚本"以为在画 A，实际画的是 B"，静默产出错误的图。
#    要换数据源必须改 rag_config 自身，且必须在构造 SemanticCacheSystem **之前**。
_actual_log_path = rag_config.log_path
if os.path.abspath(_actual_log_path) != os.path.abspath(LOG_FILE_PATH):
    raise RuntimeError(
        f"实际日志路径与脚本预期不一致：脚本预期 {LOG_FILE_PATH}，"
        f"但 rag_config.log_path = {_actual_log_path}。\n"
        f"请改 rag_config.data_path / rag_config.log_name"
        f"（不要给 system.log_path 赋值，那是无效的）。"
    )
if not os.path.exists(_actual_log_path):
    raise FileNotFoundError(f"日志文件不存在：{_actual_log_path}")

# 构造即完成 加载日志 + 去重 + 向量库同步（见 LogManager.__init__）。
# 原代码在此另外调用了 system._deduplicate_log_df() / _check_and_reload_vector_db()，
# 但这两个方法在 SemanticCacheSystem 上**并不存在**（是 LogManager 的私有方法，
# 且该协调器没有 __getattr__ 转发）→ 必然 AttributeError，绘图根本走不到。
# 而且这两个方法有副作用（重写 CSV / 可能插入向量库），只读的可视化脚本不该触发它们。
system = SemanticCacheSystem()

# ==============================================
# 2. 调用隶属度计算方法
# ==============================================
# membership_k 已弃用：calculate 固定取全量库 top-1，不再传 k
membership_result = system.calculate_membership_degree(
    query=TARGET_QUESTION,
    w1=Config.membership_w1,
    w2=Config.membership_w2
)

# 提取top_logs数据用于绘图
top_logs = membership_result["top_logs"]
if not top_logs:
    raise ValueError("未检索到相关日志条目，无法生成散点图")

# 转换为DataFrame方便处理
logs_df = pd.DataFrame(top_logs)
logs_df["id"] = logs_df["id"].astype(str)
logs_df["similarity"] = logs_df["similarity"].astype(float)
logs_df["correctness_score"] = logs_df["correctness_score"].astype(float)
logs_df["membership_degree"] = logs_df["membership_degree"].astype(float)

# 找出隶属度最大值、最小值行索引
max_mu_idx = logs_df["membership_degree"].idxmax()
min_mu_idx = logs_df["membership_degree"].idxmin()

# ==============================================
# 3. 绘制四象限散点图
# ==============================================
# 设置中文字体（可选，根据需要调整）
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 创建画布
fig, ax = plt.subplots(figsize=(12, 8))

# 计算象限分割线（以均值为界）
x_mean = logs_df["similarity"].mean()
y_mean = logs_df["correctness_score"].mean()

# 绘制象限分割线
ax.axvline(x=x_mean, color="gray", linestyle="--", alpha=0.7, label=f"相似度均值: {x_mean:.4f}")
ax.axhline(y=y_mean, color="gray", linestyle="--", alpha=0.7, label=f"正确性均值: {y_mean:.4f}")

# 定义象限颜色和标签
quadrant_colors = {
    "高相似-高正确": "#2E8B57",  # 深绿
    "高相似-低正确": "#FF6347",  # 番茄红
    "低相似-高正确": "#4682B4",  # 钢蓝
    "低相似-低正确": "#DAA520"   # 金铜色
}

# 分类每个点到对应象限
def get_quadrant(x, y):
    if x >= x_mean and y >= y_mean:
        return "高相似-高正确"
    elif x >= x_mean and y < y_mean:
        return "高相似-低正确"
    elif x < x_mean and y >= y_mean:
        return "低相似-高正确"
    else:
        return "低相似-低正确"

logs_df["quadrant"] = logs_df.apply(lambda row: get_quadrant(row["similarity"], row["correctness_score"]), axis=1)

# 绘制每个象限的散点：原s=100 → 缩小至1/3 ≈ 33
for quadrant, color in quadrant_colors.items():
    quad_data = logs_df[logs_df["quadrant"] == quadrant]
    ax.scatter(
        quad_data["similarity"],
        quad_data["correctness_score"],
        c=color,
        label=quadrant,
        s=33,  # 尺寸改为原来1/3（原100 → 33）
        alpha=0.8,
        edgecolors="black",
        linewidth=0.5
    )

# ========== 仅标注隶属度最大、最小两个点，其余点不打标签 ==========
# 最大值标注
max_row = logs_df.loc[max_mu_idx]
ax.annotate(
    f"MAX\n{max_row['id']}\nμ:{max_row['membership_degree']:.4f}",
    xy=(max_row["similarity"], max_row["correctness_score"]),
    xytext=(8, 8),
    textcoords="offset points",
    fontsize=7,
    bbox=dict(boxstyle="round,pad=0.3", fc="#90EE90", ec="darkgreen", alpha=0.8)
)

# 最小值标注
min_row = logs_df.loc[min_mu_idx]
ax.annotate(
    f"MIN\n{min_row['id']}\nμ:{min_row['membership_degree']:.4f}",
    xy=(min_row["similarity"], min_row["correctness_score"]),
    xytext=(8, 8),
    textcoords="offset points",
    fontsize=7,
    bbox=dict(boxstyle="round,pad=0.3", fc="#FFC0CB", ec="darkred", alpha=0.8)
)

# 设置图表属性
ax.set_title(f"问题隶属度四象限分析\n目标问题: {TARGET_QUESTION}", fontsize=14, pad=20)
ax.set_xlabel("相似度 (Similarity)", fontsize=12)
ax.set_ylabel("正确性分数 (Correctness Score)", fontsize=12)
ax.legend(loc="upper right", fontsize=10)
ax.grid(True, alpha=0.3)

# 象限背景浅色
ax.add_patch(Rectangle((x_mean, y_mean), 1-x_mean, 1-y_mean, color=quadrant_colors["高相似-高正确"], alpha=0.1))
ax.add_patch(Rectangle((x_mean, 0), 1-x_mean, y_mean, color=quadrant_colors["高相似-低正确"], alpha=0.1))
ax.add_patch(Rectangle((0, y_mean), x_mean, 1-y_mean, color=quadrant_colors["低相似-高正确"], alpha=0.1))
ax.add_patch(Rectangle((0, 0), x_mean, y_mean, color=quadrant_colors["低相似-低正确"], alpha=0.1))

# 调整布局并保存
plt.tight_layout()
plt.savefig(get_abs_path("membership_quadrant_scatter.png"), dpi=300, bbox_inches="tight")
plt.show()

# ==============================================
# 4. 输出统计信息
# ==============================================
print("="*80)
print("隶属度计算结果统计:")
print(f"目标问题: {TARGET_QUESTION}")
print(f"综合隶属度得分: {membership_result['membership_score']:.4f}")
print(f"检索到的相关日志数: {len(top_logs)}")
print(f"最大隶属度条目 ID: {max_row['id']} | μ={max_row['membership_degree']:.4f}")
print(f"最小隶属度条目 ID: {min_row['id']} | μ={min_row['membership_degree']:.4f}")
print("\n各象限数据统计:")
for quadrant in quadrant_colors.keys():
    quad_data = logs_df[logs_df["quadrant"] == quadrant]
    count = len(quad_data)
    avg_membership = quad_data["membership_degree"].mean() if count > 0 else 0.0
    print(f"  {quadrant}: {count} 条记录, 平均隶属度: {avg_membership:.4f}")
print("="*80)

# 输出详细数据
print("\n详细日志数据:")
print(logs_df[["id", "similarity", "correctness_score", "membership_degree", "quadrant"]].to_string(index=False))
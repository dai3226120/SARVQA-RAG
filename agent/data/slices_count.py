# Windows 下 pyarrow(pandas 间接依赖) 先加载会导致 ortools DLL 加载失败(WinError 127)。
# 必须先于 pandas 导入 k_means_constrained，让 ortools 扩展 DLL 先进入进程。
import k_means_constrained  # noqa: F401

import pandas as pd
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.path_tool import get_abs_path

SLICES_CSV = 'agent/data/sar_slices.csv'

# 匹配 slice_id 形如 sar_cluster_<1-3位>_slice_<1-3位>
#
# ⚠️ 两处曾踩过的坑（都会让统计恒为 0 或失真）：
#  1) 不要用开头的 `\b`。slice_id 实际是 f"sar_cluster_{cid}_slice_{n}"，
#     而 `_` 在 Python re 中算**词字符**，`sar_` 与 `cluster` 之间根本没有词边界，
#     `\bcluster_` 永远匹配不上（实测旧 pattern 对全量数据命中 0 条）。
#  2) 不要先 `.astype(str)`。NaN 会被转成字面量字符串 'nan'，使 `na=False` 形同虚设
#     （'nan' 只是碰巧不匹配而已，列类型一变就会静默计入）。
PATTERN = r'cluster_\d{1,3}_slice_\d{1,3}$'


def count_matching_slices(df: pd.DataFrame, pattern: str = PATTERN) -> int:
    """统计 slice_id 符合规则的条数（空值不视为匹配）"""
    return int(df['slice_id'].str.contains(pattern, regex=True, na=False).sum())


def main():
    df = pd.read_csv(get_abs_path(SLICES_CSV))
    count = count_matching_slices(df)
    print(f"符合 'cluster_[1-3位数字]_slice_[1-3位数字]' 规则的数量为: {count}")
    return count


if __name__ == "__main__":
    main()

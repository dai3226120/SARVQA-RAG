# tests/test_group_d_config_and_logging.py
"""丁组回归测试：配置说谎 / 异常信息丢失类缺陷的防护。

覆盖（全项目 ocr 扫描中被 ≥2 套独立运行共同确认的 critical）：
  1. utils/file_handler.py
     - error 路径返回 allowed_types（扩展名元组）被调用方当成文件路径
     - logger.error(f"...", {str(e)}) 消息无占位符却传 %-参数 → TypeError 被 logging 吞掉
     - 非文件路径只记日志不返回，继续往下 open()
  2. agent/pyproject.toml
     include 里列了 4 个 pattern 但 where="." 下只有 rag* 能匹配 →
     setuptools **静默忽略**匹配不到的，install 照常成功却少装包
"""
import logging
import os
import tomllib
from pathlib import Path

import pytest

from utils.file_handler import get_file_md5_hex, listdir_with_allowed_type

_ROOT = Path(__file__).resolve().parents[1]


# ══════════════════════════════════════════════════════════════════════
# 1. utils/file_handler.py
# ══════════════════════════════════════════════════════════════════════

def test_listdir_error_path_and_normal_path(tmp_path):
    """回归：路径不是文件夹时，旧实现 `return allowed_types`（如 ('.pdf',)）——
    调用方会把它当**文件路径列表**去迭代/加载，尝试打开名为 ".pdf" 的文件。
    出错应返回空元组，与成功路径的返回类型一致；正常目录不受影响。
    """
    # 出错路径：存在但是文件，不是目录
    not_dir = tmp_path / "not_a_dir.txt"
    not_dir.write_text("x", encoding="utf-8")
    result = listdir_with_allowed_type(str(not_dir), (".pdf", ".txt"))
    assert result == (), f"出错路径返回了非空结果: {result!r}"
    assert isinstance(result, tuple)

    # 正常路径：对照用例
    d = tmp_path / "d"
    d.mkdir()
    for n in ("a.txt", "b.pdf", "c.md"):
        (d / n).write_text(n, encoding="utf-8")
    ok = listdir_with_allowed_type(str(d), (".txt", ".pdf"))
    assert sorted(os.path.basename(p) for p in ok) == ["a.txt", "b.pdf"]


def test_md5_error_logging_does_not_raise(caplog, tmp_path):
    """回归：旧写法 `logger.error(f"...", {str(e)})` 消息里没有占位符，
    却把 {str(e)} 当作 %-格式化参数 → logging 做 msg % args 时抛
    TypeError: not all arguments converted during string formatting，
    该异常被 logging 自身吞掉，**真实异常信息随之丢失**。

    这里让 open() 失败（传目录路径），断言：不抛异常、返回 None、
    且日志里能看到真实错误内容。
    """
    d = tmp_path / "a_dir"
    d.mkdir()

    with caplog.at_level(logging.ERROR):
        assert get_file_md5_hex(str(d)) is None

    assert any("不是文件" in r.message for r in caplog.records), \
        f"未记录预期日志: {[r.message for r in caplog.records]}"

    # 关键断言：每条日志记录都必须能被正常格式化。
    # 旧写法 `logger.error(f"...", {str(e)})` 的 msg 里没有占位符却带了 args，
    # getMessage()（= msg % args）会抛 TypeError；logging 自己把这个异常吞掉
    # 只往 stderr 打一行 "--- Logging error ---"，真实原因就此丢失。
    for r in caplog.records:
        r.getMessage()   # 抛 TypeError 即说明该条日志的 args 与 msg 不匹配


def test_md5_missing_file_returns_none(tmp_path, caplog):
    """对照用例：文件不存在时也应返回 None 并留日志。"""
    with caplog.at_level(logging.ERROR):
        assert get_file_md5_hex(str(tmp_path / "nope.bin")) is None


def test_md5_normal_file_computes_hash(tmp_path):
    """对照用例：正常文件必须仍能算出 md5（修复不得影响主路径）。"""
    f = tmp_path / "a.bin"
    f.write_bytes(b"hello")
    assert get_file_md5_hex(str(f)) == "5d41402abc4b2a76b9719d911017c592"


# ══════════════════════════════════════════════════════════════════════
# 2. agent/pyproject.toml：include 里的每个 pattern 都必须真的能匹配到包
# ══════════════════════════════════════════════════════════════════════

def test_pyproject_declares_only_existing_packages():
    """回归：packages 里声明的每个包都必须真实存在（有目录、有 __init__.py）。

    历史缺陷：原配置把 pyproject 放在 agent/ 下、include 写了 4 个 pattern，
    但该根下只有 rag* 匹配得到 —— setuptools **静默忽略**匹配不到的，
    生成的 editable finder 更把 model/utils 映射到 agent/model、agent/utils
    （两个都不存在的目录），install 照常成功却什么都提供不了。
    现在改为显式列举，本测试确保"声明即存在"。
    """
    p = _ROOT / "pyproject.toml"
    cfg = tomllib.loads(p.read_text(encoding="utf-8"))
    st = cfg["tool"]["setuptools"]
    packages = st["packages"]
    pkg_dir = st["package-dir"]

    assert packages, "packages 为空"
    roots = {name: (_ROOT / d).resolve() for name, d in pkg_dir.items()}
    for name, d in roots.items():
        assert d.is_dir(), f"package-dir 声明的根目录不存在: {name} -> {d}"

    for pkg in packages:
        top, _, sub = pkg.partition(".")
        assert top in roots, f"包 {pkg!r} 的顶层 {top!r} 未在 package-dir 中声明"
        d = roots[top] / sub.replace(".", "/") if sub else roots[top]
        assert d.is_dir(), f"声明的包 {pkg!r} 对应目录不存在: {d}"
        assert (d / "__init__.py").is_file(), f"包 {pkg!r} 缺少 __init__.py: {d}"


def test_pyproject_single_source_of_truth_and_documents_why():
    """回归：构建配置只应有一处，且必须说明为何不用 packages.find。

    项目包分布在两个根（rag* 在 agent/、config/model/tests/utils 在仓库根），
    packages.find 只有一个 where 根覆盖不了；用 where=".." 又会因 PEP420
    把 agent/data、agent/logs、agent/chroma_db 等**数据目录**当成命名空间包。
    这些取舍要留在配置里，避免后人"顺手改回 find"。
    另外 agent/pyproject.toml 已删除（它曾生成错误的 finder 映射）。
    """
    assert not (_ROOT / "agent" / "pyproject.toml").exists(), \
        "agent/pyproject.toml 应已删除，构建配置以仓库根的 pyproject.toml 为准"

    text = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    cfg = tomllib.loads(text)

    assert "packages" in cfg["tool"]["setuptools"], "应显式声明 packages"
    assert "find" not in cfg["tool"]["setuptools"].get("packages", {}), \
        "不应再使用 packages.find（单根限制做不到）"
    # 取舍说明须保留
    for kw in ("两个根", "数据目录", "DEFAULT_EXCLUDE"):
        assert kw in text, f"缺少关于 {kw} 的说明"

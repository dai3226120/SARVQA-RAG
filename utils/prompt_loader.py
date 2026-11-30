import os

from utils.config_handler import prompts_conf
from utils.path_tool import get_abs_path
from utils.logger_handler import logger


def resolve_prompt_path(relative_path: str) -> str:
    """按数据集覆盖提示词文件（多数据集共用一套代码时用）。

    设 `PROMPT_DIR=<名>` 时，先找 `prompts/<名>/<文件名>`；存在就用它，否则回退全局那份。
    **不设 PROMPT_DIR 时行为与改前完全一致**，既有结论可复现。

    为什么需要：JL1（光学、图像对、74% 是 What/Where/Approx）与 SAR-TEXT（SAR、单图、
    74% 是 Yes/No）需要的答题指令完全不同，而本模块原本只有一条全局路径。
    """
    d = os.environ.get("PROMPT_DIR", "").strip()
    if d:
        cand = os.path.join(os.path.dirname(relative_path), d, os.path.basename(relative_path))
        if os.path.isfile(get_abs_path(cand)):
            return cand
    return relative_path


def _read(key: str, tag: str) -> str:
    """按配置项 key 取提示词路径（经 PROMPT_DIR 覆盖）并读回内容。"""
    try:
        path = get_abs_path(resolve_prompt_path(prompts_conf[key]))
    except KeyError as e:
        logger.error(f"[{tag}]在yaml配置项中没有{key}配置项")
        raise e
    try:
        return open(path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[{tag}]解析提示词出错，{str(e)}")
        raise e


#提示词加载工具
def load_system_prompts():
    return _read("system_prompt_path", "load_system_prompts")

def load_system_prompts_wof():
    """加载 wof 变体系统提示词（prompts/system_prompt_wof.txt，无格式化指令版本）"""
    return _read("system_prompt_wof_path", "load_system_prompts_wof")

def load_rag_prompts():
    return _read("rag_summarize_prompt_path", "load_rag_prompts")

def load_report_prompts():
    return _read("report_prompt_path", "load_report_prompts")

def load_agent_prompts():
    return _read("agent_prompt_path", "load_agent_prompts")

def load_default_prompts():
    return _read("default_prompt_path", "load_default_prompts")

if __name__ == "__main__":
    print(load_system_prompts())

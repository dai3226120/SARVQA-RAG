# -*- coding: utf-8 -*-
"""图像预处理工具（2026-10-03）。

背景：DeepSeek 公网 API **拒收 TIFF**（`400 you have uploaded an unsupported image`），
而 val 里有 40 行 .tif（0.8%）。vLLM/doubao 端点都能吃 TIFF，只有 DeepSeek 不行。

处理：仅当环境变量 `IMAGE_TRANSCODE_TIFF=1` 时，把 TIFF 转成**无损 PNG**（缓存到临时目录，
只转一次），返回 PNG 路径；其余情况原样返回。默认不生效 → 其它模型格的输入零影响。
"""
import os
import tempfile

_CACHE_DIR = os.path.join(tempfile.gettempdir(), "sarvqa_tiff_png")


def prepare_image_for_api(image_path: str) -> str:
    """按需把 TIFF 转成 PNG（仅 IMAGE_TRANSCODE_TIFF=1 时）；返回可用的图像路径。"""
    if os.environ.get("IMAGE_TRANSCODE_TIFF") != "1":
        return image_path
    if not str(image_path).lower().endswith((".tif", ".tiff")):
        return image_path
    try:
        from PIL import Image
    except Exception:
        return image_path  # 没有 PIL 就保持原样（上层会照旧失败并记录）
    os.makedirs(_CACHE_DIR, exist_ok=True)
    out = os.path.join(_CACHE_DIR, os.path.basename(str(image_path)) + ".png")
    if os.path.isfile(out):
        return out
    try:
        tmp = out + f".tmp{os.getpid()}"
        Image.open(image_path).convert("RGB").save(tmp, format="PNG")
        os.replace(tmp, out)  # 并发下原子替换
        return out
    except Exception:
        return image_path

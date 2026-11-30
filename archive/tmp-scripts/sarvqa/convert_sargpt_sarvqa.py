#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 SAR-GPT.pth 转成 vLLM 可加载的 HF 目录（/sarvqa 版）

原脚本 `/sarvqa/tinygptv_work/scripts/convert_tinygptv.py` 的路径全是 gpushare 时代的
`/hy-tmp/...`，且 phi-2 要求分片索引文件（本机 `ref_phi2_dir` 只有单文件）。
本适配器：
  1) 给 ref_phi2_dir 补一个合成的 model.safetensors.index.json（单分片，格式合法）
  2) 覆盖原模块的路径常量（不复制粘贴 260 行转换逻辑，改一处源）
  3) 调用原 main()

用法（目标机上，必须用 imagerag_env_npu 的 python）:
    TINYGPTV_CKPT=/sarvqa/models/SAR-GPT.pth OUT=/sarvqa/models/SAR-GPT-hf \
        /sarvqa/ImageRAG/imagerag_env_npu/bin/python /sarvqa/tinygptv_work/scripts/convert_sargpt_sarvqa.py

    # 用现成的 Stage4 权重做链路自测（不生成真 SAR-GPT）：
    TINYGPTV_CKPT=/sarvqa/tinygptv_work/tinygptv_ckpt/TinyGPT-V_for_Stage4.pth \
        OUT=/sarvqa/models/_stage4_conv_test \
        /sarvqa/ImageRAG/imagerag_env_npu/bin/python .../convert_sargpt_sarvqa.py
"""
import importlib.util
import json
import os
import sys

ROOT = "/sarvqa/tinygptv_work"
SRC_SCRIPT = f"{ROOT}/scripts/convert_tinygptv.py"

# ---- 路径常量（原脚本里是 /hy-tmp/...，这里全部落到 /sarvqa）----
EVA_VIT = os.environ.get("EVA_VIT", "/sarvqa/torch_cache/hub/checkpoints/eva_vit_g.pth")
BLIP2 = os.environ.get("BLIP2", f"{ROOT}/weights/blip2_pretrained_flant5xxl.pth")
PHI2_SNAP = os.environ.get("PHI2_SNAP", f"{ROOT}/ref_phi2_dir")
CKPT = os.environ.get("TINYGPTV_CKPT", "/sarvqa/models/SAR-GPT.pth")
OUT = os.environ.get("OUT", "/sarvqa/models/SAR-GPT-hf")


def ensure_phi2_index(snap: str) -> None:
    """ref_phi2_dir 是单文件模型；原脚本要求分片索引，这里补一份合成索引。"""
    idx = os.path.join(snap, "model.safetensors.index.json")
    single = os.path.join(snap, "model.safetensors")
    if os.path.exists(idx):
        print(f"[phi2] 索引已存在: {idx}")
        return
    assert os.path.exists(single), f"既无索引也无单文件: {snap}"
    from safetensors import safe_open
    with safe_open(single, framework="pt") as f:
        keys = list(f.keys())
    with open(idx, "w") as fp:
        json.dump({"metadata": {"total_size": os.path.getsize(single)},
                   "weight_map": {k: "model.safetensors" for k in keys}}, fp)
    print(f"[phi2] 已补合成索引，共 {len(keys)} 个张量 -> {idx}")


def main():
    for name, path in (("EVA_VIT", EVA_VIT), ("BLIP2", BLIP2), ("CKPT", CKPT)):
        if not os.path.exists(path):
            print(f"[ERROR] 缺文件 {name}={path}", file=sys.stderr)
            sys.exit(2)
    ensure_phi2_index(PHI2_SNAP)
    print(f"[cfg] CKPT={CKPT}\n      OUT={OUT}\n      PHI2={PHI2_SNAP}")

    spec = importlib.util.spec_from_file_location("conv", SRC_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # 只执行常量定义，无副作用

    # 覆盖路径常量后再跑
    mod.ROOT = ROOT
    mod.OUT = OUT
    mod.EVA_VIT = EVA_VIT
    mod.BLIP2 = BLIP2
    mod.PHI2_SNAP = PHI2_SNAP
    mod.CKPT = CKPT
    # ⚠️ 原脚本按 **文件名** 里有没有 "Stage4" 选 template —— SAR-GPT.pth 不含该字样，
    #    会被误判成 VICUNA0。但 SAR-GPT 的 checkpoint config 里写明
    #    `arch: minigpt_v2` / `end_sym: "###"` / `output_dir: .../stage4-FT-log`
    #    （即 Stage4 的 SAR 微调版），必须用 MINIGPTV2。
    #
    # ⚠️⚠️ 原脚本里 `CHAT_TEMPLATE = os.environ.get("TINYGPTV_CHAT_TEMPLATE", default_chat_template())`
    #    的语义是"环境变量里放**模板全文**"。若直接传名字 "minigptv2"，写出来的
    #    chat_template.jinja 就只有这五个字母 → 服务端报
    #    `AssertionError: Failed to apply prompt replacement for mm_items['image'][0]`（500）。
    #    这里做名称→常量的映射，同时保留"传全文"的原语义。
    forced = os.environ.get("TINYGPTV_CHAT_TEMPLATE")
    by_name = {
        "minigptv2": mod.TEMPLATE_MINIGPTV2,
        "vicuna0": mod.TEMPLATE_VICUNA0,
    }
    if forced and forced.strip().lower() in by_name:
        mod.CHAT_TEMPLATE = by_name[forced.strip().lower()]
        print(f"[cfg] chat_template 按名称指定: {forced.strip().lower()}")
    elif forced:
        mod.CHAT_TEMPLATE = forced
        print("[cfg] chat_template 按全文指定（环境变量内容原样使用）")
    else:
        mod.CHAT_TEMPLATE = mod.default_chat_template()
    which = {mod.TEMPLATE_MINIGPTV2: "MINIGPTV2", mod.TEMPLATE_VICUNA0: "VICUNA0"}
    print(f"[cfg] chat_template={which.get(mod.CHAT_TEMPLATE, 'custom')}"
          f" (含 <ImageHere>: {'<ImageHere>' in mod.CHAT_TEMPLATE})")

    # ⚠️ 原脚本的 __main__ 是 main() + write_configs() 两步；
    #    只调 main() 会只产出 model.safetensors，缺 config.json / preprocessor / tokenizer，
    #    vLLM 加载时会认不出架构。
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(f"{OUT}/model.safetensors"):
        mod.main()
    else:
        print("[skip] model.safetensors 已存在，只补写配置")
    mod.write_configs()

    # ⚠️ write_configs() 每次都会把 max_position_embeddings 写回 phi-2 的 2048，
    #    而历史 sargpt 服务端是按 --max-model-len 2600 起的（配置注释里"文本预算≈2549 tokens"
    #    即基于此）。vLLM 用 max_position_embeddings 校验 max_model_len，不放开则起不来。
    #    放在最后执行，避免被 write_configs 覆盖（踩过一次）。
    maxlen = int(os.environ.get("MAX_POS_EMB", "2600"))
    cfg_path = os.path.join(OUT, "config.json")
    with open(cfg_path) as fp:
        d = json.load(fp)
    if isinstance(d.get("text_config"), dict):
        d["text_config"]["max_position_embeddings"] = maxlen
    d["max_position_embeddings"] = maxlen
    with open(cfg_path, "w") as fp:
        json.dump(d, fp, indent=2)
    print(f"[cfg] max_position_embeddings -> {maxlen}（末步覆盖，防止被 write_configs 重置）")
    print(f"[OK] 转换完成 -> {OUT}")


if __name__ == "__main__":
    main()

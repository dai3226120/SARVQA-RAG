#!/usr/bin/env bash
# SAR-GPT 一键部署（权重到位后跑这一条即可）
#
# 前置（2026-09-19 已全部就位，无需再准备）：
#   /sarvqa/torch_cache/hub/checkpoints/eva_vit_g.pth        2.0GB  EVA-G 视觉塔
#   /sarvqa/tinygptv_work/weights/blip2_pretrained_flant5xxl.pth  433MB  Q-Former
#   /sarvqa/models/phi-2/                                    5.2GB  Phi-2 基座（原始 HF 格式）
#   /sarvqa/tinygptv_work/scripts/convert_sargpt_sarvqa.py   转换适配器（已实测跑通）
#
# 用法（目标机上）：
#   bash /sarvqa/deploy_sargpt.sh /path/to/SAR-GPT.pth
#
# 做的事：转换 → 替换 /sarvqa/models/SAR-GPT → 重启 8907 → 端到端冒烟
set -uo pipefail

CKPT="${1:?用法: $0 <SAR-GPT.pth 路径>}"
OUT=/sarvqa/models/SAR-GPT-hf
PY=/sarvqa/ImageRAG/imagerag_env_npu/bin/python

[ -f "$CKPT" ] || { echo "[error] 找不到权重文件: $CKPT"; exit 1; }
echo "[1/4] 转换 $CKPT -> $OUT"
# ⚠️ SAR-GPT 的 checkpoint config 写明 arch=minigpt_v2 / image_size=448 / end_sym="###"
#    （即 Stage4 的 SAR 微调版），但转换脚本按文件名里有没有 "Stage4" 自动选模板会选错
#    → 这里显式指定 MINIGPTV2 模板 + 448 分辨率
TINYGPTV_CKPT="$CKPT" PHI2_SNAP=/sarvqa/models/phi-2 OUT="$OUT" \
    TINYGPTV_CHAT_TEMPLATE=minigptv2 TINYGPTV_IMAGE_SIZE=448 \
    "$PY" /sarvqa/tinygptv_work/scripts/convert_sargpt_sarvqa.py || exit 1

# tokenizer 附属文件补齐（转换器只写 fast tokenizer 的几件）
for f in vocab.json merges.txt; do [ -f "$OUT/$f" ] || cp /sarvqa/models/phi-2/$f "$OUT/"; done
for f in special_tokens_map.json added_tokens.json; do
    [ -f "$OUT/$f" ] || cp /sarvqa/models/_stage4_conv_test/$f "$OUT/" 2>/dev/null
done

# ⚠️ 放开位置编码上限到 2600：转换器沿用 phi-2 的 2048，而历史 sargpt 服务端
#    是按 --max-model-len 2600 起的（配置注释里那条"文本预算≈2549 tokens"就基于此）。
#    vLLM 会以 max_position_embeddings 为上限校验 max_model_len，不放开则起不来。
"$PY" - "$OUT" <<'PYEOF'
import json, sys
p = sys.argv[1] + "/config.json"
d = json.load(open(p))
for k in ("text_config",):
    if isinstance(d.get(k), dict):
        d[k]["max_position_embeddings"] = 2600
d.setdefault("max_position_embeddings", 2600)
d["max_position_embeddings"] = 2600
json.dump(d, open(p, "w"), indent=2)
print(f"    max_position_embeddings -> 2600 ({p})")
PYEOF

echo "[2/4] 替换 /sarvqa/models/SAR-GPT 软链"
bash /sarvqa/start_internvl_npu.sh sargpt stop 2>&1 | tail -1
rm -f /sarvqa/models/SAR-GPT && ln -sfn "$OUT" /sarvqa/models/SAR-GPT

echo "[3/4] 启动 8907（真 SAR-GPT 用 MAXLEN=2600）"
# NPU 5 与 tinygptv 共卡；显存紧就先把 tinygptv 停掉，或改 NPU_OVERRIDE=<空闲卡>
setsid nohup env NPU_OVERRIDE="${NPU_OVERRIDE:-5}" MAXLEN="${MAXLEN:-2600}" UTIL="${UTIL:-0.30}" \
    bash /sarvqa/start_internvl_npu.sh sargpt start > /sarvqa/deploy_sargpt.log 2>&1 < /dev/null &
for _ in $(seq 1 80); do curl -s -m 3 http://127.0.0.1:8907/v1/models >/dev/null 2>&1 && break; sleep 5; done

echo "[4/4] 端到端冒烟"
"$PY" - <<'PY'
import base64, io, json, time, urllib.request
from PIL import Image
im = Image.new("RGB", (448, 448), (120, 60, 30)); b = io.BytesIO(); im.save(b, "JPEG")
body = json.dumps({"model": "sargpt", "max_tokens": 32, "temperature": 0.2,
    "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()}},
        {"type": "text", "text": "What do you see in this image?"}]}]}).encode()
req = urllib.request.Request("http://127.0.0.1:8907/v1/chat/completions", data=body,
                             headers={"Content-Type": "application/json"})
t0 = time.time()
try:
    r = json.load(urllib.request.urlopen(req, timeout=300))
    print(f"   ✅ {time.time()-t0:.1f}s -> {r['choices'][0]['message']['content'][:100]!r}")
except Exception as e:
    print(f"   ✗ {type(e).__name__}: {e}")
PY
echo
echo "完成。评测："
echo "  MODEL_KEY=agent-text-sargpt MAX_PROCESS_ROWS=100 python benchmark/main_eval.py"
echo "  （主库 config 里 sargpt_api_endpoint 已指向 http://10.200.32.5:8907/v1，无需再改）"

#!/usr/bin/env bash
# 新增视觉模型服务管理（Ascend NPU）—— InternVL2_5-8B / InternVL3-8B / InternVL3_5-8B / sargpt
# 用法: bash start_internvl_npu.sh <internvl2_5|internvl3|internvl3_5|sargpt> [start|stop|tail|status|restart]
#
# 与 start_model_npu.sh 同构（停止只按 pidfile 杀本服务进程树，绝不 pkill vllm）。
# NPU 3 目前空闲（0/1/2 是别人的，4/5/6/7 是已发布的四个模型）。
# 三个 InternVL 共用 NPU 3，靠 gpu-memory-utilization 分摊；权重合计 ~49GB / 64GB。
set -eo pipefail

set +u; source /etc/profile.d/gehua-ascend.sh; set -u

SVC="${1:?用法: $0 <internvl2_5|internvl3|internvl3_5|sargpt> [start|stop|tail|status|restart]}"
ACTION="${2:-start}"

case "$SVC" in
    internvl2_5)
        NPU=${NPU_OVERRIDE:-3}; PORT=8904; UTIL=${UTIL:-0.85}; NAME=internvl2_5-8b
        MODEL=/sarvqa/models/InternVL2_5-8B
        EXTRA=(--max-model-len 8192 --limit-mm-per-prompt '{"image": 1}')
        ;;
    internvl3)
        NPU=${NPU_OVERRIDE:-3}; PORT=8905; UTIL=${UTIL:-0.85}; NAME=internvl3-8b
        MODEL=/sarvqa/models/InternVL3-8B
        EXTRA=(--max-model-len 8192 --limit-mm-per-prompt '{"image": 1}')
        ;;
    internvl3_5)
        NPU=${NPU_OVERRIDE:-3}; PORT=8906; UTIL=${UTIL:-0.85}; NAME=internvl3_5-8b
        MODEL=/sarvqa/models/InternVL3_5-8B
        EXTRA=(--max-model-len 8192 --limit-mm-per-prompt '{"image": 1}')
        ;;
    sargpt)
        # SAR-GPT：TinyGPT-V 同架构（minigpt_v2 自写插件），需要 VLLM_PLUGINS 同时保留 ascend
        # NPU/MAXLEN 可覆盖：真 SAR-GPT 用 2600（服务端硬上限），
        # 用 Stage4 权重做替身验证时位置编码只到 2048，需 MAXLEN=2048
        NPU=${NPU_OVERRIDE:-3}; PORT=8907; UTIL=${UTIL:-0.85}; NAME=sargpt
        MODEL=/sarvqa/models/SAR-GPT
        EXTRA=(--max-model-len ${MAXLEN:-2600}
               --limit-mm-per-prompt '{"image": 1}'
               --enforce-eager
               --dtype float16)
        EXTRA_ENV=(VLLM_PLUGINS=tinygptv,ascend TINYGPTV_IMAGE_SIZE=448)
        ;;
    *)
        echo "[error] 未知服务: $SVC"; exit 1 ;;
esac

EXTRA_ENV=(${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"})

export ASCEND_RT_VISIBLE_DEVICES=$NPU
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/sarvqa/hf_cache"
export NLTK_DATA="/sarvqa/nltk_data"
export PYTHONPATH="/sarvqa/ImageRAG/ImageRAG${PYTHONPATH:+:$PYTHONPATH}"
# 内部 OBS/HF 缓存不走代理
export no_proxy="localhost,127.0.0.1,10.0.0.0/8,192.168.0.0/16"
export NO_PROXY="$no_proxy"

VENV=/sarvqa/ImageRAG/imagerag_env_npu
LOG=/sarvqa/vllm_${SVC}_npu.log
PIDFILE=${LOG%.log}.pid
BASE_URL="http://127.0.0.1:${PORT}"

is_up() { curl -s "${BASE_URL}/v1/models" >/dev/null 2>&1; }

cmd_start() {
    if is_up; then echo "[info] $SVC 已在运行 ($BASE_URL)"; exit 0; fi
    nohup env "${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"}" "$VENV/bin/vllm" serve "$MODEL" \
        --served-model-name "$NAME" \
        --port "$PORT" \
        --gpu-memory-utilization "$UTIL" \
        "${EXTRA[@]}" \
        --trust-remote-code \
        > "$LOG" 2>&1 &
    echo $! > "$PIDFILE"
    echo "[info] $SVC 启动中 (PID $!, NPU $NPU, 端口 $PORT), 日志: $LOG"
    for _ in $(seq 1 300); do
        if is_up; then echo "[info] $SVC 已就绪: $BASE_URL (模型名 $NAME)"; return 0; fi
        sleep 2
    done
    echo "[error] 等待超时, 见日志: $LOG"; tail -n 40 "$LOG"; exit 1
}

cmd_stop() {
    local pid=""
    [ -f "$PIDFILE" ] && pid=$(cat "$PIDFILE")
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
        echo "[warn] $SVC pidfile 无效或进程已不在"; rm -f "$PIDFILE"; return 0
    fi
    echo "[info] 停止 $SVC (PID $pid) 及其子进程（只动本服务）"
    pkill -TERM -P "$pid" 2>/dev/null || true
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -0 "$pid" 2>/dev/null && { pkill -9 -P "$pid" 2>/dev/null || true; kill -9 "$pid" 2>/dev/null || true; }
    rm -f "$PIDFILE"
    echo "[info] $SVC 已停止"
}

case "$ACTION" in
    start|startup) cmd_start ;;
    stop|shutdown) cmd_stop ;;
    tail)          tail -n 50 "$LOG" ;;
    logs|logf)     tail -n 50 -f "$LOG" ;;
    status)        if is_up; then echo "[info] $SVC 运行中 ($BASE_URL)"; else echo "[info] $SVC 未运行"; fi
                   pgrep -af "vllm serve.*$SVC" || true ;;
    restart)       cmd_stop; echo; cmd_start ;;
    *) echo "用法: bash $0 <internvl2_5|internvl3|internvl3_5|sargpt> [start|stop|tail|status|restart]"; exit 1 ;;
esac

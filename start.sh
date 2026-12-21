#!/usr/bin/env bash
# Bulletproof detached launcher for Muse-Glimmer-1.5-30B-NVFP4 on DGX Spark via SGLang.
# Reuses cached Hugging Face checkpoints and Docker images automatically when already installed.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

die()  { echo "[error] $*" >&2; exit 1; }
warn() { echo "[warn] $*" >&2; }

usage() {
  cat <<'EOF'
Usage: ./start.sh [options]

Options:
  --profile NAME       Preset: balanced (default 512K/C8) | fast (128K/C8) | long (1M/C2)
  --spec MODE          Speculative decoding: dflash | off
  --draft-tokens N     Override SGLANG_SPEC_NUM_DRAFT_TOKENS (tuned default: 8)
  --mem-fraction FLOAT Override SGLANG_MEM_FRACTION (default: 0.70)
  --port PORT          Override PORT (default: 8000)
  --recipe PATH        Path to recipe env file (default: ./recipe.env)
  --engine ENGINE      Override ENGINE (default: sglang)
  --quant QUANT        Override QUANT label
  --dry-run            Print resolved docker command and exit
  --no-wait            Start detached and return immediately without polling /health
  --follow             Stream startup logs and keep tailing after ready (Ctrl+C detaches)
  --quiet              Suppress live startup log stream (show periodic heartbeat instead)
  --stop               Stop and remove the SGLang container
  --status             Print container status and exit
  --force              Bypass unified-memory headroom guard
  -h, --help           Show this help

The server always runs detached (docker run -d). On interactive terminals, ./start.sh
streams live startup logs until /health passes and then returns to your prompt.
Press Ctrl+C anytime during startup or --follow to free your terminal without stopping
the container.
Stop the model with: ./stop.sh  (or ./start.sh --stop)
EOF
  exit 0
}

DRY_RUN=false
NO_WAIT=false
FOLLOW=false
QUIET=false
FORCE=false
ACTION="start"
RECIPE_PATH="${RECIPE_PATH:-$REPO_ROOT/recipe.env}"
OPT_PROFILE=""
OPT_SPEC=""
OPT_DRAFT_TOKENS=""
OPT_MEM_FRACTION=""
OPT_ENGINE=""
OPT_QUANT=""
OPT_PORT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)      OPT_PROFILE="$2"; shift 2 ;;
    --spec)         OPT_SPEC="$2"; shift 2 ;;
    --draft-tokens) OPT_DRAFT_TOKENS="$2"; shift 2 ;;
    --mem-fraction) OPT_MEM_FRACTION="$2"; shift 2 ;;
    --port)         OPT_PORT="$2"; shift 2 ;;
    --recipe)       RECIPE_PATH="$2"; shift 2 ;;
    --engine)       OPT_ENGINE="$2"; shift 2 ;;
    --quant)        OPT_QUANT="$2"; shift 2 ;;
    --dry-run)      DRY_RUN=true; shift ;;
    --no-wait)      NO_WAIT=true; shift ;;
    --follow)       FOLLOW=true; shift ;;
    --quiet)        QUIET=true; shift ;;
    --stop)         ACTION="stop"; shift ;;
    --status)       ACTION="status"; shift ;;
    --force)        FORCE=true; shift ;;
    -h|--help)      usage ;;
    *) die "Unknown argument: $1 (see --help)" ;;
  esac
done

[[ -f "$RECIPE_PATH" ]] || die "Missing recipe file: $RECIPE_PATH"

# shellcheck disable=SC1090
source "$RECIPE_PATH"

if [[ -n "$OPT_PROFILE" ]]; then
  case "$OPT_PROFILE" in
    balanced)
      CTX_SIZE=524288
      PARALLEL=8
      SGLANG_MEM_FRACTION=0.70
      SGLANG_SWA_FULL_TOKENS_RATIO=""
      ;;
    fast)
      CTX_SIZE=131072
      PARALLEL=8
      SGLANG_MEM_FRACTION=0.65
      SGLANG_SWA_FULL_TOKENS_RATIO=""
      ;;
    long)
      CTX_SIZE=1048576
      PARALLEL=2
      SGLANG_MEM_FRACTION=0.78
      SGLANG_SWA_FULL_TOKENS_RATIO="0.25"
      ;;
    *) die "Unknown --profile '$OPT_PROFILE' (expected balanced|fast|long)" ;;
  esac
fi

if [[ -n "$OPT_SPEC" ]]; then
  case "$OPT_SPEC" in
    dflash) SGLANG_SPEC_ALGORITHM="DFLASH" ;;
    off)    SGLANG_SPEC_ALGORITHM="none" ;;
    *) die "Unknown --spec '$OPT_SPEC' (expected dflash|off)" ;;
  esac
fi

[[ -n "$OPT_DRAFT_TOKENS" ]] && SGLANG_SPEC_NUM_DRAFT_TOKENS="$OPT_DRAFT_TOKENS"
[[ -n "$OPT_MEM_FRACTION" ]] && SGLANG_MEM_FRACTION="$OPT_MEM_FRACTION"
[[ -n "$OPT_ENGINE" ]] && ENGINE="$OPT_ENGINE"
[[ -n "$OPT_QUANT"  ]] && QUANT="$OPT_QUANT"
[[ -n "$OPT_PORT"   ]] && PORT="$OPT_PORT"

ENGINE="${ENGINE:-sglang}"
SGLANG_CONTAINER="${SGLANG_CONTAINER:-sglang_muse_glimmer_15_30b}"
ENGINE_SCRIPT="${REPO_ROOT}/engines/${ENGINE}.sh"
[[ -x "$ENGINE_SCRIPT" ]] || die "Unsupported or non-executable engine adapter: $ENGINE_SCRIPT"

if [[ "$ACTION" == "stop" ]]; then
  exec "$ENGINE_SCRIPT" stop
elif [[ "$ACTION" == "status" ]]; then
  exec "$ENGINE_SCRIPT" status
fi

# Prerequisite checks
for cmd in docker nvidia-smi curl; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    [[ "$DRY_RUN" == true ]] && warn "Required command not found: $cmd" || die "Required command not found: $cmd"
  fi
done
if command -v docker >/dev/null 2>&1 && ! docker info >/dev/null 2>&1; then
  [[ "$DRY_RUN" == true ]] && warn "Docker daemon is not reachable." || die "Docker daemon is not running or inaccessible."
fi

HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"

resolve_snapshot() {
  local repo="$1"
  local slug="models--${repo//\//--}"
  if [[ -d "${HF_CACHE}/hub/${slug}/snapshots" ]]; then
    ls -1dt "${HF_CACHE}/hub/${slug}/snapshots"/* 2>/dev/null | head -n 1 || true
  fi
}

MODEL_DIR="${MODEL_DIR:-$(resolve_snapshot "$HF_REPO")}"
if [[ -n "$MODEL_DIR" ]]; then
  MODEL_FILE="$MODEL_DIR"
  MODEL_CACHE_LABEL="cached ($MODEL_DIR)"
else
  MODEL_FILE="$HF_REPO"
  MODEL_CACHE_LABEL="not cached (will download on first run)"
fi

DRAFT_CACHE_LABEL="disabled"
if [[ -n "${SGLANG_SPEC_ALGORITHM:-}" && "${SGLANG_SPEC_ALGORITHM}" != "none" && "${SGLANG_SPEC_ALGORITHM}" != "off" ]]; then
  DRAFT_DIR="$(resolve_snapshot "${SGLANG_DRAFT_MODEL:-meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant}")"
  if [[ -n "$DRAFT_DIR" ]]; then
    DRAFT_CACHE_LABEL="cached ($DRAFT_DIR)"
  else
    DRAFT_CACHE_LABEL="not cached (will download on first run)"
  fi
fi

# Memory snapshot (DGX Spark unified RAM/VRAM)
read -r HOST_TOTAL_B HOST_USED_B HOST_AVAIL_B < <(free -b | awk '/^Mem:/ {print $2, $3, $7}')
HOST_TOTAL_GB="$(awk -v b="$HOST_TOTAL_B" 'BEGIN { printf "%.1f", b/1024/1024/1024 }')"
HOST_USED_GB="$(awk -v b="$HOST_USED_B" 'BEGIN { printf "%.1f", b/1024/1024/1024 }')"
HOST_AVAIL_GB="$(awk -v b="$HOST_AVAIL_B" 'BEGIN { printf "%.1f", b/1024/1024/1024 }')"

GPU_SNAPSHOT=""
if command -v nvitop >/dev/null 2>&1; then
  NVITOP_PY="$(head -1 "$(command -v nvitop)" | sed 's/^#![[:space:]]*//')"
  if [[ -x "$NVITOP_PY" ]]; then
    SNAP="$("$NVITOP_PY" -c 'from nvitop import Device; d=Device(0); print(d.memory_used(), d.memory_total(), d.memory_free())' 2>/dev/null || true)"
    if [[ -n "$SNAP" ]]; then
      read -r _u _t _f <<<"$SNAP"
      if [[ "$_t" =~ ^[0-9]+$ && "$_t" -gt 0 ]]; then
        GPU_USED_GB="$(awk -v b="$_u" 'BEGIN { printf "%.1f", b/1024/1024/1024 }')"
        GPU_TOTAL_GB="$(awk -v b="$_t" 'BEGIN { printf "%.1f", b/1024/1024/1024 }')"
        GPU_FREE_GB="$(awk -v b="$_f" 'BEGIN { printf "%.1f", b/1024/1024/1024 }')"
        GPU_SNAPSHOT="  gpu:    ${GPU_USED_GB} / ${GPU_TOTAL_GB} GiB used, ${GPU_FREE_GB} GiB free"
      fi
    fi
  fi
fi

RESERVE_GB="$(awk -v total="$HOST_TOTAL_GB" -v frac="$SGLANG_MEM_FRACTION" 'BEGIN { printf "%.1f", total * frac }')"
LEFTOVER_GB="$(awk -v avail="$HOST_AVAIL_GB" -v res="$RESERVE_GB" 'BEGIN { printf "%.1f", avail - res }')"

OWN_RUNNING=false
if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "$SGLANG_CONTAINER"; then
  OWN_RUNNING=true
fi

IMAGE_STATE="not cached (will docker pull)"
if docker image inspect "$SGLANG_IMAGE" >/dev/null 2>&1; then
  IMAGE_STATE="cached locally"
fi

echo "── Memory snapshot (DGX Spark unified) ──"
echo "  host:   ${HOST_USED_GB} / ${HOST_TOTAL_GB} GiB used, ${HOST_AVAIL_GB} GiB available"
[[ -n "$GPU_SNAPSHOT" ]] && echo "$GPU_SNAPSHOT"
echo "  slice:  ~${RESERVE_GB} GiB (mem-fraction=${SGLANG_MEM_FRACTION}), ~${LEFTOVER_GB} GiB headroom"
echo "── Launch config ──"
echo "  recipe: $RECIPE_PATH"
echo "  image:  $SGLANG_IMAGE [$IMAGE_STATE]"
echo "  model:  $HF_REPO — $MODEL_CACHE_LABEL"
echo "  draft:  ${SGLANG_DRAFT_MODEL:-none} — $DRAFT_CACHE_LABEL"
echo "  spec:   ${SGLANG_SPEC_ALGORITHM:-none} (draft_tokens=${SGLANG_SPEC_NUM_DRAFT_TOKENS:-n/a})"
echo "  kv:     ${SGLANG_KV_DTYPE:-auto}  ctx=${CTX_SIZE}  parallel=${PARALLEL}"
echo "  served: $SERVED_NAME  (http://127.0.0.1:${PORT}/v1)"

if [[ "$OWN_RUNNING" == false ]]; then
  AVAIL_LOW="$(awk -v a="$HOST_AVAIL_GB" -v m="${MIN_FREE_GIB}" 'BEGIN { print (a < m) ? 1 : 0 }')"
  HEADROOM_LOW="$(awk -v l="$LEFTOVER_GB" 'BEGIN { print (l < 10) ? 1 : 0 }')"
  if [[ "$AVAIL_LOW" -eq 1 ]]; then
    if [[ "$DRY_RUN" == true || "$FORCE" == true ]]; then
      warn "MemAvailable (${HOST_AVAIL_GB} GiB) < MIN_FREE_GIB (${MIN_FREE_GIB} GiB)."
    else
      die "MemAvailable (${HOST_AVAIL_GB} GiB) < MIN_FREE_GIB (${MIN_FREE_GIB} GiB). Free memory or pass --force."
    fi
  fi
  if [[ "$HEADROOM_LOW" -eq 1 ]]; then
    if [[ "$DRY_RUN" == true || "$FORCE" == true ]]; then
      warn "Estimated headroom outside static slice (${LEFTOVER_GB} GiB) < 10 GiB."
    else
      die "Estimated headroom outside static slice (${LEFTOVER_GB} GiB) < 10 GiB. Lower --mem-fraction or pass --force."
    fi
  fi
fi

OTHERS="$(docker ps --format '{{.Names}}' 2>/dev/null | grep -E 'vllm|sglang|llama|tensorfold|-tf$' | grep -v "^${SGLANG_CONTAINER}$" || true)"
[[ -n "$OTHERS" ]] && warn "Other inference containers running (shared unified memory):"$'\n'"$OTHERS"

PORT_HIT="$(ss -ltnp 2>/dev/null | awk -v p=":${PORT}" '$4 ~ p"$" {print; exit}' || true)"
if [[ -n "$PORT_HIT" ]]; then
  if [[ "$OWN_RUNNING" == true ]]; then
    echo "  note:   port ${PORT} currently held by existing ${SGLANG_CONTAINER} (will restart/replace)."
  elif [[ "$DRY_RUN" == true ]]; then
    warn "Port ${PORT} is in use: ${PORT_HIT}"
  else
    die "Port ${PORT} is already in use: ${PORT_HIT}"
  fi
fi

export REPO_ROOT HF_CACHE MODEL_DIR MODEL_FILE
export ENGINE HF_REPO QUANT SERVED_NAME HOST PORT CTX_SIZE PARALLEL START_TIMEOUT MIN_FREE_GIB
export SGLANG_IMAGE SGLANG_CONTAINER SGLANG_CACHE_DIR SGLANG_TP_SIZE SGLANG_MEM_FRACTION SGLANG_KV_DTYPE
export SGLANG_REASONING_PARSER SGLANG_TOOL_CALL_PARSER SGLANG_SWA_FULL_TOKENS_RATIO SGLANG_DISABLE_RADIX_CACHE
export SGLANG_SPEC_ALGORITHM SGLANG_DRAFT_MODEL SGLANG_DRAFT_QUANT SGLANG_DRAFT_KV_DTYPE SGLANG_SPEC_NUM_DRAFT_TOKENS
export SGLANG_ATTENTION_BACKEND SGLANG_CHUNKED_PREFILL_SIZE SGLANG_MAX_PREFILL_TOKENS SGLANG_SCHEDULE_POLICY
export SGLANG_CUDA_GRAPH_MAX_BS SGLANG_DISABLE_CUDA_GRAPH SGLANG_ENABLE_TORCH_COMPILE SGLANG_EXTRA_ARGS

mkdir -p "$REPO_ROOT/logs"

if [[ "$DRY_RUN" == true ]]; then
  exec "$ENGINE_SCRIPT" dry-run
fi

START_TS="$(date +%s.%3N)"
"$ENGINE_SCRIPT" start

echo "Endpoint: http://127.0.0.1:${PORT}/v1"
echo "Logs:     docker logs -f ${SGLANG_CONTAINER}"
echo "Stop:     ./stop.sh  (or ./start.sh --stop)"

if [[ "$NO_WAIT" == true ]]; then
  echo "Started detached (--no-wait)."
  exit 0
fi

LOG_PID=""
stop_log_tail() {
  if [[ -n "$LOG_PID" ]] && kill -0 "$LOG_PID" 2>/dev/null; then
    kill "$LOG_PID" 2>/dev/null || true
    wait "$LOG_PID" 2>/dev/null || true
  fi
  LOG_PID=""
}

trap 'stop_log_tail; echo ""; echo "[detached] Container ${SGLANG_CONTAINER} is still running in the background."; echo "  Logs: docker logs -f ${SGLANG_CONTAINER}"; echo "  Stop: ./stop.sh"; exit 0' INT
trap 'stop_log_tail' EXIT

STREAM_LOGS=false
if [[ "$QUIET" == false && ( -t 1 || "$FOLLOW" == true ) ]]; then
  STREAM_LOGS=true
fi

if [[ "$STREAM_LOGS" == true ]]; then
  echo "Streaming startup logs (Ctrl+C detaches without stopping the server)..."
  docker logs -f "$SGLANG_CONTAINER" 2>&1 &
  LOG_PID=$!
else
  echo "Waiting for readiness on http://127.0.0.1:${PORT} (timeout ${START_TIMEOUT}s; Ctrl+C detaches without stopping the server)..."
fi

DEADLINE_TS="$(awk -v s="$START_TS" -v t="$START_TIMEOUT" 'BEGIN { printf "%.3f", s + t }')"
LAST_HEARTBEAT=0

while true; do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 || \
     curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    NOW_TS="$(date +%s.%3N)"
    ELAPSED="$(awk -v n="$NOW_TS" -v s="$START_TS" 'BEGIN { printf "%.1f", n - s }')"
    if [[ "$FOLLOW" == true ]]; then
      echo ""
      echo "READY in ${ELAPSED}s at http://127.0.0.1:${PORT}/v1 (following logs; Ctrl+C detaches without stopping the server)"
      if [[ -n "$LOG_PID" ]] && kill -0 "$LOG_PID" 2>/dev/null; then
        wait "$LOG_PID" || true
      else
        docker logs -f --tail 20 "$SGLANG_CONTAINER" || true
      fi
    else
      stop_log_tail
      echo ""
      echo "READY in ${ELAPSED}s at http://127.0.0.1:${PORT}/v1 (running detached — stop with ./stop.sh)"
    fi
    break
  fi

  if ! "$ENGINE_SCRIPT" status >/dev/null 2>&1; then
    stop_log_tail
    echo "[error] Container ${SGLANG_CONTAINER} exited before becoming ready." >&2
    if [[ "$STREAM_LOGS" == false ]]; then
      echo "--- last 40 lines of docker logs ${SGLANG_CONTAINER} ---" >&2
      docker logs --tail 40 "$SGLANG_CONTAINER" >&2 || true
    fi
    exit 1
  fi

  NOW_TS="$(date +%s.%3N)"
  TIMED_OUT="$(awk -v n="$NOW_TS" -v d="$DEADLINE_TS" 'BEGIN { print (n >= d) ? 1 : 0 }')"
  if [[ "$TIMED_OUT" -eq 1 ]]; then
    stop_log_tail
    echo "[error] Timed out after ${START_TIMEOUT}s waiting for readiness." >&2
    if [[ "$STREAM_LOGS" == false ]]; then
      echo "--- last 40 lines of docker logs ${SGLANG_CONTAINER} ---" >&2
      docker logs --tail 40 "$SGLANG_CONTAINER" >&2 || true
    fi
    exit 1
  fi

  if [[ "$STREAM_LOGS" == false ]]; then
    ELAPSED_INT="$(awk -v n="$NOW_TS" -v s="$START_TS" 'BEGIN { printf "%d", n - s }')"
    if (( ELAPSED_INT >= LAST_HEARTBEAT + 10 )); then
      LAST_HEARTBEAT="$ELAPSED_INT"
      LAST_LINE="$(docker logs --tail 1 "$SGLANG_CONTAINER" 2>&1 | tr '\r\n' ' ' | cut -c1-120 || true)"
      echo "[${ELAPSED_INT}s] booting... ${LAST_LINE}"
    fi
  fi

  sleep 0.5
done

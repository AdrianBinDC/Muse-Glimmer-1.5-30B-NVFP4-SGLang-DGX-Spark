#!/usr/bin/env bash
# SGLang Docker adapter for Muse-Glimmer-1.5-30B-NVFP4 on DGX Spark.
set -euo pipefail

ACTION="${1:-start}"
SGLANG_CONTAINER="${SGLANG_CONTAINER:-sglang_muse_glimmer_15_30b}"

die()  { echo "[error] $*" >&2; exit 1; }
warn() { echo "[warn] $*" >&2; }
info() { echo "[info] $*"; }

stop_server() {
  if docker ps -a --format '{{.Names}}' 2>/dev/null | grep -qx "$SGLANG_CONTAINER"; then
    docker rm -f "$SGLANG_CONTAINER" >/dev/null
    echo "Stopped container ${SGLANG_CONTAINER}."
    return 0
  fi
  echo "SGLang container ${SGLANG_CONTAINER} is not running."
}

status_server() {
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "$SGLANG_CONTAINER"; then
    echo "SGLang container ${SGLANG_CONTAINER} running"
    return 0
  fi
  echo "SGLang container ${SGLANG_CONTAINER} not running"
  return 1
}

if [[ "$ACTION" == "stop" ]]; then
  stop_server
  exit 0
elif [[ "$ACTION" == "status" ]]; then
  status_server
  exit $?
fi

HF_CACHE="${HF_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}}"
SGLANG_CACHE="${SGLANG_CACHE_DIR:-$HOME/.cache/sglang}"

resolve_container_model_path() {
  local raw="$1"
  if [[ "$raw" == "${HF_CACHE}"/* ]]; then
    printf '%s\n' "/root/.cache/huggingface/${raw#${HF_CACHE}/}"
    return 0
  fi
  if [[ "$raw" != /* && "$raw" == */* ]]; then
    local slug="models--${raw//\//--}"
    if [[ -d "${HF_CACHE}/hub/${slug}/snapshots" ]]; then
      local snap
      snap="$(ls -1dt "${HF_CACHE}/hub/${slug}/snapshots"/* 2>/dev/null | head -n 1 || true)"
      if [[ -n "$snap" ]]; then
        printf '%s\n' "/root/.cache/huggingface/${snap#${HF_CACHE}/}"
        return 0
      fi
    fi
  fi
  printf '%s\n' "$raw"
}

if ! docker image inspect "$SGLANG_IMAGE" >/dev/null 2>&1; then
  if [[ "$ACTION" == "dry-run" ]]; then
    warn "Docker image $SGLANG_IMAGE not present locally (would run: docker pull $SGLANG_IMAGE)."
  else
    info "Pulling Docker image $SGLANG_IMAGE ..."
    docker pull "$SGLANG_IMAGE"
  fi
fi

CONTAINER_MODEL_PATH="$(resolve_container_model_path "${MODEL_FILE:-$HF_REPO}")"
if [[ "${MODEL_FILE:-}" == /* && ! -e "$MODEL_FILE" ]]; then
  [[ "$ACTION" == "dry-run" ]] && warn "Model path not found locally yet: $MODEL_FILE" || die "Missing model path: $MODEL_FILE"
fi

SERVER_ARGS=(
  python3 -m sglang.launch_server
  --model-path "$CONTAINER_MODEL_PATH"
  --served-model-name "$SERVED_NAME"
  --tp-size "${SGLANG_TP_SIZE:-1}"
  --host "$HOST"
  --port "$PORT"
  --context-length "$CTX_SIZE"
  --max-running-requests "$PARALLEL"
  --mem-fraction-static "$SGLANG_MEM_FRACTION"
)

if [[ -n "${SGLANG_KV_DTYPE:-}" && "${SGLANG_KV_DTYPE}" != "auto" ]]; then
  SERVER_ARGS+=(--kv-cache-dtype "$SGLANG_KV_DTYPE")
fi

if [[ -n "${SGLANG_REASONING_PARSER:-}" && "${SGLANG_REASONING_PARSER}" != "none" ]]; then
  SERVER_ARGS+=(--reasoning-parser "$SGLANG_REASONING_PARSER")
fi

if [[ -n "${SGLANG_TOOL_CALL_PARSER:-}" && "${SGLANG_TOOL_CALL_PARSER}" != "none" ]]; then
  SERVER_ARGS+=(--tool-call-parser "$SGLANG_TOOL_CALL_PARSER")
fi

if [[ -n "${SGLANG_SWA_FULL_TOKENS_RATIO:-}" ]]; then
  SERVER_ARGS+=(--swa-full-tokens-ratio "$SGLANG_SWA_FULL_TOKENS_RATIO")
fi

if [[ "${SGLANG_DISABLE_RADIX_CACHE:-false}" == "true" ]]; then
  SERVER_ARGS+=(--disable-radix-cache)
fi

if [[ -n "${SGLANG_SPEC_ALGORITHM:-}" && "${SGLANG_SPEC_ALGORITHM}" != "none" && "${SGLANG_SPEC_ALGORITHM}" != "off" ]]; then
  CONTAINER_DRAFT_PATH="$(resolve_container_model_path "${SGLANG_DRAFT_MODEL:-meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant}")"
  SERVER_ARGS+=(
    --speculative-algorithm "$SGLANG_SPEC_ALGORITHM"
    --speculative-draft-model-path "$CONTAINER_DRAFT_PATH"
  )
  if [[ -n "${SGLANG_DRAFT_QUANT:-}" && "${SGLANG_DRAFT_QUANT}" != "auto" ]]; then
    SERVER_ARGS+=(--speculative-draft-model-quantization "$SGLANG_DRAFT_QUANT")
  fi
  if [[ -n "${SGLANG_DRAFT_KV_DTYPE:-}" && "${SGLANG_DRAFT_KV_DTYPE}" != "auto" ]]; then
    SERVER_ARGS+=(--speculative-draft-kv-cache-dtype "$SGLANG_DRAFT_KV_DTYPE")
  fi
  if [[ -n "${SGLANG_SPEC_NUM_DRAFT_TOKENS:-}" ]]; then
    SERVER_ARGS+=(--speculative-num-draft-tokens "$SGLANG_SPEC_NUM_DRAFT_TOKENS")
  fi
fi

if [[ -n "${SGLANG_ATTENTION_BACKEND:-}" ]]; then
  SERVER_ARGS+=(--attention-backend "$SGLANG_ATTENTION_BACKEND")
fi

if [[ -n "${SGLANG_CHUNKED_PREFILL_SIZE:-}" ]]; then
  SERVER_ARGS+=(--chunked-prefill-size "$SGLANG_CHUNKED_PREFILL_SIZE")
fi

if [[ -n "${SGLANG_MAX_PREFILL_TOKENS:-}" ]]; then
  SERVER_ARGS+=(--max-prefill-tokens "$SGLANG_MAX_PREFILL_TOKENS")
fi

if [[ -n "${SGLANG_SCHEDULE_POLICY:-}" ]]; then
  SERVER_ARGS+=(--schedule-policy "$SGLANG_SCHEDULE_POLICY")
fi

if [[ -n "${SGLANG_CUDA_GRAPH_MAX_BS:-}" ]]; then
  SERVER_ARGS+=(--cuda-graph-max-bs "$SGLANG_CUDA_GRAPH_MAX_BS")
fi

if [[ "${SGLANG_DISABLE_CUDA_GRAPH:-false}" == "true" ]]; then
  SERVER_ARGS+=(--disable-cuda-graph)
fi

if [[ "${SGLANG_ENABLE_TORCH_COMPILE:-false}" == "true" ]]; then
  SERVER_ARGS+=(--enable-torch-compile)
fi

if [[ -n "${SGLANG_EXTRA_ARGS:-}" ]]; then
  read -r -a EXTRA_ARR <<< "$SGLANG_EXTRA_ARGS"
  SERVER_ARGS+=("${EXTRA_ARR[@]}")
fi

CMD=(
  docker run -d
  --name "$SGLANG_CONTAINER"
  --gpus all
  --ipc=host
  --network=host
  --shm-size=16g
  --ulimit memlock=-1
  --cap-add IPC_LOCK
  -e TRANSFORMERS_VERBOSITY=error
  -e HF_HOME=/root/.cache/huggingface
  -e HF_HUB_DISABLE_XET=1
)
[[ -n "${HF_TOKEN:-}" ]] && CMD+=(-e HF_TOKEN)
[[ -n "${HUGGING_FACE_HUB_TOKEN:-}" ]] && CMD+=(-e HUGGING_FACE_HUB_TOKEN)
CMD+=(
  -v "${HF_CACHE}:/root/.cache/huggingface"
  -v "${SGLANG_CACHE}:/root/.cache/sglang"
  -v /tmp:/tmp
)
[[ -e /dev/infiniband ]] && CMD+=(--device /dev/infiniband)
CMD+=("$SGLANG_IMAGE" "${SERVER_ARGS[@]}")

if [[ "$ACTION" == "dry-run" ]]; then
  echo "[dry-run] Would run:"
  i=0
  n=${#CMD[@]}
  while [[ $i -lt $n ]]; do
    a="${CMD[$i]}"
    nxt="${CMD[$((i+1))]:-}"
    if [[ $((i+1)) -lt $n && "$a" == -* && "$nxt" != -* ]]; then
      printf '  %q %q' "$a" "$nxt"
      i=$((i+2))
    else
      printf '  %q' "$a"
      i=$((i+1))
    fi
    if [[ $i -lt $n ]]; then
      printf ' \\\n'
    else
      printf '\n'
    fi
  done
  exit 0
fi

[[ "$ACTION" == "start" ]] || die "Unknown action: $ACTION (expected start|stop|status|dry-run)"

mkdir -p "$HF_CACHE" "$SGLANG_CACHE"
stop_server >/dev/null 2>&1 || true
"${CMD[@]}" >/dev/null
echo "Started detached SGLang container ${SGLANG_CONTAINER} (image: ${SGLANG_IMAGE})."

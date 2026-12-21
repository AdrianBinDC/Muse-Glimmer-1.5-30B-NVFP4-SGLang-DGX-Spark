#!/usr/bin/env bash
# Pre-download target and DFlash-2 draft checkpoints into ~/.cache/huggingface/hub.
# Already-cached files are reused automatically by the Hugging Face cache (no re-download).
# Usage: ./tools/download.sh [--no-draft]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$REPO_ROOT/recipe.env" ]]; then
  # shellcheck disable=SC1091
  source "$REPO_ROOT/recipe.env"
fi

NO_DRAFT=false
for arg in "$@"; do
  case "$arg" in
    --no-draft) NO_DRAFT=true ;;
    -h|--help)
      echo "Usage: ./tools/download.sh [--no-draft]"
      exit 0
      ;;
    *) echo "[error] Unknown argument: $arg (expected --no-draft)" >&2; exit 1 ;;
  esac
done

if command -v hf >/dev/null 2>&1; then
  DL_CMD=(hf download)
elif command -v huggingface-cli >/dev/null 2>&1; then
  DL_CMD=(huggingface-cli download)
else
  echo "[error] Neither 'hf' nor 'huggingface-cli' found. Install with: uv tool install --upgrade huggingface_hub" >&2
  exit 1
fi

echo "Using Hugging Face cache: ${HF_HOME:-$HOME/.cache/huggingface}/hub (existing files are reused automatically)"
echo "Downloading target model: ${HF_REPO}"
"${DL_CMD[@]}" "$HF_REPO"

if [[ "$NO_DRAFT" == false && -n "${SGLANG_DRAFT_MODEL:-}" && "${SGLANG_SPEC_ALGORITHM:-}" != "none" ]]; then
  echo "Downloading DFlash-2 drafter: ${SGLANG_DRAFT_MODEL}"
  "${DL_CMD[@]}" "$SGLANG_DRAFT_MODEL"
fi

#!/usr/bin/env bash
# Stop the SGLang container managed by this repo.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO_ROOT

if [[ -f "$REPO_ROOT/recipe.env" ]]; then
  # shellcheck disable=SC1091
  source "$REPO_ROOT/recipe.env"
fi
export SGLANG_CONTAINER="${SGLANG_CONTAINER:-sglang_muse_glimmer_15_30b}"

"$REPO_ROOT/engines/sglang.sh" stop

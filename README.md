# Muse Glimmer 1.5 30B NVFP4 on [NVIDIA DGX Spark](https://www.nvidia.com/en-us/data-center/dgx-spark/) ([SGLang](https://github.com/sgl-project/sglang) + DFlash-2)

A self-contained, single-command [SGLang](https://github.com/sgl-project/sglang) launch recipe for running
[`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
with its DFlash-2 speculative drafter
([`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant))
on a single **[NVIDIA DGX Spark](https://www.nvidia.com/en-us/data-center/dgx-spark/)** (GB10, `sm_121`, 121.6 GiB unified memory, arm64).

> Unofficial community recipe. Not affiliated with [Meta](https://www.meta.com/), [NVIDIA](https://www.nvidia.com/), or the [SGLang](https://github.com/sgl-project/sglang) project.
> This repository contains no model weights — it pins the tested container image, checkpoint revisions,
> and tuned launch parameters.

## Headline Results

| Metric | Tuned Default (`./start.sh`) |
|---|---|
| Peak multi-stream coding (`C=8`) | **300.0 tok/s** aggregate (**45.1 tok/s** per-stream median, `0` errors) |
| Single-stream coding (`C=1`) | **49.7 tok/s** (**50.8 tok/s** per-stream median, **243 ms** TTFT) |
| Long-context prefill (~22.7K tokens) | **1,478.2 tok/s** single-shot e2e (**+39%** vs default `marlin`; needle retrieval **PASS**) |
| Context & KV pool | **1M** (`1048576`) per-request context, **717,820-token** full KV pool (`bf16`) |
| Idle CPU usage | **~1.9%** (`--sleep-on-idle`, down from ~101% pinning one core) |
| Warm boot | **112.3 s** (CUDA graphs captured) |
| Min free unified RAM under load | **21.1 GiB** (`MemAvailable` during full `C=1..8` + 22.7K prefill) |

> Prefill: single-shot end-to-end jumped from `1,066.8` to **`1,478.2 tok/s`** (`prompt_tokens / TTFT`, cutting 22.7K prefill from `21.3 s` to `15.3 s`); per-chunk server throughput ramped `391 → 1,635 → 2,241 tok/s` as the first chunk ran cold after the decode sweep.

## Verified Concurrency Scaling (`C=1` → `C=8`)

Measured against the shipped default recipe (`DFLASH`, `draft_tokens=8`, `bf16` KV cache, [`flashinfer`](https://github.com/flashinfer-ai/flashinfer) attention,
`--fp4-gemm-backend flashinfer_cutlass --sleep-on-idle`, `CTX_SIZE=1048576`, `PARALLEL=8`, `SGLANG_MEM_FRACTION=0.70`) on coding prompts with 512 output tokens per request,
`reasoning_effort="low"`, and `temperature=0.0`:

| Concurrency | Aggregate Out (tok/s) | Per-Stream Median (tok/s) | TTFT Median (ms) | Wall Time (s) | Errors | Min Free RAM (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| `C=1` | **49.7** | 50.8 | 243 | 10.3 | 0 | 24.1 |
| `C=2` | **79.9** | 50.0 | 247 | 12.8 | 0 | 24.1 |
| `C=4` | **164.4** | 45.4 | 258 | 12.5 | 0 | 24.1 |
| `C=8` | **300.0** | 45.1 | 284 | 13.7 | 0 | 24.1 |

```mermaid
xychart-beta
  title "Muse Glimmer 1.5 30B NVFP4 Aggregate Coding Throughput (tok/s)"
  x-axis ["C=1", "C=2", "C=4", "C=8"]
  y-axis "Aggregate Output (tok/s)" 0 --> 350
  bar [49.7, 79.9, 164.4, 300.0]
```

**Why these defaults:** On [DGX Spark](https://www.nvidia.com/en-us/data-center/dgx-spark/)'s 272 GB/s unified memory, reducing DFlash-2 draft tokens from `16` to `8`
and unlocking the full `1M` context (`CTX_SIZE=1048576`, default SWA split) cut wasted verification work under batched concurrency
(draft tokens `6` regressed C1 coding and C8 throughput vs `8`), while `bf16` KV cache and the default
[`flashinfer`](https://github.com/flashinfer-ai/flashinfer) attention backend outperformed both [`triton`](https://github.com/openai/triton) and `fp8_e4m3` KV on GB10 (`sm_121`).
Logic, tool-calling, and 22.7K-token needle retrieval all passed with `0` concurrency errors.

> **Important discovery (`--fp4-gemm-backend`):** Even though SGLang's help text states `auto` selects `flashinfer_cutlass` on SM120,
> **for Muse Glimmer specifically** it logs `Use marlin as FP4 GEMM runner backend on SM120 for Muse Glimmer` and silently falls back to `marlin`.
> Explicitly passing `--fp4-gemm-backend flashinfer_cutlass` enables FlashInfer's CUTLASS backend with autotuning, delivering **+39% faster end-to-end 22.7K prefill**
> (`1,066.8 → 1,478.2 tok/s`) and **~28K more KV pool tokens** with negligible impact on per-stream decode speed.
> Adding `--sleep-on-idle` also fixes the SGLang idle loop pinning a CPU core at **~101%** (dropping idle container CPU to **~1.9%**).

## Pinned Hardware, Software & Checkpoints

| Component | Tested Value |
|---|---|
| Hardware | [NVIDIA DGX Spark](https://www.nvidia.com/en-us/data-center/dgx-spark/) — GB10 (`sm_121`, 121.6 GiB unified memory, arm64) |
| [Docker](https://www.docker.com/) image | [`lmsysorg/sglang:dev-cu13-muse-glimmer-15`](https://hub.docker.com/r/lmsysorg/sglang) (`sha256:b3bf08e765265b5e5e49a33d1f04e3d335a04dc5b46076f66043c7ab0383e587`) |
| Target model | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) (rev `10be8b0a`, ~19.8 GB loaded) |
| Draft model | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) (rev `29586efd`, ~2.3 GB loaded) |
| Full KV pool (`bf16`, `0.70`) | `717,820` tokens (`8.90 GB` K+V) |
| SWA-2048 KV pool (`bf16`, `0.70`) | `574,256` tokens (`21.36 GB` K+V) |
| Draft KV pool (`bf16`, `0.70`) | `717,820` tokens (`13.70 GB` K+V) |

## Quickstart

```bash
# 1. Optional: pre-download target + DFlash-2 draft weights into ~/.cache/huggingface/hub
#    (Skip if already cached — ./start.sh reuses existing HF & Docker caches automatically)
./tools/download.sh

# 2. Launch detached (streams live startup logs until ready; Ctrl+C detaches without stopping)
./start.sh

# 3. Verify models, coding completion, and Muse tool-calling (stdlib python3 + curl)
./smoke.sh

# 4. Stop and remove the container
./stop.sh
```

> **Existing caches are reused automatically:** `./start.sh` checks your local [Docker](https://www.docker.com/) image store and
> `~/.cache/huggingface/hub` snapshots before launch. If the image and checkpoints are already installed,
> nothing is re-downloaded or re-pulled. On a fresh Spark, missing components are fetched automatically.

### Detached Workflow

The container always starts with `docker run -d`. On interactive terminals, `./start.sh` streams live startup
logs until `/health` passes and then returns you to your prompt. Pressing **`Ctrl+C`** during startup or
`./start.sh --follow` only detaches your terminal — the server keeps running in the background.

```bash
./start.sh --quiet            # Suppress live startup logs (shows periodic 10s heartbeat instead)
./start.sh --no-wait          # Return immediately after launching the container
./start.sh --follow           # Stream startup logs and keep tailing after ready (Ctrl+C detaches)
./start.sh --status           # Check whether the container is running
docker logs -f sglang_muse_glimmer_15_30b
./stop.sh                     # Stop and remove the container
```

### Example API Request

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
    "reasoning_effort": "low",
    "temperature": 0.0,
    "max_tokens": 512,
    "messages": [{"role": "user", "content": "Implement an O(1) LRU cache in Python with type hints."}]
  }'
```

## Profiles, CLI Flags & `recipe.env`

All defaults live in [`recipe.env`](recipe.env) and support environment or CLI overrides:

| Profile | `--context-length` | `--max-running-requests` | `--mem-fraction-static` | Notes |
|---|---:|---:|---:|---|
| *(default `recipe.env`)* | `1048576` | `8` | `0.70` | Tuned 1M-context multi-stream coding default |
| `balanced` | `524288` | `8` | `0.70` | 512K context cap |
| `fast` | `131072` | `8` | `0.65` | Lower RAM footprint for shared hosts |
| `long` | `1048576` | `2` | `0.78` | 1M context with larger KV slice (`--swa-full-tokens-ratio 0.25`) |

```bash
./start.sh --dry-run                                        # Preview exact docker command
./start.sh --profile fast                                   # 128K context, C=8, 0.65 fraction
./start.sh --profile long                                   # 1M context, C=2, 0.78 fraction
./start.sh --spec off                                       # Disable DFlash-2 speculative decoding
./start.sh --draft-tokens 12 --mem-fraction 0.72 --port 8080
```

### Unified-Memory Guardrails

[NVIDIA DGX Spark](https://www.nvidia.com/en-us/data-center/dgx-spark/) shares **121.6 GiB** across CPU OS, GPU weights, KV cache, and CUDA graph buffers (and the container runs
with `--ulimit memlock=-1`). Before starting, `./start.sh` checks `free -b` and refuses to launch if:

- `MemAvailable < MIN_FREE_GIB` (default `24 GiB`), or
- estimated headroom outside the static slice is `< 10 GiB`.

It also checks for port conflicts and warns about other running inference containers. Pass `--force` only if you
intentionally want to bypass the memory guard.

## Prompting & Client Notes

- **Reasoning control:** Reasoning is always enabled on Muse Glimmer 1.5; pass `"reasoning_effort": "low" | "medium" | "high" | "xhigh"` per request.
- **Parsers:** Both `--reasoning-parser muse` and `--tool-call-parser muse` are enabled by default in `recipe.env`.
- **Gated checkpoints:** If [Hugging Face](https://huggingface.co/) requires authentication on a fresh machine, export `HF_TOKEN` before running `./tools/download.sh` or `./start.sh` (forwarded automatically into the container).

## License

Apache-2.0 — see [`LICENSE`](LICENSE). Model checkpoints are governed by [Meta's model license](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) and usage policy.

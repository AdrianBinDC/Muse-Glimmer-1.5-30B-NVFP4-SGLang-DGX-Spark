#!/usr/bin/env bash
# Zero-dependency smoke check (python3 stdlib + curl) against the running SGLang server.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$REPO_ROOT/recipe.env" ]]; then
  # shellcheck disable=SC1091
  source "$REPO_ROOT/recipe.env"
fi

URL="${URL:-http://127.0.0.1:${PORT:-8000}}"
MODEL="${SERVED:-${SERVED_NAME:-meta-models/Muse-Glimmer-1.5-30B-NVFP4}}"

echo "== models ($URL/v1/models)"
curl -sf "$URL/v1/models" | python3 -c 'import json,sys; print([m["id"] for m in json.load(sys.stdin)["data"]])'

echo "== chat (reasoning_effort: low)"
python3 - "$URL" "$MODEL" <<'EOF'
import json, sys, time, urllib.request
url, m = sys.argv[1], sys.argv[2]
body = {
    "model": m,
    "max_tokens": 1024,
    "temperature": 0.0,
    "reasoning_effort": "low",
    "messages": [{"role": "user", "content": "Write a Python function `nth_prime(n)` that returns the n-th prime number (1-indexed), then explain it in one sentence."}],
}
req = urllib.request.Request(
    url + "/v1/chat/completions",
    json.dumps(body).encode(),
    {"Content-Type": "application/json"},
)
t0 = time.monotonic()
r = json.load(urllib.request.urlopen(req, timeout=120))
dt = time.monotonic() - t0
msg = r["choices"][0]["message"]
u = r.get("usage") or {}
reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
print("reasoning chars:", len(reasoning))
print("answer:", (msg.get("content") or "")[:300].replace("\n", " "))
ct = u.get("completion_tokens", 0)
print(f"completion tokens: {ct} in {dt:.2f}s = {ct/dt if dt > 0 else 0:.1f} tok/s (incl. prefill)")
EOF

echo "== tool call"
python3 - "$URL" "$MODEL" <<'EOF'
import json, sys, urllib.request
url, m = sys.argv[1], sys.argv[2]
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]
body = {
    "model": m,
    "max_tokens": 512,
    "temperature": 0.0,
    "reasoning_effort": "low",
    "tools": tools,
    "tool_choice": "auto",
    "messages": [{"role": "user", "content": "What's the weather in Atlanta right now?"}],
}
req = urllib.request.Request(
    url + "/v1/chat/completions",
    json.dumps(body).encode(),
    {"Content-Type": "application/json"},
)
r = json.load(urllib.request.urlopen(req, timeout=120))
tc = r["choices"][0]["message"].get("tool_calls")
print("tool_calls:", json.dumps(tc)[:400])
assert tc and tc[0]["function"]["name"] == "get_weather", f"Unexpected tool_calls: {tc}"
EOF

echo "smoke check passed."

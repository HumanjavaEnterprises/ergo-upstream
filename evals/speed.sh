#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# speed.sh TAG MODEL.gguf "PINS:CACHE:SHARE ...": decode speed of each placement on the same 3 prompts, one server per row.
# PINS: layers whose routed experts stay on the card, such as 1-8 or 1-4,33-36; the rest are in RAM. With TS=1,1 (two cards)
#   each pinned layer stays on the card that runs it. PINS=release2 is the first two-card placement (1-15 and 16-30).
# Needs LLAMA_BIN (llama.cpp/build/bin) and LOGS (a folder). Needs the CPU to itself.
set -u; E=$(cd "$(dirname "$0")" && pwd); TAG=$1 M=$2; L=${LOGS:?set LOGS}; BIN=${LLAMA_BIN:?set LLAMA_BIN}; PORT=${PORT:-18927}
mkdir -p "$E/results" "$L"; X='ffn_(up|down)_exps'
for cfg in $3; do
  IFS=: read -r PINS CACHE SHARE <<< "$cfg"; log="$L/$TAG.speed-$PINS-$CACHE-$SHARE.log"
  if [[ $PINS == release2 ]]; then
    PL=(-ot "blk\\.([1-9]|1[0-5])\\.$X=CUDA0" -ot "blk\\.(1[6-9]|2[0-9]|30)\\.$X=CUDA1" -ot "blk\\..*\\.$X=CPU")
  else
    CPU=$(python3 -c '
import sys; on = set()
for r in sys.argv[1].split(","): a, _, b = r.partition("-"); on |= set(range(int(a), int(b or a) + 1))
print("|".join(str(i) for i in range(1, 64) if i not in on))' "$PINS")
    PL=(-ot "blk\\.($CPU)\\.$X=CPU")
  fi
  ( "$BIN/llama-server" -m "$M" -ngl 999 "${PL[@]}" ${TS:+-ts "$TS"} --moe-cache-mib "$CACHE" --moe-cache-cpu-share "$SHARE" \
      -fa on -t 16 -ub 2048 -lm none -c 8192 -np 1 --jinja --cache-ram 0 --host 127.0.0.1 --port "$PORT" > "$log" 2>&1 &
    P=$!; trap 'kill -TERM $P 2>/dev/null; wait $P 2>/dev/null' EXIT
    until curl -sf "127.0.0.1:$PORT/health" >/dev/null; do kill -0 $P 2>/dev/null || exit 1; sleep 5; done
    python3 - "$PORT" "$cfg" "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader ${CUDA_VISIBLE_DEVICES:+-i "$CUDA_VISIBLE_DEVICES"} | paste -sd+)" <<'PY'
import json, sys, urllib.request
def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=1800))
n = ms = 0
for q in ("Explain how a bicycle stays upright.", "Write a Python class for an LRU cache, with tests.", "Summarise the causes of the First World War."):
    p = post("/apply-template", {"messages": [{"role": "user", "content": q}], "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
    for warm in (1, 0):   # the first run fills the cache, the second is measured
        t = post("/completion", {"prompt": p, "n_predict": 256, "temperature": 0, "cache_prompt": False})["timings"]
    n += t["predicted_n"]; ms += t["predicted_ms"]
print(f"pins:cache:share {sys.argv[2]}  {n/(ms/1000):.2f} tok/s  ({n} tokens)  VRAM {sys.argv[3]}", flush=True)
PY
  ) || echo "pins:cache:share $cfg FAILED: $(tail -1 "$log" | cut -c1-160)"
done | tee "$E/results/$TAG.speed.txt"

#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# gate.sh TAG MODEL.gguf: perplexity + GSM8K 250 + MMLU 500 + refusal spot check (20), on one 96 GB card.
# Run under a lease:  gpuhost run --vram 90000 --ram 215000 -- evals/gate.sh base /path/Ergo-...-00001-of-0000N.gguf
# PLACE=static (default): experts of layers 1-15 pinned on the card, the rest in RAM.
# PLACE=hybrid: experts of layers 1-PIN pinned, the rest in RAM with an LRU cache on the card (--moe-cache-mib).
# PLACE=twocard: two 96 GB cards: experts of layers 1-15 on CUDA0, 16-30 on CUDA1, the rest in RAM, plus the cache
#   (CACHE default 16000). Lease with --cards 2.
# PLACE=cache: every routed expert in RAM + cache (needs ~250 GB of RAM: too tight on a 256 GB box).
# PLACE=pins: experts of the layers in PINS (such as 1-8,33-40) stay on the card that runs them, the rest in RAM, plus the
#   cache. Two cards: TS=1,1 and a lease with --cards 2.
# CACHE_RAM: llama-server prompt-cache MiB in host RAM (default 0: its 8 GiB default overflows a 256 GB box here).
# EXTRA_ARGS: extra llama.cpp flags for every run, e.g. EXTRA_ARGS='--moe-cache-cpu-share 0.7'.
set -u
E=$(cd "$(dirname "$0")" && pwd); TAG=$1; M=$2
BIN=${LLAMA_BIN:?set LLAMA_BIN to llama.cpp/build/bin}; PORT=${PORT:-18927}
case "${PLACE:-static}" in
  cache)  PL=(-ot '_exps=CPU' --moe-cache-mib "${CACHE:-60000}") ;;
  static) PL=(-ot 'blk\.(1[6-9]|[2-6][0-9])\.ffn_(up|down)_exps=CPU') ;;
  twocard) X='ffn_(up|down)_exps'
          PL=(-ot "blk\\.([1-9]|1[0-5])\\.$X=CUDA0" -ot "blk\\.(1[6-9]|2[0-9]|30)\\.$X=CUDA1" -ot "blk\\..*\\.$X=CPU"
              -ts 1,1 --moe-cache-mib "${CACHE:-16000}") ;;
  hybrid) PL=(-ot "blk\.($(seq -s'|' $((${PIN:-11} + 1)) 63))\.ffn_(up|down)_exps=CPU" --moe-cache-mib "${CACHE:-12000}") ;;
  pins)   CPU=$(python3 -c '
import sys; on = set()
for r in sys.argv[1].split(","): a, _, b = r.partition("-"); on |= set(range(int(a), int(b or a) + 1))
print("|".join(str(i) for i in range(1, 64) if i not in on))' "${PINS:?set PINS}")
          PL=(-ot "blk\\.($CPU)\\.ffn_(up|down)_exps=CPU" ${TS:+-ts "$TS"} --moe-cache-mib "${CACHE:?set CACHE}") ;;
esac
read -ra XA <<< "${EXTRA_ARGS:-}"
COMMON=(-m "$M" -ngl 999 "${PL[@]}" -fa on -t "${THREADS:-16}" -ub 2048 -lm none "${XA[@]}")
[[ -s $E/mmlu-500.json ]] || python3 "$E/fetch_data.py"
mkdir -p "$E/results"
"$BIN/llama-perplexity" "${COMMON[@]}" -f "$E/wikitext-2-test.txt" -c 512 --chunks 150 -b 2048 > "$E/$TAG.ppl.log" 2>&1
grep -E "Final estimate" "$E/$TAG.ppl.log" | sed -E "s/^.*Final estimate: /$TAG: /" | tee -a "$E/results/perplexity.txt"
"$BIN/llama-server" "${COMMON[@]}" -c 8192 -np 1 --jinja --cache-ram "${CACHE_RAM:-0}" --host 127.0.0.1 --port "$PORT" > "$E/$TAG.server.log" 2>&1 &
P=$!; trap 'kill -TERM $P 2>/dev/null; wait $P 2>/dev/null' EXIT
for i in $(seq 720); do curl -sf "127.0.0.1:$PORT/health" >/dev/null && break; kill -0 $P || { echo "server died"; exit 1; }; sleep 5; done
python3 "$E/refusal.py" "$PORT" "$TAG"
python3 "$E/evals.py" "$PORT" "$TAG" && mv "$E/$TAG.jsonl" "$E/$TAG.result.json" "$E/results/"
# decode speed, token-weighted over every eval answer
python3 - "$E/$TAG.server.log" <<'PY' | tee "$E/results/$TAG.speed.txt"
import re, sys
n = t = 0
for line in open(sys.argv[1], errors="ignore"):
    m = re.search(r"eval time =\s*([\d.]+) ms /\s*(\d+) tokens", line)
    if m and "prompt" not in line: t += float(m.group(1)); n += int(m.group(2))
print(f"decode: {n} tokens in {t/1000:.0f} s = {n/(t/1000):.1f} tok/s (token-weighted)" if t else "no timings")
PY

#!/usr/bin/env bash
# run-imatrix.sh BOOT.gguf CALIB.txt OUT.imatrix.gguf — build step 7, two cards (run under `gpurun --cards 2 --ram <MiB>`,
# sized to the ~119 GiB of RAM experts plus headroom; the job is killed past its RAM grant).
# Default layer split puts blocks 0-31 on CUDA0 and 32-63 on CUDA1. Experts of blocks 1-16 and 33-48 stay on their
# card (~61 GiB each next to ~12 GiB of non-expert weights); the other 31 blocks' experts load into RAM (~119 GiB,
# --load-mode none: mmap with a full page cache read them from disk, 4x slower in the smoke test).
set -euo pipefail
M=$1 CAL=$2 OUT=$3
LLAMA=${LLAMA:?set LLAMA to a llama.cpp tree}
OT=${OT:-'blk\.(1[7-9]|2[0-9]|3[0-2]|49|5[0-9]|6[0-3])\.ffn_(up|down)_exps=CPU'}
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES segment=${GPURUN_SEGMENT:-1}"
# Resume (gpurun --segments: two-card grants are 4 h each, no renewal). The imatrix is written every 10 chunks; a
# later segment folds the saved one in with --in-file and skips the chunks it already covers.
RESUME=()
if [[ -s "$OUT" ]]; then
  K=$(GGUF_PY="$LLAMA/gguf-py" "${PY:-python3}" -c '
import os, sys; sys.path.insert(0, os.environ["GGUF_PY"]); import gguf
r = gguf.GGUFReader(sys.argv[1]); f = r.fields["imatrix.chunk_count"]; print(int(f.parts[f.data[0]][0]))' "$OUT")
  cp "$OUT" "$OUT.prev"; RESUME=(--in-file "$OUT.prev" --chunk "$K"); echo "resume after $K chunks"
fi
exec "$LLAMA/build/bin/llama-imatrix" -m "$M" -f "$CAL" -o "$OUT" "${RESUME[@]}" --parse-special \
  -c 2048 -b 2048 -ub 2048 -ngl 999 -ts 1,1 -fa on -t 16 --load-mode none -ot "$OT" \
  --output-frequency 10 --save-frequency 50

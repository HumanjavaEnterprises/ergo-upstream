#!/usr/bin/env bash
# run_parity.sh MODEL_DIR GGUF TOL [ref_logits flags...] -> PASS/FAIL per prompt (CPU only, no GPU)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
VENV=${ERGO_VENV:?set ERGO_VENV to a venv with torch, transformers main, sentencepiece, gguf}
L=${LLAMA_CPP:?set LLAMA_CPP to a llama.cpp tree}
PY="$VENV/bin/python -I"
D=$1; G=$2; TOL=$3; shift 3
OUT=$(mktemp -d)
fail=0
prompts=(
  "Hello, my name is"
  "The quick brown fox jumps over the lazy dog while the build system compiles every backend for the target"
  "llama.cpp builds with CMake. To enable CUDA, pass the flag to cmake and make sure the toolkit is installed; then run the server, load a model in GGUF format, and send it a prompt. Quantized models trade a little quality for a lot of memory, and the CPU backend can run the experts of a mixture-of-experts model while the GPU holds attention and the dense layers."
)
for i in "${!prompts[@]}"; do
  CUDA_VISIBLE_DEVICES= "$L/build/bin/llama-debug" -m "$G" -p "${prompts[$i]}" --save-logits \
    --logits-output-dir "$OUT/p$i" -ngl 0 -c 1024 -ub 512 -b 512 > "$OUT/p$i.log" 2>&1 \
    || { echo "p$i llama-debug failed: $(tail -3 $OUT/p$i.log)"; fail=1; continue; }
  base=$(ls "$OUT/p$i"/llamacpp-*-tokens.bin); bin=${base%-tokens.bin}.bin
  n=$(( $(stat -c %s "$base") / 4 ))
  $PY "$HERE/ref_logits.py" "$D" "$base" "$OUT/p$i.ref.npy" "$@" > "$OUT/p$i.ref.log" 2>&1 \
    || { echo "p$i ref failed: $(tail -3 $OUT/p$i.ref.log)"; fail=1; continue; }
  printf "p%d (%3d tok): " "$i" "$n"
  $PY "$HERE/compare.py" "$OUT/p$i.ref.npy" "$bin" --tol "$TOL" || fail=1
done
rm -rf "$OUT"
exit $fail

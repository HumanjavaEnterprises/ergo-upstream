#!/usr/bin/env bash
# run-cpu-chain.sh — build steps 2-5 on the CPU, after the BF16 conversion: verify the conversion, check the type map,
# keep the non-expert BF16, write the uniform imatrix, make the bootstrap quant. Nothing is deleted.
#   PY=<venv python> LLAMA=<llama.cpp tree> W=<work dir> run-cpu-chain.sh [CONVERT_UNIT]
set -euo pipefail
: "${PY:?}" "${LLAMA:?}" "${W:?}"
HERE=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES= GGUF_PY="$LLAMA/gguf-py"
log() { echo "[$(date -Is)] $*"; }
if [[ -n "${1:-}" ]]; then
  while systemctl --user is-active --quiet "$1"; do sleep 120; done
fi
log "step 2: conversion result"
grep -q "Model successfully exported" "$W/logs/convert-bf16.log" || { log "conversion did not finish"; exit 2; }
n=$(ls "$W"/bf16/Ergo-BF16-*-of-00063.gguf | wc -l); [[ $n == 63 ]] || { log "shards $n != 63"; exit 2; }
FIRST="$W/bf16/Ergo-BF16-00001-of-00063.gguf"
log "step 4: type map coverage"
"$PY" "$HERE/tools/make-typemap.py" "$W/src-bf16/config.json" --check "$FIRST"   # exit 1 on any gap
"$PY" "$HERE/tools/make-typemap.py" "$W/src-bf16/config.json" > "$W/typemap.txt"
cmp "$W/typemap.txt" "$HERE/recipes/ergo-onecard-typemap.txt"   # committed recipe == regenerated
log "step 3: keep non-expert BF16"
[[ -f "$W/keep-bf16/model.safetensors.index.json" ]] || "$PY" "$HERE/tools/keep-nonexpert.py" "$W/src-bf16" "$W/keep-bf16"
log "step 5a: uniform imatrix"
"$PY" "$HERE/tools/make-uniform-imatrix.py" "$FIRST" "$W/uniform.imatrix.gguf"
log "step 5b: bootstrap quant"
mkdir -p "$W/boot"
"$LLAMA/build/bin/llama-quantize" --imatrix "$W/uniform.imatrix.gguf" \
  --tensor-type-file "$HERE/recipes/ergo-onecard-typemap.txt" \
  "$FIRST" "$W/boot/Ergo-boot-uniform.gguf" IQ2_XXS 32
log "done"; ls -la "$W/boot"

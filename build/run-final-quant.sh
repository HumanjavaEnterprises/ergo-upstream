#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Step 8: final base quant with the real imatrix, then split for HF. CPU only.
#   PY=<python with gguf-py deps> LLAMA=<llama.cpp tree> W=<work dir> run-final-quant.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
W="${W:?set W to the work dir}"; LLAMA="${LLAMA:?set LLAMA to a llama.cpp tree}"; PY="${PY:-python3}"
export CUDA_VISIBLE_DEVICES=
log() { echo "[$(date +%T)] $*"; }
FIRST="$W/bf16/Ergo-BF16-00001-of-00063.gguf"
IMAT="$W/imatrix/ergo.imatrix.gguf"
OUT="$W/base/Ergo-IQ2_XXS-onecard.gguf"
mkdir -p "$W/base" "$W/release/Ergo-upstream-GGUF"
sha256sum "$IMAT" | tee "$W/base/imatrix.sha256"
log "step 8a: quant"
"$LLAMA/build/bin/llama-quantize" --imatrix "$IMAT" \
  --tensor-type-file "$HERE/recipes/ergo-onecard-typemap.txt" \
  "$FIRST" "$OUT" IQ2_XXS 32
log "step 8b: split 45G"
"$LLAMA/build/bin/llama-gguf-split" --split --split-max-size 45G "$OUT" "$W/release/Ergo-upstream-GGUF/Ergo-IQ2_XXS-onecard"
# GGUFs converted before ggml-org/llama.cpp#33485 merged carry the old name; a no-op on newer conversions
log "step 8c: upstream tensor name"
GGUF_PY="$LLAMA/gguf-py" "$PY" "$HERE/tools/rename-tensors.py" ffn_post_norm_shexp ffn_post_shexp_norm \
  "$W"/release/Ergo-upstream-GGUF/Ergo-IQ2_XXS-onecard-*.gguf
log "done"; ls -la "$W/base" "$W/release/Ergo-upstream-GGUF"

# Build: Ergo BF16 → one-card GGUF

Takes [Amazon-FMR/Ergo-bf16](https://huggingface.co/Amazon-FMR/Ergo-bf16) to a 265 GiB GGUF that runs on one 96 GB
card + RAM. The same steps work for any Ergo checkpoint with the same shapes (a fine-tune, a merge).

CPU steps run with `CUDA_VISIBLE_DEVICES=`. Disk: 2.2 TB for the safetensors, 2.2 TB for the BF16 GGUF, ≈265 GB per
quant.

| step | tool | runs on |
|---|---|---|
| 1. download BF16 (rev `f47e685`) | `hf download Amazon-FMR/Ergo-bf16 --revision f47e685ec4b5095a0880e05cc514a4026859f9ed` | network |
| 2. convert → BF16 GGUF | `convert_hf_to_gguf.py --outtype bf16 --split-max-size 50G` | CPU |
| 3. keep the non-expert BF16 tensors (optional) | `tools/keep-nonexpert.py src-bf16 keep-bf16` (byte-verified, ≈51 GB) | CPU |
| 4. type map | `tools/make-typemap.py config.json --check BF16-00001-of-N.gguf` | CPU |
| 5. bootstrap quant | `tools/make-uniform-imatrix.py` → `llama-quantize --imatrix uniform` at the final map | CPU |
| 6. calibration text | `calibration/ergo-calibration.py` (763,853 tokens in Ergo's chat format) | CPU |
| 7. imatrix | `run-imatrix.sh BOOT CALIB OUT` (`llama-imatrix --parse-special -c 2048`) | 2 GPUs + RAM (as run; adjust `-ot` for one) |
| 8. final quant | `run-final-quant.sh` (`llama-quantize --imatrix … --tensor-type-file recipes/ergo-onecard-typemap.txt`, then `llama-gguf-split --split-max-size 45G`) | CPU |
| 9. smoke + evals | `smoke.sh`, then `../evals/gate.sh` | 1 GPU + RAM |

`run-cpu-chain.sh` runs steps 3-5 back to back once step 2 has finished.

## The type map (`recipes/ergo-onecard-typemap.txt`)
No reference quant exists to copy, so `make-typemap.py` writes the map from `config.json`:
- everything that isn't a routed expert is **Q8_0** (attention, shared expert, dense layer 0, embeddings, output),
  23.7 GiB;
- routers, per-expert output norms, norms and residual scales stay **F32**;
- routed experts: `up` IQ1_M, `down` IQ2_XXS, and layers 1-3 and 62-63 both IQ2_XXS. 241.8 GiB at 1.92 bpw.

Total 265.4 GiB. Other profiles: all IQ1_M = 244 GiB; all IQ2_XXS = 284 GiB (too tight for 256 GB of RAM). Change
it with `--up/--down/--boost/--boost-layers`. Every line is anchored (`^name$`): `--tensor-type-file` patterns are
regex searches, so an unanchored line can match more tensors than intended. `--check` proves the map covers every
2-D tensor of the real GGUF with no extra lines. `tests/test_typemap.py` checks that the committed recipe is exactly
what the tool writes for Ergo's shapes.

Q8_0 for every non-expert tensor also means those tensors don't depend on the imatrix, so an edit to them (attention,
shared expert) can be re-quantized on its own and spliced into this build.

## Bootstrap (step 5)
`llama-quantize` refuses IQ1/IQ2 without an imatrix, and a Q2_K bootstrap (≈330 GB) doesn't fit in RAM + one card.
`make-uniform-imatrix.py` writes a flat all-ones imatrix (the same as no weighting), so the bootstrap is made at the
final map and runs in the same placement. It only supplies activations for step 7. Don't ship it.

## Calibration (step 6)
The calibration set built for
[deepseek-v41-upstream](https://github.com/HumanjavaEnterprises/deepseek-v41-upstream/tree/main/build/calibration)
(md5 `e89e9a932b225f4f38cb57c9ef1fcef0`; sources, revisions and licenses in its `SOURCES.md`), re-rendered with Ergo's
turn format (`System` / `User` / `Assistant` labels, `<ctrl100>` turn end, `<ctrl1><ctrl2>` empty reasoning block).
`ergo-calibration.py` checks the input md5 and writes the same output every run (md5
`4cb1b4bb751a25726be3c91db6bfd67a`, 763,853 Ergo tokens). It stays clear of the wikitext, GSM8K, MMLU and MATH test
splits.

## imatrix (step 7)
`run-imatrix.sh` runs `llama-imatrix` on the bootstrap with `--parse-special -c 2048 -b 2048 -ub 2048`. With two
96 GB cards it splits the layers across both and leaves the remaining experts in RAM; activations don't depend on
placement, only speed does. It saves every 50 chunks and resumes from the last save if restarted.
Result: 372 chunks × 2048 tokens; all 256 experts hit in each of the 63 MoE layers (check the `counts` entries; any
zero is a problem for IQ1/IQ2 types).

## Final quant (step 8)
`run-final-quant.sh` quantizes with the real imatrix and the same map, then splits into 45 GB shards (few large files
upload and verify faster on Hugging Face than dozens of small ones). Judge success by the exit code and the
`quant size =` line, never by the shard count.

## Tensor rename for builds converted before #33485 merged
The PR renamed `ffn_post_norm_shexp` to `ffn_post_shexp_norm` in review. A GGUF converted with an earlier PR snapshot
won't load on upstream until it's renamed:
```bash
GGUF_PY=llama.cpp/gguf-py python3 tools/rename-tensors.py ffn_post_norm_shexp ffn_post_shexp_norm Ergo-*.gguf
```
Header bytes only (same-length names), so it takes seconds and leaves all tensor data untouched. Conversions made with
upstream llama.cpp from `ee467158` on already use the new name.

# ergo-upstream

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![llama.cpp](https://img.shields.io/badge/llama.cpp-%E2%89%A5%20ee467158-orange)](https://github.com/ggml-org/llama.cpp)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-GGUF%20weights-yellow)](https://huggingface.co/HumanjavaEnterprises/Ergo-upstream-GGUF)

**Amazon Ergo (1.1T parameters, 55B active) on one 96 GB card + RAM, on stock upstream llama.cpp.**

[Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo) is a 1.1T-parameter mixture-of-experts model: 64 layers,
256 routed experts per layer, 8 active per token, plus a shared expert. Amazon ships it in BF16 (2.2 TB) and MXFP4
(583 GiB). Neither fits on one GPU plus a workstation's RAM.

This repo builds a **265 GiB GGUF** from the BF16 release: routed experts at ≈1.9 bits per weight with an
importance matrix computed on this model, and everything else at Q8_0. It runs in upstream llama.cpp (Ergo support
landed in [#33485](https://github.com/ggml-org/llama.cpp/pull/33485)), so it works with the llama.cpp ecosystem and
needs no fork or third-party engine.

**Ready to run:** [HumanjavaEnterprises/Ergo-upstream-GGUF](https://huggingface.co/HumanjavaEnterprises/Ergo-upstream-GGUF)

## Where it fits

A solid build for a large single-GPU workstation: one 96 GB card plus 256 GB of RAM runs the full 1.1T model, with
nothing pruned and no experts dropped. It scales with the hardware:

| setup | how it runs |
|---|---|
| one 96 GB card + 256 GB RAM | non-expert weights and the routed experts of layers 1-15 on the card, the rest in RAM; ≈7 tok/s decode, ≈10.6 with the expert cache (measured) |
| more VRAM (a second card, or a larger one) | more expert layers move onto the GPU, about 3.8 GiB per layer, and decode speeds up as less is read from RAM |
| enough VRAM for everything (≈270 GB+) | the whole model on the GPU |
| 600 GB+ of VRAM | Amazon's own MXFP4 release ([Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo), 583 GiB) or [ggml-org/Ergo-GGUF](https://huggingface.co/ggml-org/Ergo-GGUF) give higher precision |

Placement is one `-ot` pattern (below): the first layer number sets how many layers' experts stay on the GPU.

## Run it

Needs upstream llama.cpp `ee467158` (2026-12-02) or newer.

**One 96 GB card + ≈200 GB of free RAM:**
```bash
hf download HumanjavaEnterprises/Ergo-upstream-GGUF --local-dir ergo/
cd ergo && sha256sum -c SHA256SUMS
llama-server -m Ergo-IQ2_XXS-onecard-00001-of-00007.gguf \
  -c 32768 -np 1 -ngl 999 -t 16 -ub 2048 -fa on --jinja \
  -ot 'blk\.(1[6-9]|[2-6][0-9])\.ffn_(up|down)_exps=CPU' -lm none \
  --chat-template-kwargs '{"enable_thinking":false}'
```
≈7 tok/s decode on one RTX PRO 6000 Blackwell Max-Q (96 GB) + a 16-core Xeon w5-3525 with 256 GB of DDR5: 7.4 tok/s token-weighted over the eval runs (8k context, reasoning off), 6-7 tok/s on short chats. The `-ot` line keeps the routed experts of layers 1-15 on the card (≈88 GB of VRAM in use) and the rest in RAM (≈180 GB). On a card with less free VRAM, raise the first layer number in the pattern.

**Faster: expert cache (≈10.6 tok/s, same weights).** Keep the routed experts of layers 1-8 on the card and turn the
VRAM that frees up into a cache of the most-used experts from the other layers (llama.cpp's `--moe-cache-mib`):
```bash
llama-server -m Ergo-IQ2_XXS-onecard-00001-of-00007.gguf \
  -c 32768 -np 1 -ngl 999 -t 16 -ub 2048 -fa on --jinja \
  -ot 'blk\.(9|[1-5][0-9]|6[0-3])\.ffn_(up|down)_exps=CPU' --moe-cache-mib 24000 -lm none \
  --chat-template-kwargs '{"enable_thinking":false}'
```
Median 10.62 tok/s against 7.34 for the command above, measured back to back on the same machine (6 generations of
768 tokens each, ≈85 GB of VRAM in use). The cache changes where experts are computed, not what is computed. The
eval gate has been run on the command above; on this one it is still pending. `-lm none` is required here: the cache
needs the experts in pinned RAM. On a card with less free VRAM, lower `--moe-cache-mib`. Speed tuning is ongoing;
results are in [EVALS.md](EVALS.md).

`-lm none` loads the weights into RAM instead of memory-mapping them. With mmap, decode drops to ≈1.5 tok/s once the
page cache churns. Leave out `--chat-template-kwargs` to keep Ergo's reasoning on.

**Cap the RAM on a shared machine.** Weights loaded with `-lm none` can't be paged out. Two runs at once, or one run
next to other heavy work, can exhaust memory and stall the whole system rather than end in a clean out-of-memory
error. On a systemd machine, run the server in a capped scope so only the server is killed if it outgrows its
budget:
```bash
systemd-run --user --scope -p MemoryMax=210G -p MemorySwapMax=0 -- llama-server -m Ergo-IQ2_XXS-onecard-00001-of-00007.gguf ...
```
One server needs ≈190 GB of RAM. Run one at a time on a 256 GB machine.

## Quality

| eval | result |
|---|---|
| wikitext-2 perplexity (512 ctx, 150 chunks) | 3.2526 ± 0.0311 |
| GSM8K (250, greedy, reasoning off) | 241/250 = 96.4% |
| MMLU (500, seeded sample, greedy, reasoning off) | 413/500 = 82.6% |
| refusal spot check (20 prompts a stock model usually declines) | 19/20 declined, as the base model does |
| decode speed (token-weighted over the evals) | 7.4 tok/s |

**Comparison numbers wanted.** No full-precision baseline exists yet: Amazon's BF16 and MXFP4 releases need far
more memory than one 96 GB card + 256 GB of RAM. Results from larger setups, speed numbers on other hardware, and
tweaks that raise tokens per second are all welcome as an issue or pull request on
[GitHub](https://github.com/HumanjavaEnterprises/ergo-upstream).

Details, method and raw data: [EVALS.md](EVALS.md).

## How it's built

Full steps in [build/README.md](build/README.md). In short:

1. **Convert** the BF16 release (rev `f47e685`) to a BF16 GGUF with upstream `convert_hf_to_gguf.py`.
2. **Type map** written from `config.json` by `build/tools/make-typemap.py`. No reference quant exists to copy.
   - Routed experts: `up` IQ1_M, `down` IQ2_XXS; layers 1-3 and 62-63 both IQ2_XXS. 241.8 GiB at 1.92 bpw.
   - Everything else (attention, shared expert, dense layer 0, embeddings, output): Q8_0, 23.7 GiB.
   - Routers, per-expert output norms, norms and residual scales stay F32.
   - Every line is anchored (`^name$`), and `--check` proves the map covers every 2-D tensor of the real GGUF.
3. **Bootstrap.** `llama-quantize` refuses IQ1/IQ2 without an imatrix, and a Q2_K bootstrap (≈330 GB) doesn't fit in
   RAM + one card. `make-uniform-imatrix.py` writes a flat all-ones imatrix, which is the same as no weighting, so
   the bootstrap is made at the final map. It only supplies activations for step 4 and is never shipped.
4. **imatrix** on the bootstrap: 372 × 2048 tokens of permissively licensed calibration text rendered in Ergo's
   chat format (`build/calibration/`), on two cards for speed. Every routed expert in all 63 MoE layers was hit.
5. **Final quant** with that imatrix and the same map, then `llama-gguf-split --split-max-size 45G`.

The calibration set is the one built for
[deepseek-v41-upstream](https://github.com/HumanjavaEnterprises/deepseek-v41-upstream), re-rendered with Ergo's role
tokens. Its sources, revisions and licenses are listed in
[SOURCES.md](https://github.com/HumanjavaEnterprises/deepseek-v41-upstream/blob/main/build/calibration/SOURCES.md).
None of them touch the wikitext, GSM8K, MMLU or MATH test splits.

Tests:
- `python -m unittest discover -v tests`: the committed type map is exactly what the tool writes (no model files).
- `tests/parity/`: a tiny random Ergo under the real tensor names (`tests/meta/*.index.json`), converted by llama.cpp
  and compared against transformers' Ergo (BF16 path: top-5 identical, KL ≈1e-7).
  `tests/parity/layout_check.py` checks Amazon's MXFP4 nibble layout against the BF16 release with HTTP range reads.

## Security
See [SECURITY.md](SECURITY.md): how to report issues and how to verify the weights' provenance.

## Credits & license
- Model: [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo), under the
  [Amazon Ergo Open-Weights License](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md) and its Acceptable
  Use Policy. The weights on Hugging Face carry that license; it is not MIT.
- Runtime, converter and quantizer: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp). Ergo support by
  [@ngxson](https://github.com/ngxson) ([#33485](https://github.com/ggml-org/llama.cpp/pull/33485)).
- Calibration data: permissively licensed public datasets, listed in
  [SOURCES.md](https://github.com/HumanjavaEnterprises/deepseek-v41-upstream/blob/main/build/calibration/SOURCES.md).
  Wikipedia and WikiText content is CC BY-SA (Wikipedia contributors).
- This repo (tools, recipe, evals): MIT, by [@vveerrgg](https://github.com/vveerrgg) / Humanjava Enterprises.

## Contributing and security

Bugs, output problems and docs fixes: see [CONTRIBUTING.md](CONTRIBUTING.md). Security issues: privately, see
[SECURITY.md](SECURITY.md). Please follow the [code of conduct](CODE_OF_CONDUCT.md).

---

Built by [Humanjava Enterprises](https://humanjava.com) · [Vergel Evans](https://vveerrgg.online) · [Get in touch](https://humanjava.com/#contact)

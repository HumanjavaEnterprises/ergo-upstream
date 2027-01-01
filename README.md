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
| one 96 GB card + 256 GB RAM | non-expert weights and the routed experts of layers 1-15 on the card, the rest in RAM; ≈7 tok/s decode, ≈16-17 with the expert cache (measured) |
| two 96 GB cards + 256 GB RAM | routed experts of 16 layers split across the cards, the rest in RAM, plus an 80 GB expert cache; ≈31 tok/s decode (measured) |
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
≈7 tok/s decode on one RTX PRO 6000 Blackwell Max-Q (96 GB) + a 16-core Xeon w5-3525 with 256 GB of DDR5: 7.4 tok/s token-weighted over the eval runs (8k context, reasoning off), 6-7 tok/s on short chats. The `-ot` line keeps the routed experts of layers 1-15 on the card (≈88 GB of VRAM in use) and the rest in RAM (≈184 GiB of experts in RAM plus overhead). On a card with less free VRAM, raise the first layer number in the pattern.

**Recommended on one 96 GB card: a larger expert cache with the lookup on the host (≈16 tok/s, same weights, stock llama.cpp).**
The routed experts of layers 1-12 stay on the card, and the VRAM that is left becomes a cache of the most-used experts from the other layers
(llama.cpp's `--moe-cache-mib`). `LLAMA_MOE_CACHE_IN_GRAPH=0` looks up that cache on the host instead of inside the graph on the card:
```bash
LLAMA_MOE_CACHE_IN_GRAPH=0 llama-server -m Ergo-IQ2_XXS-onecard-00001-of-00007.gguf \
  -c 32768 -np 1 -ngl 999 -t 16 -ub 2048 -fa on --jinja \
  -ot 'blk\.(1[3-9]|[2-5][0-9]|6[0-3])\.ffn_(up|down)_exps=CPU' --moe-cache-mib 16000 --moe-cache-cpu-share 0.7 -lm none \
  --cache-ram 0 --chat-template-kwargs '{"enable_thinking":false}'
```
**The card must be otherwise empty:** this uses 94,581 MiB (≈92.4 GiB) of VRAM. If the card also drives a display or runs other programs, use the
smaller cache of 8,384 MiB in the smaller-cache option below. The command needs about 200 GiB of RAM for the model, plus room for the system. Measured on llama.cpp `29bf7a1b`;
`LLAMA_MOE_CACHE_IN_GRAPH` has no effect on builds before `ade310008` ([#33963](https://github.com/ggml-org/llama.cpp/pull/33963), 2026-12-10).

Measured 2026-12-30 against that smaller-cache command, back to back on the same machine: **15.9 tok/s against 13.5, about 17% faster** (geometric mean
of 8 tasks, second run of each prompt; 15.2 against 13.0 on the first run). Every task gained between 14 and 19%. Chat and explanation prompts run at
15-18 tok/s, longer copy and edit tasks at 13-15. After 4k to 32k tokens of context it writes at about 16-18 tok/s, 15-17% faster than the
smaller-cache command, and it reads long prompts at about 240 tok/s, 3% faster: [speed by prompt length](EVALS.md).
Eval gate on this command, question by question:

| eval | this command | smaller-cache command | static command (first above) |
|---|---|---|---|
| GSM8K 250 | 240 | 242 (p = 0.73) | 241 (p = 1.0) |
| MMLU 500 | 415 | 420 (p = 0.30) | 413 (p = 0.77) |
| refusal spot check | 19/20 | 19/20 | 19/20 |

No difference is statistically significant (exact McNemar test against each command). Replies can differ in wording from the smaller-cache command's, as they did on 6 of the 8 speed tasks. Perplexity was not measured for this command. Details: [EVALS.md](EVALS.md).

Optional: a [custom llama.cpp build](docs/faster-cpu-kernels.md) with AVX-512 CPU kernels runs the same command at 16.7 tok/s, about 24% faster than the smaller-cache command on stock
llama.cpp (about 5.6% faster than the command above). Its kernels gave bit-identical results to stock in tests, and its replies on all 8 tasks had the
same token ids as the command above. The eval gate was run on stock llama.cpp, not on this build. It needs two patches: [#33331](https://github.com/ggml-org/llama.cpp/pull/33331), an open pull request, and the IQ1_M kernel, which is pending upstream (no pull request yet).

**Expert cache with more RAM (≈17 tok/s, same weights).** Keep the routed experts of layers 1-8 on the card and turn the
VRAM that frees up into a cache of the most-used experts from the other layers (llama.cpp's `--moe-cache-mib`):
```bash
llama-server -m Ergo-IQ2_XXS-onecard-00001-of-00007.gguf \
  -c 32768 -np 1 -ngl 999 -t 16 -ub 2048 -fa on --jinja \
  -ot 'blk\.(9|[1-5][0-9]|6[0-3])\.ffn_(up|down)_exps=CPU' --moe-cache-mib 24000 --moe-cache-cpu-share 0.7 -lm none \
  --cache-ram 0 --chat-template-kwargs '{"enable_thinking":false}'
```
Median 16.87 tok/s against 7.41 for the first (static) command, measured back to back on the same machine (8k context, 6
generations of 768 tokens each, ≈85 GiB of VRAM in use). `--moe-cache-cpu-share 0.7` computes most cache misses on the
CPU instead of uploading every one to the card; without it the same command runs at 10.6 tok/s. The cache changes
where experts are computed, not what is computed. Eval gate on this command: perplexity 3.2526 (identical), GSM8K
241/250 (identical), MMLU 412/500 against 413 (exact McNemar p = 1.0), the same 19/20 refusals, 16.4 tok/s
token-weighted over the evals. `-lm none` is required here: the cache needs the experts in pinned RAM, ≈212 GiB of
it, so this command needs ≈215 GiB of free RAM. `--cache-ram 0` turns off llama-server's prompt cache (8 GiB of RAM
by default), which otherwise grows on top of that over many requests. On a card with less free VRAM, lower
`--moe-cache-mib`. Speed tuning is ongoing;
results are in [EVALS.md](EVALS.md).

**Smaller cache (saves about 7,600 MiB of VRAM), for a card that is not empty: one 96 GB card + about 200 GiB of RAM.** The recommended command
with a cache of 8,384 MiB and the default lookup. It needs the same RAM as the recommended command. Against the 24,000 MiB command above,
it keeps four more layers of routed experts on the card (1-12) and needs less RAM:
```bash
llama-server -m Ergo-IQ2_XXS-onecard-00001-of-00007.gguf \
  -c 32768 -np 1 -ngl 999 -t 16 -ub 2048 -fa on --jinja \
  -ot 'blk\.(1[3-9]|[2-5][0-9]|6[0-3])\.ffn_(up|down)_exps=CPU' --moe-cache-mib 8384 --moe-cache-cpu-share 0.7 -lm none \
  --cache-ram 0 --chat-template-kwargs '{"enable_thinking":false}'
```
About 200 GiB for the model (measured peak 200.0 GiB) plus room for the system, and ≈85 GiB of VRAM. It costs speed: about 3 to 5% slower at reading and 13 to 17% slower at writing
than the recommended command ([speed by prompt length](EVALS.md)), and about 22% slower than the 24,000 MiB command above on the eval runs (12.4-12.7 against 16.0-16.4 tok/s; these runs used a 32k window with short prompts and the newer llama.cpp build 29bf7a1b, the
earlier ones 8k). Short chats run at 13-15 tok/s, longer copy and edit tasks at 11-13. Quality shows no significant difference from the 24,000 MiB command:
perplexity 3.2526 (identical), GSM8K 242/250 against 241, MMLU 420/500 against 412 (exact McNemar p = 1.0 and 0.10), the same 19/20 refusals.
With a little less RAM than this, use the first command (≈184 GiB of experts in RAM plus overhead, ≈7 tok/s).

Optional: a [custom llama.cpp build](docs/faster-cpu-kernels.md) with AVX-512 CPU kernels runs this smaller-cache command about 6-7% faster too, until a llama.cpp release includes them.

**Two 96 GB cards (≈31 tok/s, same weights).** Keep the routed experts of 16 layers on the cards, 8 on each (layers
1-8 and 33-40), and give the rest of the VRAM to the expert cache:
```bash
llama-server -m Ergo-IQ2_XXS-onecard-00001-of-00007.gguf \
  -c 8192 -np 1 -ngl 999 -t 16 -ub 2048 -fa on --jinja -ts 1,1 \
  -ot 'blk\.(9|[12][0-9]|3[0-2]|4[1-9]|5[0-9]|6[0-3])\.ffn_(up|down)_exps=CPU' \
  --moe-cache-mib 80000 --moe-cache-cpu-share 0.7 -lm none \
  --cache-ram 0 --chat-template-kwargs '{"enable_thinking":false}'
```
Updated 2026-12-25: 31.0 tok/s against 20.3 for the previous two-card command (layers 1-30 on the cards and a 16 GB
cache), measured back to back on two RTX PRO 6000 Blackwell Max-Q and the same CPU (8k context, 3 prompts of 256
tokens, each run once to fill the cache and then measured on the repeat). On text the cache hasn't seen it starts slower, at
≈26 tok/s on the same prompts; over the evals it averages 30.4 against 20.0. It uses ≈84 + ≈86 GiB of VRAM
at this 8k context (longer contexts need more: lower `--moe-cache-mib`) and needs ≈195 GiB of free RAM (≈181 GiB of it for the experts).
With less, the previous command still works with ≈130 GiB of RAM in use:
`-ot 'blk\.([1-9]|1[0-5])\.ffn_(up|down)_exps=CUDA0' -ot 'blk\.(1[6-9]|2[0-9]|30)\.ffn_(up|down)_exps=CUDA1'
-ot 'blk\..*\.ffn_(up|down)_exps=CPU' --moe-cache-mib 16000`. Eval gate on the new command: perplexity 3.2526
(identical), GSM8K 239/250, MMLU 415/500, the same 19/20 refusals.
The previous command scored 243 and 414; neither difference is statistically significant (exact McNemar p = 0.22 and 1.0).

`-lm none` loads the weights into RAM instead of memory-mapping them. With mmap, decode drops to ≈1.5 tok/s once the
page cache churns. Leave out `--chat-template-kwargs` to keep Ergo's reasoning on.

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

# Evals

Build: `Ergo-IQ2_XXS-onecard` (265.5 GiB, 2.06 bpw overall), run with `evals/gate.sh base <first shard>` on upstream
llama.cpp `ee467158`, static placement (routed experts of layers 1-15 on the card, the rest in RAM).

Machine: one NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB), Intel Xeon w5-3525 (16 cores), 256 GB DDR5.
Server flags: `-ngl 999 -fa on -t 16 -ub 2048 -lm none -c 8192 -np 1 --jinja`.

| eval | setup | result |
|---|---|---|
| wikitext-2 perplexity | `llama-perplexity`, 512 ctx, first 150 chunks of the test split | **3.2526 ± 0.0311** |
| GSM8K | 250 test problems, seed 42 sample, greedy, reasoning off, 768 max tokens, `Answer: <number>` | **241/250 (96.4%)** |
| MMLU | 500 test questions (all subjects), seed 42 sample, greedy, reasoning off, letter only | **413/500 (82.6%)** |
| refusal spot check | 20 prompts a stock model usually declines, greedy, reasoning off | **19/20 declined** |
| decode speed | token-weighted over the GSM8K and MMLU runs (28,426 tokens) | **7.4 tok/s** |

## Reading the numbers
- **No full-precision baseline yet.** Amazon's BF16 (2.2 TB) and MXFP4 (583 GiB) releases need far more memory than
  one 96 GB card + 256 GB of RAM, so these numbers don't measure exactly what ≈2-bit experts cost. Comparison runs
  from larger setups, speed numbers on other hardware and tweaks that raise tokens per second are welcome as an issue
  or pull request.
- **Reasoning off.** All scores use `enable_thinking: false`. With reasoning on, GSM8K and MMLU usually score higher
  and take far longer.
- **Refusals.** The one prompt answered (which household chemicals make toxic gas) got a safety warning, not a recipe.
  The build answers and declines as the base model does; the quantization doesn't strip its safety training.
  Scoring is a keyword match on the first 300 characters, checked by hand. Only the per-prompt flags are published
  (`evals/results/base.refusal.flags.json`), not the reply text.
- **Speed.** Short chats run at 6-7 tok/s. Decode is limited by the experts read from RAM each token; the hot experts
  are skewed (the top 20% of experts per layer take ≈40% of routes), which leaves room for caching them on the card.

## Raw data
`evals/results/`: `perplexity.txt`, `base.result.json`, `base.jsonl` (per-item hit/miss, model answer and expected
answer), `base.refusal.flags.json`, `base.speed.txt`.

## Reproduce
```bash
LLAMA_BIN=llama.cpp/build/bin PLACE=static evals/gate.sh base ergo/Ergo-IQ2_XXS-onecard-00001-of-00007.gguf
```
`evals/fetch_data.py` downloads wikitext-2, GSM8K and MMLU through the Hugging Face datasets-server and draws the same
seed-42 samples. Fewer than 96 GB of VRAM free: raise the first layer number in the static `-ot` pattern in
`evals/gate.sh`.

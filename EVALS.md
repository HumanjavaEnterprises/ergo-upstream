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
- **Speed tuning (ongoing).** Median decode over 6 generations of 768 tokens, same machine, one server per row
  (`evals/results/speed-sweep.txt`):

  | placement | tok/s |
  |---|---|
  | layers 1-15 experts on the card, 16 threads (the published command) | 7.34 |
  | same, 12 / 24 / 32 threads | 5.65 / 6.05 / 3.30 |
  | layers 1-11 on the card + `--moe-cache-mib 12000` | 8.12 |
  | layers 1-8 on the card + `--moe-cache-mib 24000` | 10.62 |
  | same + `--moe-cache-cpu-share` 0.3 / 0.5 / 0.6 | 12.77 / 15.16 / 16.35 |
  | same + `--moe-cache-cpu-share 0.7` | **16.87** |
  | same + `--moe-cache-cpu-share 1.0` (every miss on the CPU) | 6.96 |

  The 12/24/32-thread rows ran next to a large upload, so treat them as indicative; 16 threads (one per physical
  core) is the setting to use. The control (the published command) re-measured at 7.41 in the same session as the
  cpu-share rows. More layouts are being measured.
- **Eval gate on the expert-cache command** (layers 1-8 on the card, `--moe-cache-mib 24000 --moe-cache-cpu-share 0.7
  --cache-ram 0`, `PLACE=hybrid PIN=8 CACHE=24000` in `evals/gate.sh`): perplexity 3.2526 ± 0.0311, GSM8K 241/250,
  MMLU 412/500, refusals 19/20 with the same per-prompt flags, 16.4 tok/s token-weighted (28,376 tokens). Against the
  static run: GSM8K 3 items flip each way, MMLU 6 lost and 5 gained (exact McNemar p = 1.0 for both); the CPU and GPU
  compute the cache misses with different kernels, so a few greedy answers land differently. Raw data:
  `evals/results/cache07p8.*`.
- **Two-card speed sweep** (two RTX PRO 6000 Blackwell Max-Q, explicit per-card `-ot ...=CUDA0/CUDA1` placement,
  `-ts 1,1`, 6 generations of 768 tokens): the one-card command with both cards visible 7.38 tok/s; layers 1-34 on
  the cards 10.82; layers 1-38 12.05; layers 1-30 plus `--moe-cache-mib 16000 --moe-cache-cpu-share 0.7` 20.98.
- **Eval gate on the two-card command** (`PLACE=twocard EXTRA_ARGS='--moe-cache-cpu-share 0.7'` in `evals/gate.sh`):
  perplexity 3.2526 ± 0.0311, GSM8K 243/250, MMLU 414/500, refusals 19/20, 20.0 tok/s token-weighted
  (27,936 tokens). Against the static run: GSM8K 2 lost and 4 gained (exact McNemar p = 0.69), MMLU 7 lost and 8 gained (p = 1.0), refusal flags identical. Raw data: `evals/results/twocard-p30c16.*`.
- **Two-card update (2026-12-25), fewer layers and a bigger cache** (llama.cpp `29bf7a1b`, `evals/speed.sh`, 3 prompts of 256
  tokens, each run once to fill the cache and then measured on the repeat, one server start per row; a shorter test than the
  sweep above, with the previous command as the control). First-pass speed was ≈26.2 for the new command and ≈19.6 for the
  previous one:

  | experts on the cards | `--moe-cache-mib` | tok/s |
  |---|---|---|
  | layers 1-30 (previous command) | 16000 | 20.01, 20.27 |
  | layers 1-15 and 33-47 | 16000 | 23.81 |
  | layers 1-8 and 33-40 | 64000 | 28.31 |
  | **layers 1-8 and 33-40** | **80000** | **30.96** |
  | layers 1-6 and 33-38 | 94000 | 30.74 |

  Raw rows: `evals/results/tune1.speed.txt`, `evals/results/tune2.speed.txt`. All rows use `--moe-cache-cpu-share 0.7`.
  Layers 1-4 and 33-36 with a 90000 cache were not measured: that needs ≈212 GiB of RAM, too close to this machine's limit.
- **Eval gate on the updated two-card command** (`PLACE=pins PINS=1-8,33-40 CACHE=80000 TS=1,1
  EXTRA_ARGS='--moe-cache-cpu-share 0.7'` in `evals/gate.sh`): perplexity 3.2526 ± 0.0311, GSM8K 239/250, MMLU 415/500,
  refusals 19/20, 30.4 tok/s token-weighted (28,445 tokens). Against the previous two-card run: GSM8K 5
  lost and 1 gained (exact McNemar p = 0.22), MMLU 6 lost and 7 gained (p = 1.0). Against the static run: GSM8K 3 lost
  and 1 gained (p = 0.63), MMLU 7 lost and 9 gained (p = 0.80). Refusal flags are identical. Raw data: `evals/results/twocard-tuned.*`.
- **Speed.** Short chats run at 6-7 tok/s. Decode is limited by the experts read from RAM each token; the hot experts
  are skewed (the top 20% of experts per layer take ≈40% of routes), which leaves room for caching them on the card.

## Smaller-cache layout (layers 1-12 on the card)

Same weights, a smaller expert cache (8,384 MiB against 24,000), four more layers of routed experts kept on the card (`-ot 'blk\.(1[3-9]|[2-5][0-9]|6[0-3])\.ffn_(up|down)_exps=CPU'`,
`--moe-cache-mib 8384`, `--moe-cache-cpu-share 0.7`, `-c 32768`). Compared question by question with the expert-cache command's own run (cache07p8).

| eval | expert-cache command | smaller-cache layout |
|---|---|---|
| wikitext-2 perplexity (512 ctx, 150 chunks) | 3.2526 ± 0.0311 | **3.2526 ± 0.0311** |
| GSM8K 250 (greedy, reasoning off) | 241/250 | **242/250** (lost 3, gained 4, exact McNemar p = 1.0) |
| MMLU 500 (greedy, reasoning off) | 412/500 | **420/500** (lost 5, gained 13, p = 0.10) |
| refusal spot check | 19/20 | **19/20** |
| decode, token-weighted over the eval runs | 16.4 tok/s (GSM8K part 16.0) | **12.7 tok/s (GSM8K part 12.4)** |
| host RAM | ≈215 GiB free needed (not a measured peak) | **200.0 GiB measured peak** |
| VRAM | ≈85 GiB | **≈85 GiB** |

No significant quality difference. The speed numbers are not from identical conditions: the smaller-cache runs used a 32k window with short prompts and the newer
llama.cpp build 29bf7a1b; the expert-cache runs used 8k and an earlier build. On short chats the smaller-cache layout runs at 13-15 tok/s, on longer copy and
edit tasks at 11-13 tok/s.

Raw data in `evals/results/`: `cache07p8.jsonl` and `cache07p8.refusal.flags.json` (expert-cache command), `pin4.jsonl` and
`pin4.refusal.flags.json` and `pin4.speed-ram-vram.txt` (smaller-cache layout), and `perplexity.txt`.

## Recommended one-card command (host lookup, 16,000 MiB cache)

The layout above ("smaller cache" in this section) with two changes: `LLAMA_MOE_CACHE_IN_GRAPH=0` and `--moe-cache-mib 16000`. Stock llama.cpp 29bf7a1b (the variable has no effect before `ade310008`), `-c 32768`, one RTX PRO 6000 Blackwell
Max-Q, 2026-12-30. Exact McNemar p values are for this command against the one named in the column.

| eval | this command | against the smaller-cache command | against the static command |
|---|---|---|---|
| GSM8K 250 (greedy, reasoning off) | **240/250** | 242 (lost 5, gained 3, p = 0.73) | 241 (lost 3, gained 2, p = 1.0) |
| MMLU 500 (greedy, reasoning off) | **415/500** | 420 (lost 10, gained 5, p = 0.30) | 413 (lost 5, gained 7, p = 0.77) |
| refusal spot check | **19/20** | 19/20, same prompts | 19/20, same prompts |
| decode, token-weighted over the eval runs | **16.6 tok/s** | 12.7 (other session) | 7.4 (other session, 8k) |

No significant difference; the test does not prove equal quality. Perplexity was not measured for this command.

Decode speed, tok/s, second run of each prompt, all rows in one session on one card. The smaller-cache column is the row that closed the session, because other programs disturbed the
opening one; the other two columns are each the mean of two rows.

| task | smaller cache | this command | this command, custom kernels |
|---|---|---|---|
| speed prompt 1 | 15.44 | 17.74 | 18.61 |
| speed prompt 2 | 13.07 | 15.48 | 16.38 |
| speed prompt 3 | 15.29 | 18.13 | 18.96 |
| exact edit | 11.86 | 13.90 (*) | 14.81 |
| code edit | 11.53 | 13.47 (*) | 14.36 |
| quote | 12.87 | 15.16 | 16.04 |
| ordinary fix | 13.07 | 15.40 | 16.28 |
| prose | 15.60 | 18.40 | 19.27 |
| **geometric mean** | **13.51** | **15.86 (+17%)** | **16.75 (+24%)** |

(*) = one of the two runs averaged here was disturbed by another program; both runs gave the same speed to within 0.01 tok/s.

First run of each prompt: 13.0 / 15.2 / 16.1 tok/s (+16% and +23%); the 13.0 includes a disturbed run of speed prompt 2,
and the 15.2 one disturbed run of exact edit (13.68, against 13.66 in the clean run). Replies had other token ids than the smaller-cache command's on 6 of the 8 tasks, in both runs of each prompt. VRAM 94,581 MiB, so the card must be otherwise empty; host RAM 199.4 GiB working set during the evals.
The custom kernels are the [optional build](docs/faster-cpu-kernels.md). Its replies had the same token ids as this command's in all 16 runs; it has no eval gate of its own.

### Speed by prompt length

The recommended command against the smaller-cache command (8,384 MiB, default lookup), both on stock llama.cpp 29bf7a1b with `-c 40960`, one request at a time, 2026-12-31 and 2026-12-30, separate sessions on
the same card (300 W limit, Gen4 link). Tokens per second, mean ± sd of 5 repeats. Cold = text the server has not read before; warm = the same request again, with the prompt read again in full.

| test | recommended, cold | warm | smaller cache, cold | warm | gain, cold | warm |
|---|---|---|---|---|---|---|
| read 512 tokens | 83.3 ± 4.1 | 83.8 ± 4.0 | 79.5 ± 3.6 | 79.8 ± 3.6 | +4.9% | +5.0% |
| read 2,048 | 232.3 ± 5.3 | 233.2 ± 5.1 | 224.3 ± 4.4 | 224.8 ± 4.4 | +3.6% | +3.7% |
| read 8,192 | 238.2 ± 6.8 | 238.5 ± 6.9 | 231.8 ± 7.2 (4) | 232.0 ± 7.1 (4) | +2.8% | +2.8% |
| read 16,384 | 242.5 ± 3.1 | 243.5 ± 3.5 (4) | 235.5 ± 2.8 | 236.1 ± 2.6 | +3.0% | +3.1% |
| read 32,768 | 242.5 ± 2.4 | 242.7 ± 3.0 (4) | 235.4 ± 2.7 (4) | 235.6 ± 2.4 | +3.0% | +3.0% |
| write 128 tokens, no context | 17.5 ± 1.1 | 18.6 ± 1.3 | 14.7 ± 0.3 | 15.4 ± 0.4 | +18% | +20% |
| write 128 after 4,096 | 16.3 ± 1.0 | 17.0 ± 0.7 | 14.2 ± 0.8 | 14.7 ± 0.6 (4) | +15% | +15% |
| write 128 after 16,384 | 16.4 ± 0.5 | 17.6 ± 0.5 (4) | 14.1 ± 0.4 | 15.0 ± 0.4 | +16% | +17% |
| write 128 after 32,768 | 15.9 ± 0.5 | 16.9 ± 0.4 (4) | 13.8 ± 0.3 (4) | 14.5 ± 0.2 | +15% | +17% |
| VRAM in use | 95,399 MiB | | 87,761 MiB | | +7,638 MiB | |

(4) = one repeat was disturbed by another program and left out.

- The input is encyclopedia text continued without a question, so these are not chat speeds; the 8 tasks above are.
- Cache size and lookup both differ, so the table does not show which one brings the gain. Both commands keep the same 199,744 MiB of experts in RAM.
- The very first request after loading, with an empty cache, wrote at about 14 tok/s with either command (one reading each; the recommended command's was disturbed by another program).
- One cold repeat after 32,768 tokens reuses text read much earlier, in both columns.

Raw data in `evals/results/`: `hostcache16.jsonl`, `hostcache16.refusal.flags.json`, `hostcache16.speed.txt`, `hostcache16.stdtable.txt` (speed by prompt length, both commands).

## Raw data
`evals/results/`: `perplexity.txt`, `base.result.json`, `base.jsonl` (per-item hit/miss, model answer and expected
answer), `base.refusal.flags.json`, `base.speed.txt`.

## Reproduce
```bash
LLAMA_BIN=llama.cpp/build/bin PLACE=static evals/gate.sh base ergo/Ergo-IQ2_XXS-onecard-00001-of-00007.gguf
```
`evals/fetch_data.py` downloads wikitext-2, GSM8K and MMLU through the Hugging Face datasets-server and draws the same
seed-42 samples. For the recommended one-card command:
```bash
LLAMA_MOE_CACHE_IN_GRAPH=0 PLACE=hybrid PIN=12 CACHE=16000 EXTRA_ARGS='--moe-cache-cpu-share 0.7' \
  LLAMA_BIN=llama.cpp/build/bin evals/gate.sh my-hostcache16 ergo/Ergo-IQ2_XXS-onecard-00001-of-00007.gguf
```
The published run used `-c 32768`, while `evals/gate.sh` sets `-c 8192`; the eval prompts are short and fit in both. The published run also skipped the
perplexity step that `evals/gate.sh` starts with. Fewer than 96 GB of VRAM free: raise the first layer number in the static `-ot` pattern in
`evals/gate.sh`.

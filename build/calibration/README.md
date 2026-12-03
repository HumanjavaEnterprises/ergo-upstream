# Calibration text for the Ergo imatrix

The DeepSeek-V4.1 set from [`deepseek-v41-upstream/build/calibration`](https://github.com/HumanjavaEnterprises/deepseek-v41-upstream/tree/main/build/calibration)
(sources, revisions and licenses in its `SOURCES.md`; train splits only, so wikitext/GSM8K/MATH evals stay clean),
re-rendered in Ergo's chat format by `ergo-calibration.py`. Same chunks in the same order; only the role markup changes
(`System|User|Assistant|CodeExecutor<ctrl0>…<ctrl100>`, assistant turns carry an empty `<ctrl1><ctrl2>` reasoning block).

```bash
python3 -I ergo-calibration.py calibration.txt ergo-calibration.txt /path/to/Ergo/tokenizer.json
```
Input md5 `e89e9a932b225f4f38cb57c9ef1fcef0` (checked). Output: 2,711,472 bytes, **763,853 Ergo tokens**,
md5 `4cb1b4bb751a25726be3c91db6bfd67a`, byte-identical across runs. Run `llama-imatrix` with `--parse-special` so
`<ctrlN>` become the real control tokens.

Attribution: Wikipedia and WikiText content is CC BY-SA (Wikipedia contributors); the calibration text and the imatrix
derived from it carry that notice. The other sources are MIT, Apache-2.0 or CC0/BSD/ISC/Unlicense at the row level.

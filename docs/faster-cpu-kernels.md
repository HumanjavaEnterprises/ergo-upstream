# Faster CPU experts: a custom llama.cpp build

**Temporary.** Once a llama.cpp release contains AVX-512 kernels for both IQ1_M and IQ2_XXS, the stock build replaces this one and this page is retired. The normal way to run Ergo is stock llama.cpp, as in the [README](../README.md).

The patch and these steps are in the `ergo-upstream` repo. If you came from the model card, get it first:

```bash
git clone https://github.com/HumanjavaEnterprises/ergo-upstream
```

This build is optional. The commands on the [Hugging Face model card](https://huggingface.co/HumanjavaEnterprises/Ergo-upstream-GGUF) are for stock llama.cpp and stay as they are.

On one card, most of Ergo's routed experts sit in RAM and many are computed on the CPU, in two formats: IQ1_M and IQ2_XXS. At the llama.cpp commit used here, x86 CPUs run both with AVX2 code. Two patches add AVX-512 versions:

| patch | covers | status |
|---|---|---|
| [ggml-org/llama.cpp #33331](https://github.com/ggml-org/llama.cpp/pull/33331) by [@r4c00nmumbling](https://github.com/r4c00nmumbling) | IQ2 and IQ3 types | open pull request |
| [`patches/llama.cpp-iq1_m-avx512.patch`](../patches/llama.cpp-iq1_m-avx512.patch) | IQ1_M | pending upstream: no pull request yet |

The weights and the output stay the same: both kernels gave bit-identical results to stock in tests on the values llama.cpp produces, and the replies on all 8 test tasks had the same token ids.

## What it gains

One RTX PRO 6000 Blackwell Max-Q + 16-core Xeon w5-3525 (DDR5), with the README's smaller-cache command (routed experts of layers 1-12 on the card, `--moe-cache-mib 8384`), decode speed on the second run of each prompt:

| task | stock tok/s | with #33331 | with both | gain of both |
|---|---|---|---|---|
| speed prompt 1 | 15.45 | 15.84 | 16.33 | +5.7% |
| speed prompt 2 | 13.03 | 13.42 | 13.98 | +7.2% |
| speed prompt 3 | 15.21 | 15.58 | 16.19 | +6.4% |
| exact edit | 11.85 | 12.22 | 12.59 (*) | +6.3% |
| code edit | 11.48 | no clean run | 12.25 (*) | +6.7% |
| quote | 12.84 | 13.22 | 13.76 | +7.2% |
| ordinary fix | 13.06 | 13.38 | 13.93 | +6.7% |
| prose | 15.55 | 15.91 | 16.45 | +5.8% |

The machine was shared, so runs disturbed by other programs were left out where a clean one existed. (*) = no clean run; measured with about one core of outside load. Other CPUs have not been measured, and of the README's other commands only the recommended one has (next paragraph). The more experts sit on the card, the less there is to gain.

**With the README's recommended command** (`LLAMA_MOE_CACHE_IN_GRAPH=0`, `--moe-cache-mib 16000`, card otherwise empty), measured 2026-12-30, both patches run at 16.7 tok/s: 5.6% faster than the same command on stock (15.9), and about 24% faster than the smaller-cache command on stock (13.5). These are geometric means over the same 8 tasks, second run of each prompt. The replies had the same token ids as the recommended command on stock in both runs of every prompt. The eval gate was run on stock, not on this build.

## Does the CPU support it?

This must print `ok` and nothing else:

```bash
ok=1; for f in avx512f avx512bw avx512vl avx512vbmi avx512_vnni bmi2; do grep -qw $f /proc/cpuinfo || { echo "missing $f"; ok=0; }; done; [ $ok = 1 ] && echo ok
```

Without these features the build still works, but it runs the same CPU code as stock.

## Build

Linux, with git, CMake, a C++ compiler and the CUDA toolkit. Run this from the folder that holds the `ergo-upstream` checkout:

```bash
git clone https://github.com/ggml-org/llama.cpp llama.cpp-ergo
cd llama.cpp-ergo
git checkout 29bf7a1b2

# 1. IQ2 / IQ3 kernels, at the tested version of #33331
git fetch origin 019b57a447bddb810aee6ddf28c66f0e17cca01c
git diff HEAD...019b57a447bddb810aee6ddf28c66f0e17cca01c | git apply

# 2. IQ1_M kernel
git apply ../ergo-upstream/patches/llama.cpp-iq1_m-avx512.patch

cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_NATIVE=ON
cmake --build build -j $(nproc) --target llama-server test-quantize-fns
```

`GGML_NATIVE=ON` compiles for the CPU of the machine that builds it, so build on the machine that runs it.

## Check

```bash
build/bin/test-quantize-fns -v | grep "dot product error"
```

Every line must say `ok`, including the `iq1_m` one. On a CPU without these AVX-512 features, `ok` means that the result is correct, not that the new kernels are in use.

## Run

Use the commands in the [README](../README.md) with one change: they run inside the `ergo/` model folder, so replace `llama-server` with the full path to this build, for example `/path/to/llama.cpp-ergo/build/bin/llama-server`. To print it, run `echo "$PWD/build/bin/llama-server"` in the `llama.cpp-ergo` folder.

## Going back to stock

When a release has both kernels, delete this folder and use the release. The model files stay as they are.

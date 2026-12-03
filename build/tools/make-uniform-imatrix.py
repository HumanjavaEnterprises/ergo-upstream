#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""make-uniform-imatrix.py — a flat "all ones" imatrix, so llama-quantize will make the IQ1/IQ2 bootstrap quant.

  make-uniform-imatrix.py MODEL-BF16-00001-of-N.gguf OUT.imatrix.gguf

llama-quantize refuses IQ1_*/IQ2_* without an imatrix. A Q2_K bootstrap of Ergo (~330 GB) doesn't fit RAM + one
card, so the bootstrap is made at the final type map with equal weights on every column, the same as quantizing
with no imatrix. The bootstrap only supplies activations for the real imatrix (build step 7), so it doesn't need to
be good. Never ship a quant made with this file.
"""
import glob, os, re, sys

import numpy as np

if os.environ.get("GGUF_PY"):
    sys.path.insert(0, os.environ["GGUF_PY"])
import gguf  # noqa: E402


def shards(first):
    pat = re.sub(r"-\d{5}-of-(\d{5})\.gguf$", r"-*-of-\1.gguf", first)
    return sorted(glob.glob(pat)) or [first]


src, out = sys.argv[1:3]
w = gguf.GGUFWriter(out, arch="imatrix")
w.add_type("imatrix")
w.add_array("imatrix.datasets", ["uniform-ones (bootstrap only)"])
w.add_uint32("imatrix.chunk_count", 1)
w.add_uint32("imatrix.chunk_size", 512)
n = 0
for f in shards(src):
    for t in gguf.GGUFReader(f).tensors:
        ne = [int(x) for x in t.shape]            # ggml order: ne0 = input columns
        if sum(1 for x in ne if x > 1) < 2 or not t.name.endswith(".weight"):
            continue
        n_in, n_mat = ne[0], (ne[2] if len(ne) > 2 else 1)
        w.add_tensor(t.name + ".in_sum2", np.ones((n_mat, n_in), dtype=np.float32))
        w.add_tensor(t.name + ".counts", np.ones((n_mat, 1), dtype=np.float32))
        n += 1
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(f"{out}: {n} entries")

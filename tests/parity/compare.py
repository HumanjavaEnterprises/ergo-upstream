"""compare.py REF_NPY LLAMA_BIN [--tol T] -> exit 1 if max abs diff > T or top-1 differs."""
import sys

import numpy as np

ref = np.load(sys.argv[1])
got = np.fromfile(sys.argv[2], dtype=np.float32)
tol = float(sys.argv[sys.argv.index("--tol") + 1]) if "--tol" in sys.argv else 1e-2
assert ref.shape == got.shape, (ref.shape, got.shape)
d = np.abs(ref - got)
p = np.exp(ref - ref.max()); p /= p.sum()
q = np.exp(got - got.max()); q /= q.sum()
kl = float(np.sum(p * (np.log(p + 1e-30) - np.log(q + 1e-30))))
top_ref, top_got = np.argsort(-ref)[:5], np.argsort(-got)[:5]
ok = d.max() <= tol and top_ref[0] == top_got[0]
print(f"max|d|={d.max():.3e} mean|d|={d.mean():.3e} KL={kl:.3e} logit-range={ref.min():.2f}..{ref.max():.2f} "
      f"top5 ref={top_ref.tolist()} llama={top_got.tolist()} -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)

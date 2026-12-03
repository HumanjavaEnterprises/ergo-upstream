#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""keep-nonexpert.py — copy every tensor except the routed experts out of an Ergo BF16 safetensors dir.

  keep-nonexpert.py SRC_DIR OUT_DIR [--shard-gb 10]

Routed experts = `layers.N.feed_forward.up_proj` / `down_proj` (fused [n_expert, ...]), ~1.08T params, ~2.1 TB.
Everything else (attention incl. all `wo`, shared expert, dense layer 0, norms, router, residual scales, embeddings,
output) is kept bit-for-bit, ~25B params, ~50 GB. Those are the tensors an edit to attention or the shared expert
touches, so the 2.2 TB source can be deleted while keeping the ability to re-edit and re-quantize them.
Config, tokenizer, LICENSE and other small files are copied. Writes a new model.safetensors.index.json, then
re-opens every output tensor and checks it equals the source (byte-equal).
"""
import json, os, re, shutil, sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

EXPERT = re.compile(r"layers\.\d+\.feed_forward\.(up_proj|down_proj)$")

src, out = sys.argv[1:3]
shard_bytes = int(float(sys.argv[sys.argv.index("--shard-gb") + 1]) * 1e9) if "--shard-gb" in sys.argv else int(10e9)
os.makedirs(out, exist_ok=True)
wm = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
keep = sorted(k for k in wm if not EXPERT.search(k))
drop = [k for k in wm if EXPERT.search(k)]
print(f"keep {len(keep)} tensors, drop {len(drop)} routed-expert tensors")

by_file = {}
for k in keep:
    by_file.setdefault(wm[k], []).append(k)

new_map, buf, buf_bytes, n_shard, total = {}, {}, 0, 0, 0
tmp_names = []


def flush():
    global buf, buf_bytes, n_shard
    if not buf:
        return
    n_shard += 1
    name = f"keep-{n_shard:05d}.safetensors"
    save_file(buf, os.path.join(out, name), metadata={"format": "pt"})
    for k in buf:
        new_map[k] = name
    tmp_names.append(name)
    buf, buf_bytes = {}, 0


for f in sorted(by_file):
    with safe_open(os.path.join(src, f), "pt") as h:
        for k in by_file[f]:
            t = h.get_tensor(k).contiguous()
            nb = t.numel() * t.element_size()
            if buf and buf_bytes + nb > shard_bytes:
                flush()
            buf[k] = t
            buf_bytes += nb
            total += nb
flush()

# final names model-0000X-of-0000N.safetensors
final = {}
for i, name in enumerate(tmp_names, 1):
    fn = f"model-{i:05d}-of-{len(tmp_names):05d}.safetensors"
    os.replace(os.path.join(out, name), os.path.join(out, fn))
    final[name] = fn
new_map = {k: final[v] for k, v in new_map.items()}
json.dump({"metadata": {"total_size": total, "dropped": "routed experts (feed_forward.up_proj/down_proj)"},
           "weight_map": dict(sorted(new_map.items()))}, open(os.path.join(out, "model.safetensors.index.json"), "w"),
          indent=2)

for fn in os.listdir(src):
    p = os.path.join(src, fn)
    if fn.endswith(".safetensors") or fn == "model.safetensors.index.json" or fn.startswith("."):
        continue
    (shutil.copytree if os.path.isdir(p) else shutil.copy2)(p, os.path.join(out, fn), **({"dirs_exist_ok": True} if os.path.isdir(p) else {}))

# verify
bad = 0
for k in keep:
    with safe_open(os.path.join(src, wm[k]), "pt") as a, safe_open(os.path.join(out, new_map[k]), "pt") as b:
        x, y = a.get_tensor(k), b.get_tensor(k)
        if x.dtype != y.dtype or x.shape != y.shape or not torch.equal(x.flatten().view(torch.uint8), y.flatten().view(torch.uint8)):
            print("MISMATCH", k)
            bad += 1
print(f"{out}: {len(keep)} tensors, {total/1e9:.1f} GB in {len(tmp_names)} shards; verify {'OK' if not bad else f'{bad} BAD'}")
sys.exit(1 if bad else 0)

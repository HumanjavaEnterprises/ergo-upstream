#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""rename-tensors.py: rename GGUF tensors in place, when the new name has the same length as the old one.

  rename-tensors.py OLD_SUBSTR NEW_SUBSTR FILE.gguf [FILE.gguf ...] [--dry-run]

Only the name bytes in the header change: no offsets move and no tensor data is touched. Used for the
upstream rename `ffn_post_norm_shexp` -> `ffn_post_shexp_norm` (ggml-org/llama.cpp#33485, renamed in review after
the snapshot this build was converted with). Re-reads every file afterwards and checks each name.
"""
import os, struct, sys

if os.environ.get("GGUF_PY"):
    sys.path.insert(0, os.environ["GGUF_PY"])
from gguf import GGUFReader

args = [a for a in sys.argv[1:] if a != "--dry-run"]
dry = "--dry-run" in sys.argv
old, new, files = args[0], args[1], args[2:]
assert len(old) == len(new), "same-length names only"
total = 0
for path in files:
    r = GGUFReader(path)
    hits = []
    for t in r.tensors:
        if old in t.name:
            off = t.field.offset
            n = struct.unpack_from("<Q", r.data, off)[0]
            assert n == len(t.name.encode()) and bytes(r.data[off + 8:off + 8 + n]).decode() == t.name, t.name
            hits.append((off + 8, t.name, t.name.replace(old, new)))
    del r
    if not dry and hits:
        with open(path, "r+b") as f:
            for pos, a, b in hits:
                f.seek(pos)
                f.write(b.encode())
    if not dry:
        names = {t.name for t in GGUFReader(path).tensors}
        assert all(b in names and a not in names for _, a, b in hits), f"verify failed: {path}"
    total += len(hits)
    print(f"{path}: {len(hits)} tensor(s) {'would be ' if dry else ''}renamed")
print(f"total {total}")

"""Verify Amazon's MXFP4 expert layout against the BF16 release, using HTTP Range reads (one expert, ~80 MB).

Decodes layers.L.feed_forward.up_proj expert E from Amazon-FMR/Ergo (MXFP4) with the PR's assumption
(gpt-oss layout: low nibble = even element, E2M1 LUT, E8M0 scale bias 127, packed [E, out, in/2]) and
compares it to the same expert in Amazon-FMR/Ergo-bf16 ([E, in, out]).
"""
import json, struct, sys, urllib.request

import numpy as np

L, E = int(sys.argv[1]) if len(sys.argv) > 1 else 1, int(sys.argv[2]) if len(sys.argv) > 2 else 0
META = sys.argv[3]
BASE = "https://huggingface.co/Amazon-FMR/{repo}/resolve/main/{file}"


def rng(repo, file, start, length):
    req = urllib.request.Request(BASE.format(repo=repo, file=file),
                                 headers={"Range": f"bytes={start}-{start + length - 1}", "User-Agent": "hf-range-check"})
    with urllib.request.urlopen(req) as r:
        data = r.read()
    assert len(data) == length, (len(data), length)
    return data


def header(repo, file):
    n = struct.unpack("<Q", rng(repo, file, 0, 8))[0]
    return json.loads(rng(repo, file, 8, n)), 8 + n


def tensor_slice(repo, name, idx):
    wm = json.load(open(f"{META}/{repo}.index.json"))["weight_map"]
    file = wm[name]
    h, base = header(repo, file)
    t = h[name]
    shape, (a, b) = t["shape"], t["data_offsets"]
    per = (b - a) // shape[0]  # bytes per expert (leading dim)
    return t["dtype"], shape, rng(repo, file, base + a + idx * per, per)


name = f"layers.{L}.feed_forward.up_proj"
dt_b, sh_b, raw_b = tensor_slice("Ergo-bf16", name, E)
dt_p, sh_p, raw_p = tensor_slice("Ergo", name, E)
dt_s, sh_s, raw_s = tensor_slice("Ergo", name + "_scale", E)
print(f"bf16 {dt_b} {sh_b} | packed {dt_p} {sh_p} | scale {dt_s} {sh_s}")

u16 = np.frombuffer(raw_b, dtype=np.uint16).astype(np.uint32) << 16
w_bf16 = u16.view(np.float32).reshape(sh_b[1], sh_b[2])          # [in, out]

packed = np.frombuffer(raw_p, dtype=np.uint8).reshape(sh_p[1], sh_p[2])   # [out, in/2]
scale = np.frombuffer(raw_s, dtype=np.uint8).reshape(sh_s[1], sh_s[2])    # [out, in/32]
LUT = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


def decode(low_first: bool):
    lo, hi = packed & 0x0F, packed >> 4
    codes = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.uint8)
    codes[:, 0::2], codes[:, 1::2] = (lo, hi) if low_first else (hi, lo)
    vals = LUT[codes].reshape(codes.shape[0], -1, 32) * np.exp2(scale.astype(np.float32) - 127)[..., None]
    return vals.reshape(codes.shape[0], -1).T                         # [in, out]


for low_first in (True, False):
    d = decode(low_first)
    if d.shape != w_bf16.shape:
        print("shape mismatch", d.shape, w_bf16.shape); sys.exit(2)
    err = np.abs(d - w_bf16)
    rel = np.linalg.norm(d - w_bf16) / np.linalg.norm(w_bf16)
    exact = np.mean(d == w_bf16)
    corr = np.corrcoef(d.ravel(), w_bf16.ravel())[0, 1]
    print(f"low_nibble_first={low_first}: exact={exact:.4%} rel_err={rel:.3e} corr={corr:.5f} max|d|={err.max():.3e}")

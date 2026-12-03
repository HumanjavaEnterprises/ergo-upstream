#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""make-typemap.py — the Ergo one-card type map, written from config.json (no reference quant exists to copy).

  make-typemap.py CONFIG.json [--up IQ1_M] [--down IQ2_XXS] [--boost IQ2_XXS] [--boost-layers 1,2,3,62,63]
                  [--check MODEL-BF16-00001-of-N.gguf] > ergo-typemap.txt

One anchored `^name$=type` line for every tensor with 2+ dimensions, for `llama-quantize --tensor-type-file`.
Non-expert weights are Q8_0. That keeps quality, and Q8_0 ignores the imatrix, so an edited build can
re-quantize the edited attn_output tensors in Python bit-exactly. Routers, per-expert output norms, norms and scales
stay F32. Routed experts get --up / --down, or --boost on the listed layers. The size estimate goes to stderr.
--check verifies that the map covers every 2-D+ tensor in a real GGUF with no extra lines (exit 1 otherwise).
"""
import argparse, glob, json, os, re, sys

BPW = {"F32": 32, "BF16": 16, "Q8_0": 8.5, "Q6_K": 6.5625, "Q5_K": 5.5, "Q4_K": 4.5, "IQ4_XS": 4.25,
       "Q3_K": 3.4375, "Q2_K": 2.625, "IQ3_XXS": 3.0625, "IQ2_S": 2.5, "IQ2_XS": 2.3125, "IQ2_XXS": 2.0625,
       "IQ1_M": 1.75, "IQ1_S": 1.5625}


def plan(c, a):
    H, L, E = c["hidden_size"], c["num_hidden_layers"], c["num_experts"]
    hd, nq, nkv = c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"]
    ff, sh, d0, V = c["moe_intermediate_size"], c["shared_intermediate_size"], c["first_dense_intermediate_size"], c["vocab_size"]
    nd = c.get("num_dense_blocks", 1)
    boost = {int(x) for x in a.boost_layers.split(",") if x}
    rows = [("token_embd.weight", "Q8_0", V * H, "embd"), ("output.weight", "Q8_0", V * H, "embd")]
    for i in range(L):
        b = f"blk.{i}."
        rows += [(b + "attn_qkv.weight", "Q8_0", H * (nq + 2 * nkv) * hd, "attn"),
                 (b + "attn_output.weight", "Q8_0", nq * hd * H, "attn")]
        if i < nd:
            rows += [(b + "ffn_up.weight", "Q8_0", H * d0, "dense"), (b + "ffn_down.weight", "Q8_0", H * d0, "dense")]
            continue
        up, down = (a.boost, a.boost) if i in boost else (a.up, a.down)
        rows += [(b + "ffn_up_exps.weight", up, E * H * ff, "exps"), (b + "ffn_down_exps.weight", down, E * H * ff, "exps"),
                 (b + "ffn_up_shexp.weight", "Q8_0", H * sh, "shexp"), (b + "ffn_down_shexp.weight", "Q8_0", H * sh, "shexp"),
                 (b + "ffn_gate_inp.weight", "F32", E * H, "router"), (b + "ffn_post_exp_norm.weight", "F32", E * H, "norm")]
    return rows


def gguf_2d(first):
    if os.environ.get("GGUF_PY"):
        sys.path.insert(0, os.environ["GGUF_PY"])
    import gguf
    pat = re.sub(r"-\d{5}-of-(\d{5})\.gguf$", r"-*-of-\1.gguf", first)
    out = set()
    for f in sorted(glob.glob(pat)) or [first]:
        out |= {t.name for t in gguf.GGUFReader(f).tensors if sum(1 for x in t.shape if x > 1) >= 2}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--up", default="IQ1_M")
    p.add_argument("--down", default="IQ2_XXS")
    p.add_argument("--boost", default="IQ2_XXS")
    p.add_argument("--boost-layers", default="1,2,3,62,63")
    p.add_argument("--check")
    a = p.parse_args()
    a.up, a.down, a.boost = a.up.upper(), a.down.upper(), a.boost.upper()
    rows = plan(json.load(open(a.config)), a)
    for t in {a.up, a.down, a.boost}:
        assert t in BPW, f"unknown type {t}"
    if a.check:
        want, have = {r[0] for r in rows}, gguf_2d(a.check)
        miss, extra = sorted(have - want), sorted(want - have)
        for n in miss:
            print("NOT IN MAP:", n, file=sys.stderr)
        for n in extra:
            print("NOT IN GGUF:", n, file=sys.stderr)
        print(f"check: {len(have)} tensors in GGUF, {len(miss)} missing, {len(extra)} extra", file=sys.stderr)
        sys.exit(1 if miss or extra else 0)
    tot = {}
    for name, ty, n, grp in rows:
        print(f"^{re.escape(name)}$={ty.lower()}")
        tot[grp] = tot.get(grp, 0) + n * BPW[ty] / 8 / 2**30
    pe = sum(n for _, _, n, g in rows if g == "exps")
    print(" | ".join(f"{g} {v:.1f}" for g, v in sorted(tot.items())) + " GiB", file=sys.stderr)
    print(f"total {sum(tot.values()):.1f} GiB; experts {tot['exps']:.1f} GiB at {tot['exps'] * 8 * 2**30 / pe:.3f} bpw; "
          f"non-expert {sum(tot.values()) - tot['exps']:.1f} GiB", file=sys.stderr)


if __name__ == "__main__":
    main()

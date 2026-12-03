"""Build a tiny random Ergo checkpoint in the NATIVE Amazon-FMR layout (names as in the real index.json).

usage: make_tiny.py OUT_DIR [--mxfp4] [--seed N]
Writes config.json, model.safetensors, tokenizer.model, and ref.pt (the in-memory transformers model's state).
"""
import argparse, json, math, os, re, sys

import numpy as np
import sentencepiece as spm
import torch
from safetensors.torch import save_file
from transformers import ErgoConfig, ErgoForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--mxfp4", action="store_true")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--corpus", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.manual_seed(a.seed)

# --- tokenizer: tiny sentencepiece with the real special ids (pad 0, eos 1, bos 2) ---
spm.SentencePieceTrainer.train(
    input=a.corpus, model_prefix=os.path.join(a.out, "tokenizer"), vocab_size=512, model_type="unigram",
    pad_id=0, eos_id=1, bos_id=2, unk_id=3, byte_fallback=True, character_coverage=1.0, minloglevel=2,
)
os.remove(os.path.join(a.out, "tokenizer.vocab"))

cfg = {
    "architectures": ["ErgoForCausalLM"], "model_type": "ergo",
    "bos_token_id": 2, "eos_token_id": 1, "pad_token_id": 0,
    "vocab_size": 512, "hidden_size": 256, "head_dim": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
    "num_hidden_layers": 8, "num_dense_blocks": 1, "first_dense_intermediate_size": 512,
    "intermediate_size": 128, "moe_intermediate_size": 128, "shared_intermediate_size": 256,
    "num_experts": 16, "num_experts_per_tok": 4, "moe_routed_scaling_factor": math.sqrt(8),
    "moe_expert_output_rms_norm": True, "moe_latent_size": 0, "moe_load_balance_strategy": "deepseek",
    "moe_routing_method": "sigmoid_topk",
    "global_attention_every_n_layers": 4, "global_attention_scale": None, "local_attention_window": 16,
    "max_position_embeddings": 4096, "rms_norm_eps": 1e-12, "rope_theta": 1000000.0,
    "source_tp_size": 1, "tie_word_embeddings": False, "torch_dtype": "float32",
}
if a.mxfp4:
    cfg["quantization_config"] = {"quant_method": "mxfp4"}

model = ErgoForCausalLM(ErgoConfig(**{k: v for k, v in cfg.items() if k != "quantization_config"})).float().eval()

# randomise EVERYTHING (default init leaves norms = 1 / biases = 0, which hides bugs)
with torch.no_grad():
    for n, p in list(model.named_parameters()) + list(model.named_buffers()):
        if not p.is_floating_point() or "inv_freq" in n:
            continue
        if n.endswith("e_score_correction_bias"):
            p.copy_(torch.randn_like(p) * 0.5)
        elif "residual_gate" in n:
            p.copy_(torch.randn_like(p))
        elif re.search(r"(norm|layernorm)\.weight$", n) or "post_expert_norm" in n:
            p.copy_(1.0 + 0.3 * torch.randn_like(p))
        elif p.dim() >= 2:
            fan_in = p.shape[-1] if "experts." not in n else p.shape[-2]
            p.copy_(torch.randn_like(p) / math.sqrt(fan_in))

# --- reverse transformers' conversion_mapping["ergo"] to native names ---
RULES = [  # (pattern, replacement, transpose)
    (r"^model\.embed_tokens\.weight$", "tok_embeddings.weight", False),
    (r"^model\.norm\.weight$", "norm.weight", False),
    (r"^lm_head\.weight$", "output.weight", False),
    (r"\.input_layernorm\.weight$", ".attention_norm.weight", False),
    (r"\.post_attention_layernorm\.weight$", ".post_attention_norm.weight", False),
    (r"\.pre_feedforward_layernorm\.weight$", ".ffn_norm.weight", False),
    (r"\.post_feedforward_layernorm\.weight$", ".post_ffn_norm.weight", False),
    (r"\.attention_residual_gate\.weight$", ".post_attention_residual.scale", False),
    (r"\.feedforward_residual_gate\.weight$", ".post_ffn_residual.scale", False),
    (r"\.self_attn\.qkv_proj\.weight$", ".attention.wqkv.weight", False),
    (r"\.self_attn\.o_proj\.weight$", ".attention.wo.weight", False),
    (r"\.self_attn\.q_norm\.weight$", ".attention.q_norm.weight", False),
    (r"\.self_attn\.k_norm\.weight$", ".attention.k_norm.weight", False),
    (r"\.mlp\.gate\.linear\.weight$", ".feed_forward.gate_kernel", True),
    (r"\.mlp\.gate\.e_score_correction_bias$", ".feed_forward.router_bias", False),
    (r"\.mlp\.experts\.up_proj$", ".feed_forward.up_proj", False),
    (r"\.mlp\.experts\.down_proj$", ".feed_forward.down_proj", False),
    (r"\.mlp\.experts\.post_expert_norm\.weight$", ".feed_forward.expert_output_norm.scale", False),
    (r"\.mlp\.shared_experts\.up_proj\.weight$", ".feed_forward.shared_up_proj", True),
    (r"\.mlp\.shared_experts\.down_proj\.weight$", ".feed_forward.shared_down_proj", True),
    (r"\.mlp\.shared_experts\.norm\.weight$", ".feed_forward.shared_expert_output_norm.scale", False),
    (r"\.mlp\.up_proj\.weight$", ".feed_forward.up.weight", False),
    (r"\.mlp\.down_proj\.weight$", ".feed_forward.down.weight", False),
]

E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])


def to_mxfp4(w: torch.Tensor):
    """[E, in, out] float -> packed [E, out, in/2] uint8 + scale [E, out, in/32] uint8 (E8M0), gpt-oss layout.
    Returns (packed, scale, dequantised [E, in, out]) so the reference model can use the exact same values."""
    wt = w.transpose(1, 2).contiguous()  # [E, out, in]
    E, O, I = wt.shape
    blk = wt.reshape(E, O, I // 32, 32)
    amax = blk.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    exp = torch.floor(torch.log2(amax / 6.0)).clamp(-127, 127)
    exp = torch.where(amax / 2 ** exp > 6.0, exp + 1, exp)
    scaled = blk / 2 ** exp
    pos = E2M1[:8]
    idx = (scaled.abs().unsqueeze(-1) - pos).abs().argmin(-1)  # nearest magnitude
    idx = idx + 8 * (scaled < 0).long()
    deq = (E2M1[idx] * 2 ** exp).reshape(E, O, I)
    codes = idx.reshape(E, O, I).to(torch.uint8)
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()  # low nibble = even index
    scale = (exp.squeeze(-1) + 127).to(torch.uint8).contiguous()
    return packed, scale, deq.transpose(1, 2).contiguous()


sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
native = {}
for name, t in sd.items():
    out, tr = name, False
    for pat, rep, t_ in RULES:
        if re.search(pat, out):
            out, tr = re.sub(pat, rep, out), t_
            break
    else:
        sys.exit(f"unmapped tensor {name}")
    out = out.replace("model.layers.", "layers.")
    if a.mxfp4 and re.search(r"\.feed_forward\.(up|down)_proj$", out):
        packed, scale, deq = to_mxfp4(t)
        native[out] = packed
        native[out + "_scale"] = scale
        sd[name] = deq  # the reference uses the dequantised values
        continue
    native[out] = (t.t() if tr else t).contiguous()

save_file(native, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2)
torch.save(sd, os.path.join(a.out, "ref.pt"))
print(f"wrote {len(native)} tensors to {a.out}")

"""Reference last-token logits from transformers for the token ids llama-debug used.

usage: ref_logits.py MODEL_DIR TOKENS_BIN OUT_NPY [--from-pretrained]
Default: build the model from config + ref.pt (the exact in-memory weights, dequantised if mxfp4).
--from-pretrained: load the NATIVE checkpoint through transformers' own conversion mapping instead
(non-mxfp4 only), which checks make_tiny's reverse name mapping.
"""
import json, sys

import numpy as np
import torch
from transformers import ErgoConfig, ErgoForCausalLM

d, tok_bin, out = sys.argv[1:4]
cfg = json.load(open(f"{d}/config.json"))
cfg.pop("quantization_config", None)
if "--from-pretrained" in sys.argv:
    model = ErgoForCausalLM.from_pretrained(d, dtype=torch.float32)
else:
    model = ErgoForCausalLM(ErgoConfig(**cfg)).float()
    missing, unexpected = model.load_state_dict(torch.load(f"{d}/ref.pt"), strict=False)
    missing = [m for m in missing if "inv_freq" not in m]
    assert not missing and not unexpected, (missing, unexpected)
model.eval()
ids = torch.from_numpy(np.fromfile(tok_bin, dtype=np.int32).astype(np.int64))[None]
with torch.no_grad():
    logits = model(ids, use_cache=False).logits[0, -1].float().numpy()
np.save(out, logits)
print(f"{ids.shape[1]} tokens -> logits {logits.shape}")

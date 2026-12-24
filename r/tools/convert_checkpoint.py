# SPDX-License-Identifier: Apache-2.0
"""Convert a kogumo model.pt checkpoint to model.safetensors.

Usage: python convert_checkpoint.py model.pt model.safetensors
Strips .sdpa.query_scaling. to .query_scaling. exactly as the Python
loader in kogumo/model.py does. Upload the result to the tier repo
Nanite-Labs/nanites-kogumo-<tier>-tabular as model.safetensors.
"""
import sys
import torch
from safetensors.torch import save_file

src, dst = sys.argv[1], sys.argv[2]
ckpt = torch.load(src, map_location="cpu", weights_only=True)
state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
state = {
    k.replace(".sdpa.query_scaling.", ".query_scaling."): v.detach().clone().contiguous()
    for k, v in state.items()
}
meta = {}
if isinstance(ckpt, dict):
    for key in ("config", "num_quantiles"):
        if key in ckpt:
            meta[key] = str(ckpt[key])
save_file(state, dst, metadata=meta)
print(f"wrote {dst}: {len(state)} tensors, metadata {meta}")

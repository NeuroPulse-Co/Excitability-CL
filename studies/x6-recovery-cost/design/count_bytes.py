"""Parameter, BN, low-rank and activation sizes behind design/BOUND.md. Run from the repo root."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch
from torch import nn
from exccl.resnet import ReducedResNet18

def stage_of(name):
    if name.startswith(("conv1", "bn1")): return "stem"
    if name.startswith("blocks."):
        i = int(name.split(".")[1]); return f"stage{i//2+1}"
    return "head"

out = {}
for nf in (20, 32):
    m = ReducedResNet18(n_heads=1, nf=nf)
    st = {}
    lowrank = {4: {}, 8: {}}
    bn_aff = {}; bn_stats = {}
    for n, p in m.named_parameters():
        s = stage_of(n); st[s] = st.get(s, 0) + p.numel()
        if p.dim() == 1 and "heads" not in n:
            bn_aff[s] = bn_aff.get(s, 0) + p.numel()
        if p.dim() == 4:
            o, i = p.shape[0], p.shape[1] * p.shape[2] * p.shape[3]
            for r in lowrank:
                lowrank[r][s] = lowrank[r].get(s, 0) + min(r * (o + i), o * i)
    for n, b in m.named_buffers():
        if "running" in n:
            s = stage_of(n); bn_stats[s] = bn_stats.get(s, 0) + b.numel()
    body = sum(v for k, v in st.items() if k != "head")
    # activation sizes for latent replay (per image), CIFAR 32x32
    acts = {"stem/stage1 out": nf * 32 * 32, "stage2 out": 2 * nf * 16 * 16, "stage3 out": 4 * nf * 8 * 8,
            "stage4 out (pre-pool)": 8 * nf * 4 * 4, "pooled features": 8 * nf}
    out[nf] = dict(params_by_stage=st, body=body, bn_affine=bn_aff, bn_stats=bn_stats,
                   lowrank_r4=lowrank[4], lowrank_r8=lowrank[8], acts=acts)
print(json.dumps(out, indent=1))

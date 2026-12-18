# ruff: noqa
# Research script of lane m18/matchers (2026-12-17): not shipped, not wired; writes to the lane's scratch only.
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="2"
import torch, collections
import os; p = os.path.join(os.environ["DBM_SCRATCH"], "models", "loma", "commercial_loma_B.pt")
sd = torch.load(p, map_location="cpu", weights_only=True)
print(type(sd), len(sd))
if not isinstance(sd, dict) or not all(isinstance(v, torch.Tensor) for v in sd.values()):
    print(list(sd.keys())[:20])
c = collections.Counter(k.split(".")[0] for k in sd)
print(c)
c2 = collections.Counter(".".join(k.split(".")[:2]) for k in sd if k.startswith("_"))
print(c2)
print(sum(v.numel() for v in sd.values())/1e6, "M params")
c3 = collections.Counter(".".join(k.split(".")[:4]) for k in sd if k.startswith("_descriptor.encoder"))
print(list(c3.items())[:30])
print([k for k in sd if k.startswith("_descriptor.encoder")][:5])

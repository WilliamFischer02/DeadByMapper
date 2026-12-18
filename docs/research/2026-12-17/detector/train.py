# ruff: noqa
# Research script of lane m20/detector (2026-12-17); runs in a scratch torch venv (see ../detector.md), not part of the app.
"""Train RF-DETR Nano on a COCO folder made by build_coco.py, with IGNORE boxes in the loss.

The "ignore" category never becomes a target: before matching, its boxes are taken out of the targets; in the
classification loss every UNMATCHED query whose predicted box lies mostly (>= 0.7) inside an ignore box gets no
negative loss (its logits are replaced by a constant). So the own character / HUD / uncertain teacher boxes neither
teach "object" nor "background" - the input picture is never blacked out.

usage: train.py <dataset_dir> <out_dir> [--epochs N] [--bs B] [--resume ckpt]"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import torch  # noqa: E402

from common import below_normal, game_running  # noqa: E402

IGNORE_IOA = 0.7
_ignore_label = {"v": -1}
_stats = {"calls": 0, "masked": 0, "queries": 0}


def _cxcywh_to_xyxy(b):
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)


def patch_criterion():
    from rfdetr.models import criterion as cr

    orig_forward = cr.SetCriterion.forward
    orig_labels = cr.SetCriterion.loss_labels

    def forward(self, outputs, targets, num_boxes=None):
        lab = _ignore_label["v"]
        new = []
        for t in targets:
            m = t["labels"] == lab
            t2 = dict(t)
            t2["ignore"] = t["boxes"][m]
            for k in ("labels", "boxes", "area", "iscrowd"):
                if k in t and torch.is_tensor(t[k]) and len(t[k]) == len(m):
                    t2[k] = t[k][~m]
            new.append(t2)
        return orig_forward(self, outputs, new, num_boxes)

    def loss_labels(self, outputs, targets, indices, num_boxes, log=True, matched_targets=None):
        ign = [t.get("ignore") for t in targets]
        if any(i is not None and len(i) for i in ign):
            logits = outputs["pred_logits"]
            pb = _cxcywh_to_xyxy(outputs["pred_boxes"].detach())  # B x Q x 4
            mask = torch.zeros(logits.shape[:2], dtype=torch.bool, device=logits.device)
            for b, r in enumerate(ign):
                if r is None or not len(r):
                    continue
                rr = _cxcywh_to_xyxy(r)  # K x 4
                p = pb[b][:, None, :]
                ix = (torch.minimum(p[..., 2], rr[None, :, 2]) - torch.maximum(p[..., 0], rr[None, :, 0])).clamp(min=0)
                iy = (torch.minimum(p[..., 3], rr[None, :, 3]) - torch.maximum(p[..., 1], rr[None, :, 1])).clamp(min=0)
                area = ((p[..., 2] - p[..., 0]) * (p[..., 3] - p[..., 1])).clamp(min=1e-6)
                mask[b] = (ix * iy / area).amax(1) >= IGNORE_IOA
            if matched_targets is None:
                bi, si = self._get_src_permutation_idx(indices)
            else:
                bi, si = matched_targets.source_indices
            mask[bi, si] = False
            _stats["calls"] += 1
            _stats["masked"] += int(mask.sum())
            _stats["queries"] += int(mask.numel())
            if _stats["calls"] in (1, 10, 100, 1000):
                print(f"ignore: {_stats}", flush=True)
            const = torch.full_like(logits, -20.0).detach()
            outputs = {**outputs, "pred_logits": torch.where(mask[..., None], const, logits)}
        return orig_labels(self, outputs, targets, indices, num_boxes, log=log, matched_targets=matched_targets)

    cr.SetCriterion.forward = forward
    cr.SetCriterion.loss_labels = loss_labels


def ignore_label_of(dataset: Path) -> int:
    d = json.loads((dataset / "train" / "_annotations.coco.json").read_text())
    used = {a["category_id"] for a in d["annotations"]}
    kept = [c for c in d["categories"] if c["id"] in used]
    return [c["name"] for c in kept].index("ignore")


def watchdog(limit_s: float) -> None:
    """Every 30 s: the game runs -> stop at once; the GPU turn is over -> stop (the last epoch's checkpoint stays)."""
    import threading

    t0 = time.time()

    def loop():
        while True:
            time.sleep(30)
            if game_running():
                print("WATCHDOG: the game runs, stopping", flush=True)
                os._exit(3)
            if time.time() - t0 > limit_s:
                print("WATCHDOG: GPU turn over, stopping", flush=True)
                os._exit(4)

    threading.Thread(target=loop, daemon=True).start()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--limit-min", type=float, default=38.0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    below_normal()
    torch.set_num_threads(2)
    watchdog(a.limit_min * 60)
    ds = Path(a.dataset)
    _ignore_label["v"] = ignore_label_of(ds)
    print("ignore label", _ignore_label["v"], flush=True)
    patch_criterion()
    from rfdetr import RFDETRNano

    model = RFDETRNano(
        pretrain_weights=str(Path(__file__).resolve().parents[3] / "models" / "rf-detr-nano" / "rf-detr-nano.pth")
    )
    t0 = time.time()
    kw = dict(
        dataset_dir=str(ds),
        output_dir=a.out,
        epochs=a.epochs,
        batch_size=a.bs,
        grad_accum_steps=a.accum,
        lr=a.lr,
        num_workers=2,
        checkpoint_interval=1,
        tensorboard=False,
        progress_bar=None,
        device=a.device,
    )
    if a.resume:
        kw["resume"] = a.resume
    model.train(**kw)
    print(f"trained in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

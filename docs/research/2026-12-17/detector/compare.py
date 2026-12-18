# ruff: noqa
# Research script of lane m20/detector (2026-12-17); runs in a scratch torch venv (see ../detector.md), not part of the app.
"""ONNX vs torch on N pictures: same preprocessing (the learner's: squash to 384, ImageNet mean/std), raw outputs compared,
and the decoded generator boxes (>= thr) compared in pixels at 640 px.

usage: compare.py <checkpoint.pth> <model.onnx> <ids.txt> [--n 50] [--thr 0.3]"""

import argparse
import sys

import numpy as np
import torch

from common import load

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def prep(img):
    import cv2

    x = cv2.resize(img, (384, 384), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].astype(np.float32) / 255.0
    x = (x - np.asarray(MEAN, np.float32)) / np.asarray(STD, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def boxes(dets, logits, w, h, thr):
    p = 1 / (1 + np.exp(-logits[:, 0]))
    out = []
    for q in np.where(p >= thr)[0]:
        cx, cy, bw, bh = dets[q]
        out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h, p[q]))
    return sorted(out, key=lambda b: -b[4])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("onnx")
    ap.add_argument("ids")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--thr", type=float, default=0.3)
    a = ap.parse_args()
    torch.set_num_threads(2)
    import onnxruntime as ort
    from rfdetr import RFDETRNano

    m = RFDETRNano(pretrain_weights=a.ckpt, device="cpu")
    net = m.model.model.eval()
    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    ids = [line.strip() for line in open(a.ids) if line.strip()][: a.n]
    worst_logit, worst_box, worst_px, same = 0.0, 0.0, 0.0, 0
    for pid in ids:
        img = load(pid)
        h, w = img.shape[:2]
        x = prep(img)
        with torch.no_grad():
            o = net(torch.from_numpy(x))
        td, tl = o["pred_boxes"][0].numpy(), o["pred_logits"][0].numpy()
        od, ol = sess.run(None, {"input": x})
        od, ol = od[0], ol[0]
        worst_logit = max(worst_logit, float(np.abs(tl - ol[:, : tl.shape[1]]).max()))
        worst_box = max(worst_box, float(np.abs(td - od).max()))
        bt, bo = boxes(td, tl, w, h, a.thr), boxes(od, ol, w, h, a.thr)
        if len(bt) == len(bo):
            same += 1
            for p, q in zip(bt, bo, strict=True):
                worst_px = max(worst_px, max(abs(p[i] - q[i]) for i in range(4)))
    print(
        f"{len(ids)} pictures: max |logit diff| {worst_logit:.4f}, max |box diff| {worst_box:.5f} (fraction), "
        f"same number of boxes >= {a.thr} in {same}/{len(ids)}, max corner diff {worst_px:.3f} px"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

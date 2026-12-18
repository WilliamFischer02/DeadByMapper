# ruff: noqa
# Research script of lane m20/detector (2026-12-17); runs in a scratch torch venv (see ../detector.md), not part of the app.
"""Export a trained RF-DETR Nano checkpoint to ONNX and describe its inputs/outputs.

usage: export.py <checkpoint.pth> <out_dir> [--res 384]"""

import argparse
import sys
from pathlib import Path

import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    a = ap.parse_args()
    torch.set_num_threads(2)
    from rfdetr import RFDETRNano

    model = RFDETRNano(pretrain_weights=a.ckpt, device="cpu")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    model.export(output_dir=a.out, verbose=False)
    import onnxruntime as ort

    for f in Path(a.out).glob("*.onnx"):
        s = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"])
        print(f, f.stat().st_size / 1e6, "MB")
        for i in s.get_inputs():
            print(" in ", i.name, i.shape, i.type)
        for o in s.get_outputs():
            print(" out", o.name, o.shape, o.type)
    return 0


if __name__ == "__main__":
    sys.exit(main())

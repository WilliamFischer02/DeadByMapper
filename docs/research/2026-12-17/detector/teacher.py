# ruff: noqa
# Research script of lane m20/detector (2026-12-17); runs in a scratch torch venv (see ../detector.md), not part of the app.
"""Run a zero-shot teacher (Grounding DINO or OWLv2) on a list of pictures; write raw boxes (pixels) to a jsonl.

usage: teacher.py <gdino|owl> <ids.txt> <out.jsonl> [--device cuda] [--thr 0.2]
Each output line: {"id", "w", "h", "boxes": [[x0,y0,x1,y1,score,cls], ...]} (cls index into PROMPTS keys)."""

import argparse
import json
import os
import sys
import time

from common import CLASSES, D, below_normal, game_running, load

import cv2
import torch
from PIL import Image

S = D.parents[1]
MODELS = S / "models"
# One or more phrases per class; the best-scoring phrase decides. Prompt words describe the game objects as they look.
PROMPTS = {
    "generator": ["generator", "engine machine"],
    "hook": ["meat hook on a pole"],
    "pallet": ["wooden pallet"],
    "window": ["window frame"],
    "locker": ["metal locker"],
    "exit_gate": ["large metal gate"],
    "chest": ["wooden chest"],
    "totem": ["bone totem with skulls"],
}


RAW = bool(os.environ.get("TEACHER_RAW"))
if os.environ.get("TEACHER_PROMPTS"):
    PROMPTS = json.loads(open(os.environ["TEACHER_PROMPTS"]).read())


def phrases():
    """(class index, phrase); with TEACHER_RAW the 'class' is the phrase's own index (to compare phrases)."""
    if RAW:
        return [(k, p) for k, p in enumerate(p for c in CLASSES for p in PROMPTS[c])]
    out = []
    for ci, c in enumerate(CLASSES):
        for p in PROMPTS[c]:
            out.append((ci, p))
    return out


def run_gdino(ids, out, device, thr, bs):
    """All phrases in ONE prompt; each query is given the phrase whose tokens score highest (the stock post-processing
    glues neighbouring phrases together: "generator engine machine")."""
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    path = str(MODELS / "grounding-dino-base")
    proc = AutoProcessor.from_pretrained(path)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(path).to(device).eval()
    ph = phrases()
    text = " . ".join(p for _c, p in ph) + " ."
    ids0 = proc.tokenizer(text)["input_ids"]
    dot = proc.tokenizer.convert_tokens_to_ids(".")
    spans, start = [], 1
    for k, t in enumerate(ids0):
        if t == dot:
            spans.append((start, k))
            start = k + 1
    assert len(spans) == len(ph), (len(spans), len(ph))
    cls_of = torch.tensor([c for c, _p in ph], device=device)

    def batch(imgs):
        inputs = proc(images=imgs, text=[text] * len(imgs), return_tensors="pt", padding=True).to(device)
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=device == "cuda", dtype=torch.float16):
            o = model(**inputs)
        prob = o.logits.float().sigmoid()  # B x Q x T
        per = torch.stack([prob[:, :, a:b].amax(-1) for a, b in spans], -1)  # B x Q x P
        best, pi = per.max(-1)
        res = []
        for k, im in enumerate(imgs):
            keep = best[k] >= thr
            bx = o.pred_boxes[k][keep].float()
            w, h = im.width, im.height
            xyxy = torch.stack(
                [
                    (bx[:, 0] - bx[:, 2] / 2) * w,
                    (bx[:, 1] - bx[:, 3] / 2) * h,
                    (bx[:, 0] + bx[:, 2] / 2) * w,
                    (bx[:, 1] + bx[:, 3] / 2) * h,
                ],
                -1,
            ).clamp(min=0)
            xyxy[:, 2].clamp_(max=w)
            xyxy[:, 3].clamp_(max=h)
            res.append(
                [
                    [*[round(v, 1) for v in b], round(float(s), 3), int(c)]
                    for b, s, c in zip(xyxy.tolist(), best[k][keep].tolist(), cls_of[pi[k][keep]].tolist(), strict=True)
                ]
            )
        return res

    return _loop(ids, out, device, thr, bs, batch)


def run_owl(ids, out, device, thr, bs):
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    path = str(MODELS / "owlv2-base")
    proc = Owlv2Processor.from_pretrained(path)
    model = Owlv2ForObjectDetection.from_pretrained(path).to(device).eval()
    ph = phrases()
    texts = [p for _c, p in ph]

    def batch(imgs):
        inputs = proc(text=[texts] * len(imgs), images=imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            o = model(**inputs)
        # OWLv2 pads to a square: target size is the padded square of the longer side.
        sizes = torch.tensor([[max(im.size)] * 2 for im in imgs], device=device)
        post = proc.post_process_grounded_object_detection(o, threshold=thr, target_sizes=sizes)
        res = []
        for p in post:
            res.append(
                [
                    [*[round(v, 1) for v in b], round(s, 3), ph[int(lb)][0]]
                    for b, s, lb in zip(p["boxes"].tolist(), p["scores"].tolist(), p["labels"].tolist(), strict=True)
                ]
            )
        return res

    return _loop(ids, out, device, thr, bs, batch)


def _loop(ids, out, device, thr, bs, fn):
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text().splitlines() if line.strip()}
    todo = [i for i in ids if i not in done]
    t0, n = time.time(), 0
    with out.open("a") as f:
        for s in range(0, len(todo), bs):
            if s % (bs * 20) == 0 and game_running():
                print("the game runs: stopping", flush=True)
                return 2
            chunk = todo[s : s + bs]
            arrs = [load(i) for i in chunk]
            imgs = [Image.fromarray(cv2.cvtColor(a, cv2.COLOR_BGR2RGB)) for a in arrs]
            res = fn(imgs)
            for i, a, r in zip(chunk, arrs, res, strict=True):
                f.write(json.dumps({"id": i, "w": a.shape[1], "h": a.shape[0], "boxes": r}) + "\n")
            n += len(chunk)
            if n % (bs * 25) < bs:
                f.flush()
                print(f"{n}/{len(todo)} {n / (time.time() - t0):.2f} pic/s", flush=True)
    print(f"done {n} in {time.time() - t0:.0f} s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("teacher", choices=["gdino", "owl"])
    ap.add_argument("ids")
    ap.add_argument("out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--thr", type=float, default=0.2)
    ap.add_argument("--bs", type=int, default=4)
    a = ap.parse_args()
    below_normal()
    torch.set_num_threads(2)
    ids = [line.strip() for line in open(a.ids) if line.strip()]
    fn = run_gdino if a.teacher == "gdino" else run_owl
    return fn(
        ids,
        D / a.out if not a.out.startswith(("C:", "/")) else __import__("pathlib").Path(a.out),
        a.device,
        a.thr,
        a.bs,
    )


if __name__ == "__main__":
    sys.exit(main())

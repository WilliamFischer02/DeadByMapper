# ruff: noqa
# Research script of lane m17/fixed (2026-12-16): not shipped, not wired; reads recordings read-only, writes to the lane's scratch only.
"""Per new trial: index (m14 index.py rules), features (m14 features.py recipe), route (m15 routes.py). Out: feats/<sid>.npz, frames/<sid>_<id>.jpg, tr/<key>.json"""
from fcommon import *
import numpy as np
sys.path.insert(0, str(LM))
from deadbymapper.learning.session import SessionData
from deadbymapper.localization.track import K_BACK, K_FWD, K_LEFT, K_RIGHT, TrackSamples, integrate
from deadbymapper.ui.playback import safe_video_windows, blacken, name_mask_rects, recorded_hud_scales
BAD = {"downed", "carried", "hooked", "dead", "escaped", "sacrificed"}
MOVE = K_FWD | K_BACK | K_LEFT | K_RIGHT
BREAKS = {"carried", "hooked"}
W, H = 640, 360
MASK_RECTS = [(0.0, 0.28, 0.27, 1.0), (0.36, 0.28, 0.72, 1.0), (0.80, 0.62, 1.0, 1.0), (0.80, 0.0, 1.0, 0.10),
              (0.92, 0.38, 1.0, 0.62), (0.0, 0.0, 1.0, 0.02), (0.0, 0.98, 1.0, 1.0), (0.78, 0.0, 1.0, 0.17)]
def to169(img):
    h, w = img.shape[:2]; hh = int(round(w * 9 / 16))
    return img[(h-hh)//2:(h-hh)//2+hh] if h > hh + 4 else img
def bad_intervals(items, a, b):
    st = sorted((int(i["t_ns"]), str(i.get("status"))) for i in items if i.get("kind") == "status" and i.get("t_ns"))
    out = []
    for k, (t, s) in enumerate(st):
        if s in BAD:
            t1 = st[k + 1][0] if k + 1 < len(st) else b
            out.append((t - 2 * S, t1 + 2 * S))
    for i in items:
        if i.get("kind") == "state" and i.get("state") == "intro" and a - 5 * S <= int(i["t_ns"]) <= b:
            out.append((int(i["t_ns"]) - S, int(i["t_ns"]) + 2 * S))
    return out
def main(sid, ti):
    (OUT/"feats").mkdir(exist_ok=True); (OUT/"frames").mkdir(exist_ok=True); (OUT/"tr").mkdir(exist_ok=True)
    key = f"{sid}#{ti}"
    if (OUT/"tr"/f"{sid}-{ti}.json").exists(): return
    tl = json.loads((EVID/"trial_timeline"/f"{sid}.json").read_text(encoding="utf-8"))["items"]
    tks = [t for t in json.loads((EVID/"trial_tracks"/f"{sid}.json").read_text(encoding="utf-8"))["items"] if t.get("kind") == "track"]
    sd = SessionData(REC/sid)
    hfov = float((sd.meta.get("game_settings") or {}).get("FieldOfView", 95) or 95)
    tr_it = [i for i in tl if i.get("kind") == "trial" and int(i.get("index", 0)) == ti][0]
    a, b = int(tr_it["start_ns"]), int(tr_it["end_ns"])
    tk = next(t for t in tks if int(t["start_ns"]) <= a + 30 * S and int(t["end_ns"]) >= b - 30 * S)
    samples = TrackSamples.from_json(tk["samples"]); dpc = float(tk["dpc_used"]); t0 = int(tk["start_ns"])
    sts = [(float(s["t_s"]), str(s["status"])) for s in tk.get("statuses", [])]
    route = integrate(samples, dpc, statuses=sts)
    brk = sorted(t for t, s in sts if s in BREAKS)
    wins = safe_video_windows(tl, a, b, samples)
    bad = bad_intervals(tl, a, b)
    idx = sd.frames_index
    ts = np.array([f[2] for f in idx], np.int64)
    sel = []
    for wa, wb in wins:
        wa += 5 * S; last = -10 * S
        for k in np.nonzero((ts >= wa) & (ts <= wb))[0]:
            t = int(ts[k])
            if any(x <= t <= y for x, y in bad): continue
            tm = (t - t0) / 1e6
            j = int(np.clip(np.searchsorted(samples.t_ms, tm), 0, len(samples.t_ms) - 1))
            moving = bool((samples.keys[max(0, j-15): j + 1] & MOVE).any())
            if t - last < (S if moving else 4 * S): continue
            last = t; sel.append((int(k), t, moving))
    img0 = sd.read_frame(0); sd.close()
    hh, ww = img0.shape[:2]
    rects = name_mask_rects(ww, hh, recorded_hud_scales(REC/sid))
    if not rects: print(sid, "no name mask"); return
    sift = cv2.SIFT_create(nfeatures=1000, contrastThreshold=0.02)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    mask = np.full((H, W), 255, np.uint8)
    for x0, y0, x1, y1 in MASK_RECTS:
        mask[int(y0*H):int(np.ceil(y1*H)), int(x0*W):int(np.ceil(x1*W))] = 0
    want = {(idx[k][0], idx[k][1]): (n, t, mv) for n, (k, t, mv) in enumerate(sel)}
    kps, descs, ids, frames = [], [], [], []
    for seg in sorted({s for s, _ in want}):
        if game_running(): print("GAME"); sys.exit(75)
        cap = cv2.VideoCapture(str(REC/sid/f"frames_{seg:03d}.mp4"))
        last = max(i for s, i in want if s == seg)
        for i in range(last + 1):
            if (seg, i) not in want:
                if not cap.grab(): break
                continue
            ok, img = cap.read()
            if not ok: break
            n, t, mv = want[(seg, i)]
            img = cv2.resize(to169(blacken(img, rects)), (W, H), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(OUT/"frames"/f"{sid}_{n}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            g = clahe.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            kp, de = sift.detectAndCompute(g, mask)
            if de is None: de = np.zeros((0, 128), np.float32)
            kps.append(np.array([[p.pt[0], p.pt[1]] for p in kp], np.float32).reshape(-1, 2))
            descs.append(np.clip(de, 0, 255).astype(np.uint8)); ids.append(n)
            tsr = (t - t0) / S
            j = int(np.clip(np.searchsorted(samples.t_ms, tsr * 1000), 0, len(samples.t_ms) - 1))
            jr = int(np.clip(np.searchsorted(route.t_s, tsr), 0, len(route.t_s) - 1))
            j0 = int(np.clip(np.searchsorted(samples.t_ms, (tsr - 0.3) * 1000), 0, len(samples.t_ms) - 1))
            j1 = int(np.clip(np.searchsorted(samples.t_ms, (tsr + 0.3) * 1000), 0, len(samples.t_ms) - 1))
            sh = np.asarray(samples.yaw[j0:j1 + 1], float) * dpc
            rate = float(np.max(np.abs(np.diff(sh))) / max(1e-3, np.median(np.diff(samples.t_ms[j0:j1 + 1])) / 1000)) if j1 > j0 else 0.0
            frames.append({"id": n, "t": round(tsr, 3), "x": round(float(route.x[jr]), 2), "y": round(float(route.y[jr]), 2),
                           "h": round(float(samples.yaw[j]) * dpc, 2), "w": round(float(route.length[jr]), 2),
                           "seg": int(np.searchsorted(brk, tsr, side="right")), "moving": mv, "rate": round(rate, 1)})
        cap.release()
    nn = np.array([len(k) for k in kps], np.int32)
    np.savez_compressed(OUT/"feats"/f"{sid}.npz", ids=np.array(ids, np.int32), n=nn, kp=np.concatenate(kps), desc=np.concatenate(descs))
    (OUT/"tr"/f"{sid}-{ti}.json").write_text(json.dumps({"key": key, "sid": sid, "trial": ti, "map": tr_it["map_id"], "hfov": hfov,
        "dpc": dpc, "t0_ns": t0, "frames": frames}))
    print(sid, tr_it["map_id"], len(frames), "frames", flush=True)
if __name__ == "__main__":
    for arg in sys.argv[1:]:
        main(arg, 0)

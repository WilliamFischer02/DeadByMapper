# ruff: noqa
# Research script of lane m18/matchers (2026-12-17): not shipped, not wired; reads recordings read-only, writes to the lane's scratch only.
"""Experiment A frames: the labelled same-place stops of docs/MAP_DETECTION.md (STOPS copied from the m14/odometry
`places_dump.py`, unchanged), 1 frame/s inside each stop, at most 12 per stop - but ONLY frames inside
playback.safe_video_windows, with the name column blacked out before anything else. Colour 640x360 JPEG
(the picture is NOT otherwise masked: keypoints are masked later). Out: A/frames/<sid>_<kk>_<i>.jpg, A/meta.json"""
from mcommon import *
import numpy as np, cv2
cv2.setNumThreads(2)
from deadbymapper.learning.session import SessionData
from deadbymapper.localization.track import TrackSamples
from deadbymapper.perception.body_motion import trial_box
from deadbymapper.ui.playback import safe_video_windows, blacken, name_mask_rects, recorded_hud_scales
STOPS = {
    "2026-11-09_222643": [(719.4, 723.8, "az_lamp"), (728.4, 741.1, "az_lamp"), (786.3, 817.4, "az_tyre"),
                          (850.5, 854.3, None), (887.1, 888.9, "az_tyre"), (962.2, 965.0, None), (975.9, 980.4, "az_tyre"),
                          (1033.8, 1045.3, "az_tyre~"), (1050.0, 1053.8, "az_tyre~"), (1063.6, 1073.4, "az_lamp"),
                          (1077.2, 1091.2, "az_lamp"), (1137.4, 1140.7, None)],
    "2026-11-09_225642": [(2751.7, 2777.5, "or_x~"), (2816.6, 2829.8, None), (2847.0, 2852.2, "or_x~"), (2925.2, 2936.1, "or_rock"),
                          (2939.8, 2961.4, "or_rock"), (2988.6, 2992.6, None), (3000.4, 3015.1, None), (3028.4, 3110.0, "or_fence"),
                          (3131.9, 3145.1, "or_fence"), (3504.9, 3520.0, "fr_tot~"), (3520.8, 3634.4, "fr_tot~"), (3789.1, 3790.7, None),
                          (3816.0, 3869.7, None), (3961.1, 3976.7, None)],
    "2026-11-10_155752": [(51.5, 91.6, None), (107.8, 112.0, None), (118.8, 198.2, None), (250.4, 254.7, None),
                          (393.8, 401.5, "ch_gen"), (411.7, 458.1, "ch_gen"), (487.0, 500.9, None), (537.5, 560.0, None)],
    "2026-11-10_165507": [(126.9, 176.5, None), (208.7, 285.3, None), (415.3, 441.4, None), (478.1, 480.4, "mo_tot"),
                          (487.1, 513.3, "mo_tot"), (528.0, 543.9, "mo_tot"), (601.5, 613.2, None), (649.5, 694.7, "mo_house"),
                          (714.7, 737.1, "mo_house"), (751.9, 755.0, "mo_tree"), (771.5, 785.9, None), (944.4, 949.6, None),
                          (970.2, 973.0, "mo_far~"), (996.2, 1002.9, "mo_tree"), (1047.7, 1050.8, "mo_tree~"), (1076.3, 1141.4, "mo_far~")],
}
def windows(sid):
    tl = json.loads((EVID / "trial_timeline" / f"{sid}.json").read_text(encoding="utf-8"))["items"]
    tks = [t for t in json.loads((EVID / "trial_tracks" / f"{sid}.json").read_text(encoding="utf-8"))["items"] if t.get("kind") == "track"]
    out = []
    for tr in [i for i in tl if i.get("kind") == "trial"]:
        a, b = int(tr["start_ns"]), int(tr["end_ns"])
        tk = next((t for t in tks if int(t["start_ns"]) <= a + 30 * S and int(t["end_ns"]) >= b - 30 * S), None)
        samples = TrackSamples.from_json(tk["samples"]) if tk else None
        out += safe_video_windows(tl, a, b, samples)
    return out
if __name__ == "__main__":
    D = OUT / "A" / "frames"; D.mkdir(parents=True, exist_ok=True)
    meta = []
    for sid, stops in STOPS.items():
        guard()
        sd = SessionData(REC / sid)
        t0 = sd.events[0].ts_ns
        wins = windows(sid)
        img0 = sd.read_frame(0); hh, ww = img0.shape[:2]
        rects = name_mask_rects(ww, hh, recorded_hud_scales(REC / sid))
        assert rects, sid
        print(sid, "safe windows (s):", [(round((a - t0) / S), round((b - t0) / S)) for a, b in wins], flush=True)
        for k, (a, b, pid) in enumerate(stops):
            got, dropped = [], 0
            for ts, img in sd.iter_frames(t0 + int((a + 0.5) * 1e9), t0 + int((b - 0.3) * 1e9), every_s=1.0):
                if not any(x <= ts <= y for x, y in wins):
                    dropped += 1; continue
                img = blacken(img, rects)  # names out BEFORE anything else
                r0, r1 = trial_box(*img.shape[:2])
                got.append((ts, cv2.resize(img[r0:r1], (W, H), interpolation=cv2.INTER_AREA)))
            if len(got) > 12:
                got = [got[i] for i in np.linspace(0, len(got) - 1, 12).astype(int)]
            for i, (ts, g) in enumerate(got):
                cv2.imwrite(str(D / f"{sid}_{k:02d}_{i:02d}.jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 92])
            meta.append({"sid": sid, "k": k, "a": a, "b": b, "pid": pid or "", "n": len(got), "dropped": dropped,
                         "t": [round((ts - t0) / S, 2) for ts, _ in got]})
            print(f"  stop {k:2d} {pid or '-':10s} frames {len(got):2d} dropped(unsafe) {dropped}", flush=True)
        sd.close()
    (OUT / "A" / "meta.json").write_text(json.dumps(meta, indent=1))

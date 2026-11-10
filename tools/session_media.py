"""Look inside a learn-mode session: summary, still frames, audio spectrograms.

    uv run python tools/session_media.py <session>                       # what was recorded
    uv run python tools/session_media.py <session> --frames 30 --out DIR  # one still every 30 s
    uv run python tools/session_media.py <session> --at 95.0 97.5 --out DIR   # stills at those seconds
    uv run python tools/session_media.py <session> --between 90 110 --step 0.5 --out DIR
    uv run python tools/session_media.py <session> --spectrogram 600 660 --out DIR  # 60 s of audio as an image
    uv run python tools/session_media.py <session> --loudness 1.0        # RMS dBFS per second (CSV on stdout)

Times are seconds since the first recorded video frame (or the first audio block when there is no
video). Outputs are local files for the developer's eyes; recordings never leave this PC.
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from deadbymapper.recording.media import read_audio_index, read_frames_index  # noqa: E402


def session_t0(session: Path) -> int:
    frames = read_frames_index(session)
    if frames:
        return frames[0][2]
    audio = read_audio_index(session)
    if audio:
        return audio[0][3]
    raise SystemExit(f"no media in {session}")


def load_audio(session: Path, t_from: float, t_to: float) -> tuple[np.ndarray, int]:
    """Mono float32 audio between two session times (silence where nothing was recorded)."""
    t0 = session_t0(session)
    idx = read_audio_index(session)
    if not idx:
        raise SystemExit("no audio in this session")
    lo, hi = t0 + int(t_from * 1e9), t0 + int(t_to * 1e9)
    chunks: list[np.ndarray] = []
    sr_out = 0
    by_seg: dict[int, list[tuple[int, int, int]]] = {}
    for seg, off, n, ts in idx:
        by_seg.setdefault(seg, []).append((off, n, ts))
    for seg, blocks in sorted(by_seg.items()):
        with wave.open(str(session / f"audio_{seg:03d}.wav"), "rb") as w:
            sr = w.getframerate()
            sel = [(off, n) for off, n, ts in blocks if lo <= ts - int(n / sr * 1e9) and ts <= hi]
            if not sel:
                continue
            start, end = sel[0][0], sel[-1][0] + sel[-1][1]
            w.setpos(min(start, w.getnframes()))
            pcm = np.frombuffer(w.readframes(end - start), dtype="<i2").astype(np.float32) / 32768.0
            chunks.append(pcm)
            sr_out = sr
    if not chunks:
        return np.zeros(0, np.float32), sr_out or 48_000
    return np.concatenate(chunks), sr_out


def frame_at(session: Path, frames: list[tuple[int, int, int]], t_s: float, cache: dict) -> np.ndarray | None:
    import cv2

    t0 = frames[0][2]
    target = t0 + int(t_s * 1e9)
    ts = np.array([f[2] for f in frames])
    k = int(np.argmin(np.abs(ts - target)))
    seg, i, _ = frames[k]
    cap = cache.get(seg)
    if cap is None:
        for c in cache.values():
            c.release()
        cache.clear()
        cap = cache[seg] = cv2.VideoCapture(str(session / f"frames_{seg:03d}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, img = cap.read()
    return img if ok else None


def spectrogram_png(x: np.ndarray, sr: int, path: Path, *, fmax: float = 8000.0, width: int = 1600) -> None:
    import cv2

    n_fft, hop = 2048, max(1, len(x) // width)
    if len(x) < n_fft:
        raise SystemExit("not enough audio for a spectrogram")
    win = np.hanning(n_fft).astype(np.float32)
    cols = []
    for start in range(0, len(x) - n_fft, hop):
        spec = np.abs(np.fft.rfft(x[start : start + n_fft] * win))
        cols.append(spec[: int(fmax / (sr / 2) * len(spec))])
    s = 20 * np.log10(np.array(cols).T + 1e-6)
    s = np.clip((s - (s.max() - 80)) / 80, 0, 1)
    s = cv2.resize(s[::-1], (width, 512), interpolation=cv2.INTER_AREA)
    img = cv2.applyColorMap((s * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
    cv2.imwrite(str(path), img)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--out", type=Path, help="directory for extracted stills / spectrograms")
    ap.add_argument("--frames", type=float, metavar="EVERY_S", help="one still every N seconds")
    ap.add_argument("--at", type=float, nargs="+", metavar="T", help="stills at these session times (s)")
    ap.add_argument("--between", type=float, nargs=2, metavar=("T0", "T1"))
    ap.add_argument("--step", type=float, default=1.0, help="spacing for --between (s)")
    ap.add_argument("--crop", type=float, nargs=4, metavar=("X", "Y", "W", "H"), help="normalised crop of each still")
    ap.add_argument("--scale", type=float, default=1.0, help="resize factor applied to each still")
    ap.add_argument("--spectrogram", type=float, nargs=2, metavar=("T0", "T1"))
    ap.add_argument("--fmax", type=float, default=8000.0)
    ap.add_argument("--loudness", type=float, metavar="WINDOW_S", help="print RMS dBFS per window")
    args = ap.parse_args()

    session: Path = args.session
    frames = read_frames_index(session)
    audio = read_audio_index(session)
    meta_path = session / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    dur_v = (frames[-1][2] - frames[0][2]) / 1e9 if frames else 0.0
    n_audio = sum(n for _s, _o, n, _t in audio)
    size = sum(p.stat().st_size for p in session.glob("*") if p.suffix in (".mp4", ".wav"))
    print(f"session  {session.name}  learn={meta.get('learn')}  app {meta.get('app_version', '?')}")
    print(f"video    {len(frames):,} frames over {dur_v:,.1f} s in {len({f[0] for f in frames})} segment(s)")
    print(f"audio    {n_audio:,} samples in {len({a[0] for a in audio})} segment(s), {len(audio):,} blocks")
    print(f"media    {size / 1e6:,.1f} MB on disk")
    if meta.get("game_settings"):
        print(f"game     {meta['game_settings']}")

    times: list[float] = []
    if args.frames:
        times += list(np.arange(0.0, dur_v, args.frames))
    if args.at:
        times += args.at
    if args.between:
        times += list(np.arange(args.between[0], args.between[1] + 1e-9, args.step))
    if times:
        import cv2

        if not frames or not args.out:
            raise SystemExit("stills need video in the session and --out")
        args.out.mkdir(parents=True, exist_ok=True)
        cache: dict = {}
        for t in times:
            img = frame_at(session, frames, t, cache)
            if img is None:
                continue
            if args.crop:
                h, w = img.shape[:2]
                x, y, cw, ch = args.crop
                img = img[int(y * h) : int((y + ch) * h), int(x * w) : int((x + cw) * w)]
            if args.scale != 1.0:
                interp = cv2.INTER_AREA if args.scale < 1 else cv2.INTER_CUBIC
                img = cv2.resize(img, None, fx=args.scale, fy=args.scale, interpolation=interp)
            cv2.imwrite(str(args.out / f"t{t:08.2f}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        for c in cache.values():
            c.release()
        print(f"stills   {len(times)} written to {args.out}")
    if args.spectrogram:
        if not args.out:
            raise SystemExit("--spectrogram needs --out")
        args.out.mkdir(parents=True, exist_ok=True)
        x, sr = load_audio(session, *args.spectrogram)
        path = args.out / f"spec_{args.spectrogram[0]:.0f}_{args.spectrogram[1]:.0f}.png"
        spectrogram_png(x, sr, path, fmax=args.fmax)
        print(f"spectrogram {path}  ({len(x) / sr:.1f} s at {sr} Hz, 0-{args.fmax:.0f} Hz, time left to right)")
    if args.loudness:
        t_end = dur_v or (audio[-1][3] - audio[0][3]) / 1e9
        x, sr = load_audio(session, 0.0, t_end)
        win = int(args.loudness * sr)
        print("t_s,rms_dbfs,peak_dbfs")
        for k in range(0, len(x) - win + 1, win):
            seg = x[k : k + win]
            rms = 20 * np.log10(float(np.sqrt(np.mean(seg * seg))) + 1e-9)
            peak = 20 * np.log10(float(np.abs(seg).max()) + 1e-9)
            print(f"{k / sr:.1f},{rms:.1f},{peak:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

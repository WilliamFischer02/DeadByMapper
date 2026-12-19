"""Entry point: ``python -m deadbymapper [--demo | --replay DIR] [--record | --learn] [--headless SECONDS]``."""

from __future__ import annotations

import argparse
import contextlib
import logging
import logging.handlers
import os
import sys
import time
from pathlib import Path

from . import buildinfo

# BEFORE anything imports numpy: OpenBLAS otherwise starts one thread per core and reserves a buffer for each of
# them - 757 MB of commit for ``import numpy`` on the 24-core laptop, in the app AND in the waiting recorder (50 MB
# with two threads, measured 2026-12-16). Nothing live multiplies matrices large enough to need more. A value the
# user or a script has set wins.
BLAS_THREADS = "2"
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, BLAS_THREADS)


def _setup_logging(level: str, filename: str = "deadbymapper.log") -> None:
    from .config.paths import logs_dir

    # Windowed (frozen) builds have no console: sys.stderr is None there.
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)] if sys.stderr else []
    with contextlib.suppress(OSError):
        handlers.append(
            logging.handlers.RotatingFileHandler(
                logs_dir() / filename, maxBytes=2_000_000, backupCount=3, encoding="utf-8"
            )
        )
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        handlers=handlers,
    )


def _limit_opencv_threads(n: int = 1) -> None:
    """OpenCV's default pool (20 threads here) spins after every resize and doubled process CPU
    during capture (docs/CAPTURE.md). Our CV work is small per frame; revisit in M3 if perception needs more."""
    with contextlib.suppress(Exception):
        import cv2

        cv2.setNumThreads(n)


def _attach_parent_console() -> None:
    """The windowed exe has no console, so ``--recorder --status`` would print into nothing: borrow the
    console of the shell that started it, if there is one."""
    if sys.stdout is not None or sys.platform != "win32":
        return
    with contextlib.suppress(Exception):
        import ctypes

        if ctypes.windll.kernel32.AttachConsole(-1):  # ATTACH_PARENT_PROCESS
            sys.stdout = open("CONOUT$", "w", encoding="utf-8", errors="replace")  # noqa: SIM115 - process lifetime
            print()


def _log_recorder_state(user_dir: Path, outcome: str) -> None:
    """One line in the app's log about the background recorder (background_recorder.py), if one is
    installed: the player can see there whether it ran and whether it handed over."""
    from .core.single_instance import mutex_exists, mutex_name, read_recorder_status

    doc = read_recorder_status(user_dir)
    if doc is None:
        return
    running = mutex_exists(mutex_name(user_dir, "recorder"))
    handed = " - it handed the live lock to this start" if outcome == "start" else ""
    logging.getLogger(__name__).info(
        "background recorder: %s, state %s, %s session(s) recorded, %s hand-over(s)%s",
        f"running (pid {doc.get('pid')})" if running else "not running",
        doc.get("state", "?"),
        doc.get("sessions_started", 0),
        doc.get("handovers", 0),
        handed,
    )


def _status_line(snap: object) -> str:
    """One line of what the pane would be telling the player right now (headless diagnostics)."""
    m = snap.match  # type: ignore[attr-defined]
    t = m.terror
    cue = m.cues[-1].cue if m.cues else "-"
    # finds of this trial (worked on / marked with F9 F10): how many, and how many have a place on the map
    found = {
        k: (sum(1 for d in m.discovered if d.kind == k), sum(1 for d in m.discovered if d.kind == k and d.pin))
        for k in ("generator", "exit_gate")
    }
    finds = " ".join(f"{k}={n}({p} placed)" for k, (n, p) in found.items())
    display = getattr(m.pose, "display", "") if m.pose else ""
    return (
        f"marks={getattr(m, 'mark_seq', 0)} found: {finds} display={display or '-'} "
        f"state={m.match_state.value} map={m.map.id if m.map else None} "
        f"pose={m.pose.status.value if m.pose else None} gens={m.gens_remaining}"
        f"{'' if m.gens_counter_seen else '?'} gates_powered={m.gates_powered} "
        f"terror={f'tier {t.tier}' if t else 'none'} status={m.player_status.value} "
        f"interaction={m.active_interaction.value if m.active_interaction else '-'} "
        f"outcome={m.outcome or '-'} lost={m.survivors_lost} last_cue={cue}"
    )


def main(argv: list[str] | None = None) -> int:
    args_in = sys.argv[1:] if argv is None else argv
    if args_in[:1] == ["--digest-worker"]:
        # The app's own digest in a process of its own (learning/worker.py): no window, no sensors, no
        # instance lock - it only reads recordings and writes knowledge.
        from .learning.worker import worker_main

        return worker_main(args_in[1:])
    ap = argparse.ArgumentParser(
        prog="deadbymapper", description="Glanceable live minimap companion for Dead by Daylight"
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="simulated survivor on the Test Arena (no game needed)")
    mode.add_argument("--replay", type=Path, metavar="DIR", help="replay a recorded session in real time")
    ap.add_argument(
        "--record", action="store_true", help="record this session to %%LOCALAPPDATA%%/DeadByMapper/recordings"
    )
    ap.add_argument(
        "--learn",
        action="store_true",
        help="learn mode: also record the game picture and sound, for the learning digest (docs/LEARNING.md)",
    )
    ap.add_argument(
        "--replay-from",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="start a replay this many seconds after the session's first video frame (or first event)",
    )
    ap.add_argument(
        "--replay-auto",
        action="store_true",
        help="replay without the recorded manual actions (Start trial, map pick): detection must find them",
    )
    ap.add_argument(
        "--recorder",
        action="store_true",
        help="background recorder: no window, records the game into the recordings folder while the app is "
        "closed and hands over to it when it starts (background_recorder.py)",
    )
    ap.add_argument("--status", action="store_true", help="with --recorder: print what the recorder is doing")
    ap.add_argument("--headless", type=float, metavar="SECONDS", help="run without UI for N seconds (diagnostics)")
    ap.add_argument(
        "--watch",
        type=float,
        metavar="SECONDS",
        help="with --headless: print one status line every N seconds (follow a replay or a live trial)",
    )
    ap.add_argument("--screenshot", type=Path, metavar="DIR", help="render UI offscreen after a delay, save PNGs, exit")
    ap.add_argument("--screenshot-delay", type=float, default=7.0, metavar="SECONDS")
    ap.add_argument("--log-level", default="INFO")
    ap.add_argument("--version", action="version", version=f"DeadByMapper {buildinfo.label()}")
    args = ap.parse_args(argv)

    if args.recorder or not args.headless:
        from .core import hang_watch

        hang_watch.enable()  # a quit that hangs leaves its stacks in logs/faulthandler*.log and ends (hang_watch.py)
    if args.recorder:
        from .background_recorder import recorder_main

        if args.status:
            _attach_parent_console()
            return recorder_main(status=True)
        _setup_logging(args.log_level, "recorder.log")  # its own file: two processes never rotate one log
        _limit_opencv_threads()
        return recorder_main()
    if args.status:
        ap.error("--status goes with --recorder")
    _setup_logging(args.log_level)
    run_mode = "demo" if args.demo else ("replay" if args.replay else "live")

    # One live copy per user folder (core/single_instance.py). Checked before anything heavy is
    # imported or any sensor starts: a second launch must cost a fraction of a second and touch nothing.
    from .config.paths import user_dir
    from .core.single_instance import InstanceLock, needs_lock, second_launch, tell_stuck

    lock = InstanceLock(user_dir())
    outcome = "free"
    if needs_lock(run_mode) and not lock.acquire():
        log = logging.getLogger(__name__)
        if args.headless or args.screenshot is not None:
            log.warning("DeadByMapper is already running for this user folder: not starting a second copy")
            print("DeadByMapper is already running (live) for this user folder.", file=sys.stderr)
            return 3
        outcome = second_launch(user_dir(), lock)
        if outcome == "shown":
            log.info("already running: the running copy shows its dashboard, not starting a second one")
            return 0
        if outcome == "stuck":
            log.warning("already running, but the running copy did not answer within a few seconds")
            tell_stuck()
            return 4
        log.info("the previous copy was closing (or the background recorder handed over): starting normally")
    if needs_lock(run_mode):
        with contextlib.suppress(Exception):  # a status line must never stop the app
            _log_recorder_state(user_dir(), outcome)

    _limit_opencv_threads()
    from .gamelink.win32_util import set_dpi_awareness

    set_dpi_awareness()

    from .app import App
    from .config.settings import load_settings

    app = App(
        run_mode,
        load_settings(),
        replay_dir=args.replay,
        record=args.record,
        learn=args.learn,
        replay_from_s=args.replay_from,
        replay_user_events=not args.replay_auto,
    )
    app.start()
    try:
        if args.headless:
            t_end = time.monotonic() + args.headless
            t0 = time.monotonic()
            while args.watch and time.monotonic() + args.watch < t_end:
                time.sleep(args.watch)
                print(f"[{time.monotonic() - t0:6.1f}s] {_status_line(app.snapshot())}", flush=True)
            time.sleep(max(0.0, t_end - time.monotonic()))
            snap = app.snapshot()
            print(f"mode={snap.mode} game={snap.game_running} {_status_line(snap)} health={snap.health}")
            return 0
        from .ui.qt_app import run_ui

        return run_ui(app, screenshot_dir=args.screenshot, screenshot_delay_ms=int(args.screenshot_delay * 1000))
    finally:
        app.stop()
        lock.release()  # last: the next copy may only start once this one has let go of its files
        from .core import hang_watch

        hang_watch.disarm()  # a clean exit: no dump, no hard bound


if __name__ == "__main__":
    raise SystemExit(main())

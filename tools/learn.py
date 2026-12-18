"""Learn-mode knowledge base from the command line (docs/LEARNING.md).

    uv run python tools/learn.py status              # what is known, what is pending, how it grew
    uv run python tools/learn.py digest              # digest every pending session now
    uv run python tools/learn.py digest <session>    # (re-)digest one session; --force re-extracts
    uv run python tools/learn.py rebuild             # re-aggregate all knowledge from stored evidence
    uv run python tools/learn.py prune --keep-gb 5   # drop raw media of digested sessions down to 5 GB
    uv run python tools/learn.py tidy                # list sessions in which nothing was played (menus only)
    uv run python tools/learn.py tidy --apply        # ... and delete them (the app does this by itself)
    uv run python tools/learn.py forget <session>    # what taking ONE session out completely would remove
    uv run python tools/learn.py forget <session> --apply   # ... and do it (ledger, evidence, labels, recording)

Sessions are folders in %LOCALAPPDATA%\\DeadByMapper\\recordings (a name or a full path works).
An empty file named ``keep`` in a session folder protects it from prune and tidy.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from deadbymapper.config.paths import recordings_dir  # noqa: E402
from deadbymapper.learning import digest as dg  # noqa: E402
from deadbymapper.learning.learners import all_learners  # noqa: E402
from deadbymapper.learning.store import KnowledgeStore  # noqa: E402
from deadbymapper.recording.events_file import has_events  # noqa: E402


def _session_path(arg: str) -> Path:
    p = Path(arg)
    return p if p.is_dir() else recordings_dir() / arg


def _print_report(r: dg.DigestReport) -> None:
    print(f"session {r.session}: {r.seconds:.1f} s")
    for name, n in r.extracted.items():
        print(f"  {name:<18} {n} evidence item(s)")
    for name, why in r.skipped.items():
        print(f"  {name:<18} skipped: {why}")
    for name, err in r.errors.items():
        print(f"  {name:<18} ERROR: {err}")
    for line in r.gains:
        print(f"  + {line}")


def cmd_status(store: KnowledgeStore) -> int:
    learners = all_learners()
    ledger = store.ledger()["sessions"]
    pending = dg.pending_sessions(store, learners)
    print(f"knowledge  {store.root}")
    print(f"sessions   {len(ledger)} digested, {len(pending)} pending, {dg.media_bytes() / 1e9:.2f} GB raw media")
    for ln in learners:
        k = store.section(ln.name)
        meta = k.get("_meta", {})
        lines = ln.describe(k) if k else []
        head = f"{ln.name} v{ln.version}"
        print(f"  {head:<22} {meta.get('items', 0):>5} items / {meta.get('sessions', 0)} sessions")
        for line in lines:
            print(f"      {line}")
    history = store.metrics()
    if history:
        print("growth (last 8 digests):")
        for h in history[-8:]:
            stamp = time.strftime("%m-%d %H:%M", time.localtime(h.get("unix", 0)))
            flat = ", ".join(f"{ln}.{k}={v:g}" for ln, m in h.get("metrics", {}).items() for k, v in m.items())
            print(f"  {stamp}  {h.get('session') or 'rebuild':<20} {flat}")
    for d in pending:
        print(f"pending    {d.name}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    d = sub.add_parser("digest")
    d.add_argument("session", nargs="?")
    d.add_argument("--force", action="store_true", help="re-extract even if the learner versions match")
    sub.add_parser("rebuild")
    pr = sub.add_parser("prune")
    pr.add_argument("--keep-gb", type=float, required=True)
    td = sub.add_parser("tidy")
    td.add_argument("--apply", action="store_true", help="delete the listed sessions (default: only list them)")
    fg = sub.add_parser("forget")
    fg.add_argument("session", help="session name (a folder name in the recordings folder)")
    fg.add_argument("--apply", action="store_true", help="remove it (default: only list what would go)")
    args = ap.parse_args()

    store = KnowledgeStore()
    learners = all_learners()
    if args.cmd == "status":
        return cmd_status(store)
    if args.cmd == "digest":
        sessions = [_session_path(args.session)] if args.session else dg.pending_sessions(store, learners)
        if not sessions:
            print("nothing to digest")
            return 0
        failed = False
        for s in sessions:
            if not has_events(s):
                print(f"not a session: {s}", file=sys.stderr)
                return 2
            report = dg.digest_session(s, store, learners, force=args.force)
            _print_report(report)
            failed |= not report.ok
        return 1 if failed else 0
    if args.cmd == "rebuild":
        for name, m in dg.rebuild(store, learners).items():
            print(f"{name}: " + ", ".join(f"{k}={v:g}" for k, v in m.items()))
        return 0
    if args.cmd == "prune":
        pruned = dg.prune_media(store, args.keep_gb, learners)
        print(f"pruned {len(pruned)} session(s); {dg.media_bytes() / 1e9:.2f} GB raw media left")
        return 0
    if args.cmd == "tidy":
        found = (dg.discard_empty_sessions if args.apply else dg.empty_sessions)(store, learners)
        for s in found:
            verb = "removed" if args.apply else "nothing was played in"
            print(f"{verb} {s.session}: {s.bytes / 1e6:.0f} MB, {s.duration_s / 60:.0f} min")
        total = sum(s.bytes for s in found) / 1e9
        if args.apply:
            print(f"freed {total:.2f} GB; {dg.media_bytes() / 1e9:.2f} GB raw media left")
        elif found:
            print(f"{total:.2f} GB could be freed: run again with --apply")
        else:
            print("nothing to tidy (sessions that are not digested yet are never listed)")
        return 0
    if args.cmd == "forget":
        from deadbymapper.learning.worker import control_dir

        name = Path(args.session).name
        res = dg.forget_session(store, name, learners=learners, control=control_dir(), apply=args.apply)
        for what in res.removed:
            print(("removed  " if res.done else "would go ") + what)
        print("sections owed a rebuild: " + (", ".join(res.owed) or "none"))
        if res.done:
            print(f"forgot {name}")
            return 0
        if res.why == "dry run":
            print("nothing changed: run again with --apply" if res.removed else f"nothing of {name} is known")
            return 0
        print(f"not done: {res.why} - run again later (what was done is finished by the next call)", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

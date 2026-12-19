# ruff: noqa
# Research script of lane m22/hud (2026-12-19), from lane m21/hud (docs/research/2026-12-18/hud/). NOT app code.
"""Score replay variants against the EYE truth (scratch label files) of one half.

    uv run python h5_score.py dev|held <variant> [<variant> ...]

Truth files (scratch ``out/``): ``truth_<half>_labels.txt`` lines ``<moment id> <4 codes>`` (slots 0-3 at t) and
``runs_<half>_labels.txt`` lines ``<run id> <code sequence>``. Codes: h healthy, i injured, d downed, c carried,
k hooked, x dead (skull), e escaped, n disconnected, p a killer-power status icon (a starburst with a figure),
? unsure, - no portrait.
Prints: per-read confusion (the debounced state in effect at t, and the read's own class), per machine, own slot and
teammates separately, per-state recall and per-reader-state precision; hook RUN errors per trial; the MatchModel count
(teammate hook cues after the 4 s same-cue de-duplication); the random-timing control.
"""

from __future__ import annotations

import random
import sys
from collections import Counter, defaultdict

import numpy as np

import common

CODE = {
    "h": "healthy",
    "i": "injured",
    "d": "downed",
    "c": "carried",
    "k": "hooked",
    "x": "dead",
    "e": "escaped",
    "n": "disconn",
    "p": "power",
    "?": "unsure",
    "-": "none",
}
STATES = ["healthy", "injured", "downed", "carried", "hooked", "dead", "escaped", "disconn", "power"]
READER = ["healthy", "injured", "downed", "carried", "hooked", "dead", "escaped", "unknown", "none"]


def load_labels(p) -> dict[int, str]:
    out = {}
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        k, v = line.split()[:2]
        out[int(k)] = v
    return out


_rep: dict = {}


def replay(variant: str, name: str) -> dict:
    key = (variant, name)
    if key not in _rep:
        r = common.read_json(common.OUT / f"replay_{variant}" / f"{name}.json")
        r["_t"] = np.asarray([rd["t"] for rd in r["reads"]], dtype=np.int64)
        _rep[key] = r
    return _rep[key]


def reader_at(variant: str, name: str, t: int, slot: int) -> tuple[str, str]:
    r = replay(variant, name)
    i = int(np.argmin(np.abs(r["_t"] - t)))
    rd = r["reads"][i]
    st = rd["state"][slot] or "none"
    rc = rd["read"][slot] or "none"
    return st, ("none" if rc == "empty" else rc)


def confusion(half: str, variants: list[str]) -> None:
    keys = {k["id"]: k for k in common.read_json(common.OUT / f"truth_{half}_keys.json")}
    labels = load_labels(common.OUT / f"truth_{half}_labels.txt")
    print(f"truth moments labelled: {len(labels)} of {len(keys)}")
    n_true = Counter()
    for i, codes in labels.items():
        k = keys[i]
        mach = common.machine(k["trial"].rsplit("_t", 1)[0])
        for s, c in enumerate(codes):
            n_true[(CODE[c], "own" if s == 0 else "mate", mach)] += 1
    print("truth slot-labels per state (own / teammates) x (laptop / desktop):")
    for st in STATES + ["unsure", "none"]:
        print(
            f"  {st:9s} own {n_true[(st, 'own', 'laptop')]:3d}/{n_true[(st, 'own', 'desktop')]:3d}"
            f"   mates {n_true[(st, 'mate', 'laptop')]:3d}/{n_true[(st, 'mate', 'desktop')]:3d}"
        )
    for v in variants:
        for which in ("state", "read"):
            for grp in ("own", "mate"):
                for mach in ("laptop", "desktop", "all"):
                    cm = defaultdict(Counter)
                    for i, codes in labels.items():
                        k = keys[i]
                        m = common.machine(k["trial"].rsplit("_t", 1)[0])
                        if mach != "all" and m != mach:
                            continue
                        for s, c in enumerate(codes):
                            if (s == 0) != (grp == "own") or CODE[c] in ("unsure",):
                                continue
                            st, rc = reader_at(v, k["trial"], k["t"], s)
                            cm[CODE[c]][st if which == "state" else rc] += 1
                    if not cm:
                        continue
                    print(f"\n[{v}] {which} | {grp} | {mach}: rows truth, columns reader")
                    cols = [c for c in READER if any(cm[r][c] for r in cm)]
                    print("  " + " " * 9 + " ".join(f"{c[:7]:>7s}" for c in cols) + "   recall")
                    for r in STATES + ["none"]:
                        if not cm[r]:
                            continue
                        tot = sum(cm[r].values())
                        hit = cm[r][r] if r != "none" else cm[r]["none"]
                        print(f"  {r:9s}" + " ".join(f"{cm[r][c]:7d}" for c in cols) + f"   {hit}/{tot}")
                    prec = []
                    for c in cols:
                        tot = sum(cm[r][c] for r in cm)
                        prec.append(f"{c}:{cm[c][c] if c in cm else 0}/{tot}")
                    print("  precision " + "  ".join(prec))


def hook_starts(seq: str) -> int:
    """Hook STARTS inside a run: transitions into k. The sequence begins with the tile before the run, so a leading k
    is the continuation of a hook that started earlier (its start belongs to the episode it continues)."""
    n, prev = 0, (seq[0] if seq else None)
    for c in seq[1:]:
        if c == "k" and prev != "k":
            n += 1
        if c != "?":
            prev = c
    return n


def hook_events(variant: str, name: str) -> list[tuple[int, int]]:
    out = []
    for e in replay(variant, name)["events"]:
        if e["kind"] == "cue" and e["value"] == "survivor_hooked":
            out.append((e["t"], e["slot"]))
        elif e["kind"] == "status" and e["value"] == "hooked":
            out.append((e["t"], 0))
    return out


ADJ_NS = 4_500_000_000  # runs whose windows (+- 2 s) touch


def episodes(runs: list[dict]) -> list[dict]:
    """Runs of one slot chained into hook EPISODES: a run that begins on the hooked icon (leading k) continues the
    previous run of that slot when that one ended on it (a hooked icon misread as a face for a few seconds splits a
    hook into two runs). Truth = the hook starts of all its runs; window = first start to last end."""
    out: list[dict] = []
    for r in sorted(runs, key=lambda r: (r["slot"], r["t0"])):
        prev = out[-1] if out and out[-1]["slot"] == r["slot"] else None
        h = hook_starts(r["seq"])
        if prev is not None and prev["last"] == "k" and r["seq"][:1] != "k" and r["t0"] - prev["t1"] <= ADJ_NS and h:
            # an adjacent run (the extra pieces start where a labelled window ends): prev's AFTER tile and this
            # run's first inside tile are the same moment - the hook seen there is one start, not two
            h -= 1
            prev.update(t1=max(prev["t1"], r["t1"]), true=prev["true"] + h, last=r["seq"][-1])
            continue
        if prev is not None and r["seq"][:1] == "k" and prev["last"] == "k":
            prev.update(t1=max(prev["t1"], r["t1"]), true=prev["true"] + h, last=r["seq"][-1])
            continue
        out.append({"slot": r["slot"], "t0": r["t0"], "t1": r["t1"], "true": h, "last": r["seq"][-1]})
    return out


def score_runs(half: str, variants: list[str]) -> None:
    keys = common.read_json(common.OUT / f"runs_{half}_keys.json")
    labels = load_labels(common.OUT / f"runs_{half}_labels.txt")
    runs = [dict(k, seq=labels[k["id"]]) for k in keys if k["id"] in labels]
    print(f"\nruns labelled: {len(runs)} of {len(keys)}")
    trials = sorted({k["trial"] for k in keys})
    by_trial = defaultdict(list)
    for r in runs:
        by_trial[r["trial"]].append(r)
    unl = sorted({k["trial"] for k in keys if k["id"] not in labels})
    if unl:
        print("  trials with unlabelled runs (left out):", len(unl))
        trials = [t for t in trials if t not in unl]

    def score(events_of, label: str, per_trial: bool = False):
        tot = Counter()
        rows = []
        for n in trials:
            ev = events_of(n)
            c = Counter()
            for grp in ("own", "mate"):
                rr = episodes([r for r in by_trial[n] if (r["slot"] == 0) == (grp == "own")])
                ee = [(t, s) for t, s in ev if (s == 0) == (grp == "own")]
                used = set()
                for r in rr:
                    h = r["true"]
                    inside = [
                        j
                        for j, (t, s) in enumerate(ee)
                        if s == r["slot"] and r["t0"] - 2e9 <= t <= r["t1"] + 2e9 and j not in used
                    ]
                    used.update(inside)
                    c[f"{grp}_true"] += h
                    c[f"{grp}_false"] += max(0, len(inside) - h)
                    c[f"{grp}_missed"] += max(0, h - len(inside))
                c[f"{grp}_false"] += len([j for j in range(len(ee)) if j not in used])
                c[f"{grp}_events"] += len(ee)
            tot += c
            rows.append((n, c))
        print(
            f"  {label:28s} mates: true {tot['mate_true']:3d} events {tot['mate_events']:3d} FALSE {tot['mate_false']:3d} "
            f"MISSED {tot['mate_missed']:3d} | own: true {tot['own_true']:3d} events {tot['own_events']:3d} "
            f"FALSE {tot['own_false']:3d} MISSED {tot['own_missed']:3d}"
        )
        if per_trial:
            for n, c in rows:
                if c["mate_false"] or c["mate_missed"] or c["own_false"] or c["own_missed"]:
                    print(
                        f"     {n} {common.machine(n.rsplit('_t', 1)[0]):7s} mates true {c['mate_true']} ev {c['mate_events']} "
                        f"F {c['mate_false']} M {c['mate_missed']} | own true {c['own_true']} ev {c['own_events']} F {c['own_false']} M {c['own_missed']}"
                    )
        return tot

    for v in variants:
        print(f"\n[{v}] hook runs (wrong RUNS, events):")
        for mach in ("laptop", "desktop"):
            sel = [n for n in trials if common.machine(n.rsplit("_t", 1)[0]) == mach]
            keep = trials[:]
            trials[:] = sel
            score(lambda n: hook_events(v, n), f"{mach} ({len(sel)} trials)")
            trials[:] = keep
        score(lambda n: hook_events(v, n), f"all ({len(trials)} trials)", per_trial=True)
        # MatchModel count: teammate hook cues after the 4 s same-cue de-duplication, vs the EYE count
        diff = Counter()
        for n in trials:
            cues = sorted(t for t, s in hook_events(v, n) if s != 0)
            kept, last = 0, None
            for t in cues:
                if last is None or t - last >= 4e9:
                    kept += 1
                last = t
            true = sum(e["true"] for e in episodes([r for r in by_trial[n] if r["slot"] != 0]))
            diff[kept - true] += 1
        print(f"  MatchModel teammate-hook count minus EYE count, trials per difference: {dict(sorted(diff.items()))}")
    # control: same number of events per trial at random times in the safe windows, random teammate slots
    rng = random.Random(3)
    agg = Counter()
    reps = 20
    for _ in range(reps):

        def ctrl(n):
            meta = common.read_json(common.OUT / "crops" / f"{n}.json")
            ev = hook_events(variants[0], n)
            win = meta["windows"]
            L = [b - a for a, b in win]
            out = []
            for t, s in ev:
                u = rng.random() * sum(L)
                for (a, b), l in zip(win, L):
                    if u <= l:
                        break
                    u -= l
                out.append((int(a + u), 0 if s == 0 else rng.choice((1, 2, 3))))
            return out

        import io, contextlib

        with contextlib.redirect_stdout(io.StringIO()):
            agg += score(ctrl, "control")
    print(f"\n[control: {variants[0]}'s event counts at random times, mean of {reps}]")
    print(
        f"  mates: FALSE {agg['mate_false'] / reps:.1f} MISSED {agg['mate_missed'] / reps:.1f} | own: FALSE {agg['own_false'] / reps:.1f} MISSED {agg['own_missed'] / reps:.1f}"
    )


def score_deaths(half: str, variants: list[str]) -> None:
    """Teammate SURVIVOR_SACRIFICED cues against EYE: a slot is dead when any labelled run of it shows the skull (x).
    FALSE: a cue for a slot that never shows a skull, or a second cue; MISSED: a dead slot without a cue; LATE: the cue
    comes more than 10 s after the first run window that shows the skull begins (its skull may begin anywhere inside)."""
    keys = common.read_json(common.OUT / f"runs_{half}_keys.json")
    labels = load_labels(common.OUT / f"runs_{half}_labels.txt")
    dead: dict[tuple[str, int], int] = {}
    for k in keys:
        if k["slot"] and "x" in labels.get(k["id"], ""):
            key = (k["trial"], k["slot"])
            dead[key] = min(dead.get(key, k["t0"]), k["t0"])
    trials = sorted({k["trial"] for k in keys})
    print("\n[teammate deaths] true dead slots:", len(dead))
    for v in variants:
        c = Counter()
        for n in trials:
            ev = defaultdict(list)
            for e in replay(v, n)["events"]:
                if e["kind"] == "cue" and e["value"] == "survivor_sacrificed":
                    ev[e["slot"]].append(e["t"])
            for s in (1, 2, 3):
                t_true = dead.get((n, s))
                got = ev.get(s, [])
                c["events"] += len(got)
                if t_true is None:
                    c["FALSE"] += len(got)
                else:
                    c["MISSED"] += 0 if got else 1
                    c["FALSE"] += max(0, len(got) - 1)
                    c["EARLY"] += sum(1 for t in got[:1] if t < t_true - 2_000_000_000)
        print(
            f"  [{v}] events {c['events']} FALSE {c['FALSE']} (of which before any skull run: {c['EARLY']}) MISSED {c['MISSED']}"
        )


def main() -> int:
    half, variants = sys.argv[1], sys.argv[2:]
    confusion(half, variants)
    score_runs(half, variants)
    score_deaths(half, variants)
    return 0


if __name__ == "__main__":
    sys.exit(main())

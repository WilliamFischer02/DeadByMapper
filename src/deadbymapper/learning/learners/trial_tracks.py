"""Learner: the routes the player walked and where they stopped - durable raw material for map learning.

extract   one ``track`` item per survivor trial (trial windows from ``trial_timeline``, so menu time is
          never analysed): input samples at 20 Hz (cumulative yaw counts + key bitmask, see
          localization/track.py) so the route can be RE-INTEGRATED whenever the mouse-yaw calibration
          improves; the stops (>= 2 s without movement keys) labelled from the timeline's action labels
          (else input-only: interact held without moving); the player's own HUD status changes
          (downed / carried / hooked / dead: integration stops or crawls there, carries break the
          route); recorded optical-flow ``translating_prob`` when the session has it (stuck against a
          wall is not motion); the trial's map id. No media needed.
stops take a ``checkpoint`` item's kind where no action interval lies (FORWARD-ONLY, no version bump,
2026-12-15: sessions digested before have no such items and keep their labels).

aggregate per map: trials, minutes, metres walked, interaction stops
evaluate  counts only (map alignment quality is the map_layout learner's job)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ...core.events import MotionObserved, TrialCue, UserMark
from ...input.turn_prior import load_seed, select_prior
from ...localization.input_trace import InputTrace
from ...localization.localizer import UNCALIBRATED_DEG_PER_COUNT
from ...localization.track import TRACK_HZ, find_stops, integrate, sample_trace
from ..learner import LearnerContext
from ..session import SessionData
from .mouse_yaw import MIN_TRIAL_S, learned_yaw, plausible_dpc, settings_key, trial_windows

NAME = "trial_tracks"
PLACEHOLDER_DPC = UNCALIBRATED_DEG_PER_COUNT  # positions are re-integrated later anyway
TIMELINE_KINDS = {"generator", "exit_gate", "heal", "hook", "chest", "totem", "locker"}


def _session_dpc(session: SessionData, ctx: LearnerContext) -> tuple[float, str]:
    """The turn rate a session's routes are integrated with, best first:

    learned       the knowledge has an entry for the session's own game settings
    this_session  the session's own ``mouse_yaw`` evidence (which runs first: ``uses``) - its picture
                  CLOSURES if it has any (the flow-only estimate under-reads, 0.097 against 0.132 on the
                  laptop), else the median of what it has
    seed / carried  the prior the live app would start a trial with (``input/turn_prior.py``), wide
    placeholder   nothing at all

    The owner's first two laptop trials were integrated with the placeholder (0.04, a third of the true
    0.132): nothing was learned for those settings yet, and ``mouse_yaw`` ran AFTER this learner in the
    same digest. The batch alignment searches +- 25 % around this value, so their placement was noise."""
    got = learned_yaw(ctx.store, session.game_settings)
    if got is not None:
        return got[0], "learned"
    own = [e for e in ctx.store.evidence("mouse_yaw") if e.get("_session") == session.id and e.get("deg_per_count")]
    closed = [float(e["closure_deg_per_count"]) for e in own if plausible_dpc(e.get("closure_deg_per_count"))]
    if closed:
        return float(np.median(closed)), "this_session"
    flow = [float(e["deg_per_count"]) for e in own if plausible_dpc(e.get("deg_per_count"))]
    if flow:  # (a rate no real setup can have is no measurement: review 10)
        return float(np.median(flow)), "this_session"
    by_settings = ctx.store.section("mouse_yaw").get("by_settings", {})
    prior = select_prior(by_settings, session.game_settings, load_seed())
    if prior.deg_per_count is not None:
        return float(prior.deg_per_count), prior.source  # "carried" | "seed": k_sigma stays wide downstream
    return PLACEHOLDER_DPC, "placeholder"


def track_windows(session: SessionData, ctx: LearnerContext) -> list[tuple[int, int, int]]:
    """(index, start_ns, end_ns) of the survivor trials to extract. When the session HAS trial_timeline
    evidence, only its ``trial`` items count - never the recorded match states (trial_timeline v3 reports
    stretches under 45 s as ``trial_fragment``, and an empty timeline means "no trial here", not "unknown").
    Trials shorter than mouse_yaw.MIN_TRIAL_S are skipped either way."""
    timeline = ctx.evidence_of("trial_timeline")
    if timeline:
        wins = [
            (int(it.get("index", i)), int(it["start_ns"]), int(it["end_ns"]))
            for i, it in enumerate(timeline)
            if it.get("kind") == "trial" and it.get("role", "survivor") == "survivor"
        ]
    else:
        wins = trial_windows(session, ctx)
    return [(i, s, e) for i, s, e in wins if e - s >= int(MIN_TRIAL_S * 1e9)]


CHECKPOINT_CONF = {"label": 0.7, "offer": 0.5}
CHECKPOINT_SLACK_NS = 1_000_000_000  # the prompt shows about a step before the player stands still


def _label_stop(t0_ns: int, t1_ns: int, timeline: list[dict[str, Any]]) -> tuple[str, float, str] | None:
    best: tuple[str, float, str] | None = None
    best_overlap = 0
    for it in timeline:
        if it.get("kind") != "interaction":
            continue
        a, b = int(it.get("t0_ns", 0)), int(it.get("t1_ns", it.get("t0_ns", 0)))
        overlap = min(b, t1_ns) - max(a, t0_ns)
        if overlap > best_overlap or (overlap == best_overlap == 0 and a <= t1_ns and b >= t0_ns):
            what = str(it.get("what", ""))
            if what:
                best = (what, float(it.get("conf", 0.8)), str(it.get("source", "timeline")))
                best_overlap = max(overlap, 1)
    if best is None:
        # no action interval there, but the player stood at something (a one-second touch, an unreadable REPAIR):
        # sessions digested since 2026-12-15 carry one checkpoint per visit (perception/checkpoints.py)
        near = [
            it
            for it in timeline
            if it.get("kind") == "checkpoint"
            and it.get("what") in ("generator", "exit_gate")
            and t0_ns - CHECKPOINT_SLACK_NS <= int(it.get("t_ns", -1)) <= t1_ns + CHECKPOINT_SLACK_NS
        ]
        if near:
            it = min(near, key=lambda c: abs(int(c["t_ns"]) - t0_ns))
            # below layout_learning's 0.8: one undebounced read places a spot, it never registers two trials
            return str(it["what"]), CHECKPOINT_CONF.get(str(it.get("source", "")), 0.5), "checkpoint"
    return best


def _flow_column(session: SessionData, start_ns: int, end_ns: int, t_ms: np.ndarray) -> np.ndarray | None:
    """Recorded optical-flow translating probability, sample-and-hold at the track's samples (0..100),
    or None when the session has none in this trial."""
    ev = session.events_of(MotionObserved, start_ns, end_ns)
    if len(ev) < 10:
        return None
    ts = np.array([e.ts_ns for e in ev], dtype=np.int64)
    tp = np.array([e.translating_prob for e in ev], dtype=np.float64)
    q = start_ns + t_ms.astype(np.int64) * 1_000_000
    i = np.searchsorted(ts, q, side="right") - 1
    stale = (i < 0) | (q - ts[np.clip(i, 0, None)] > 600_000_000)  # localizer.FLOW_STALE_S
    out = np.where(stale, 1.0, tp[np.clip(i, 0, None)])
    return np.round(np.clip(out, 0.0, 1.0) * 100).astype(np.uint8)


_CUE_KIND = {TrialCue.EXIT_GATES_POWERED.value: "gates_powered", TrialCue.EXIT_GATE_OPENED.value: "gate_opened"}


def exit_cues(timeline: list[dict[str, Any]], events: list[Any], start: int, end: int) -> list[dict[str, Any]]:
    """The moments from which an escape may begin (``localization/exit_tail.EXIT_TICK_KINDS``) inside one trial
    window, in trial seconds: the HUD's gate cues, the owner's F10 and every generator-counter reading (0 = power;
    above 0 = an F10 at that time does not open the outer wall - ``exit_tail.exit_open_t``)."""
    out: list[tuple[float, str]] = []
    counter: list[tuple[float, int]] = []
    for it in timeline:
        t = int(it.get("t_ns", -1))
        if not start <= t <= end:
            continue
        if it.get("kind") == "cue" and str(it.get("cue")) in _CUE_KIND:
            out.append(((t - start) / 1e9, _CUE_KIND[str(it.get("cue"))]))
        elif it.get("kind") == "gen_counter" and it.get("remaining") is not None:
            counter.append(((t - start) / 1e9, int(it["remaining"])))
    for e in events:
        if isinstance(e, UserMark) and e.kind == "exit_gate" and start <= e.ts_ns <= end:
            out.append(((e.ts_ns - start) / 1e9, "mark_exit_gate"))
    items = [{"t_s": round(t, 2), "kind": k} for t, k in out]
    items += [{"t_s": round(t, 2), "kind": "gen_counter", "remaining": r} for t, r in counter]
    return sorted(items, key=lambda c: (c["t_s"], c["kind"]))


class TrialTracksLearner:
    name = NAME
    # 3: timeline windows only (no match-state fallback when it exists), trials >= MIN_TRIAL_S
    # 4: the session's own turn rate first (mouse_yaw runs before this learner; closures before flow), then
    #    the turn-rate prior, never the placeholder while anything is known
    # 5: round 7 - the exit moments per trial ("cues": gates powered / a gate opened / F10 and every generator-counter
    #    reading, for the exit tail of the batch alignment); route_m as track.integrate computes it (without the
    #    counts made while hooked once camera_owner.DROP_CLAMPED_OFFLINE is on - if that switch changes after a
    #    build shipped 5, this needs 6)
    version = 5
    requires: tuple[str, ...] = ("trial_timeline",)
    uses: tuple[str, ...] = ("mouse_yaw",)  # its fresh evidence of THIS session is this learner's turn rate
    needs_media = False
    title = "Routes walked"

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        trace = InputTrace.from_events(session.events)
        if len(trace) == 0:
            return []
        timeline = ctx.evidence_of("trial_timeline")
        dpc, dpc_src = _session_dpc(session, ctx)
        items: list[dict[str, Any]] = []
        trials = {t.index: t for t in session.trials}
        tl_trials = {int(it.get("index", -1)): it for it in timeline if it.get("kind") == "trial"}
        for index, start, end in track_windows(session, ctx):
            ctx.checkpoint()
            samples = sample_trace(trace, start, end, TRACK_HZ)
            tp = _flow_column(session, start, end, samples.t_ms)
            if tp is not None:
                samples.tp = tp
            statuses_ts = [
                (round((int(it["t_ns"]) - start) / 1e9, 2), str(it.get("status")))
                for it in timeline
                if it.get("kind") == "status" and start <= int(it.get("t_ns", -1)) <= end and it.get("status")
            ]
            route = integrate(samples, dpc, statuses=statuses_ts)
            stops = []
            for st in find_stops(samples):
                t0 = start + int(st.t0_s * 1e9)
                t1 = start + int(st.t1_s * 1e9)
                lab = _label_stop(t0, t1, timeline)
                if lab is not None:
                    what, conf, source = lab
                elif st.looks_like_interaction:
                    what, conf, source = "interact?", 0.5, "input"
                else:
                    what, conf, source = "idle", 0.3, "input"
                stops.append(
                    {
                        "t0_s": round(st.t0_s, 2),
                        "t1_s": round(st.t1_s, 2),
                        "m1_frac": round(st.m1_frac, 2),
                        "what": what,
                        "conf": round(conf, 2),
                        "source": source,
                        "x": round(float(route.x[st.i0]), 2),
                        "y": round(float(route.y[st.i0]), 2),
                        "len_m": round(float(route.length[st.i0]), 1),
                    }
                )
            statuses = [{"t_s": t_s, "status": st} for t_s, st in statuses_ts]
            cues = exit_cues(timeline, session.events, start, end)
            tl = tl_trials.get(index, {})
            map_id = tl.get("map_id") or (trials[index].map_id if index in trials else None)
            items.append(
                {
                    "kind": "track",
                    "trial": index,
                    "map_id": map_id,
                    "start_ns": start,
                    "end_ns": end,
                    "duration_s": round((end - start) / 1e9, 1),
                    "hz": TRACK_HZ,
                    "samples": samples.to_json(),
                    "stops": stops,
                    "statuses": statuses,
                    "cues": cues,
                    "settings": settings_key(session.game_settings),
                    "dpc_used": dpc,
                    "dpc_source": dpc_src,
                    "route_m": round(float(route.length[-1]) if len(route.length) else 0.0, 1),
                }
            )
        return items

    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
        by: dict[str, dict[str, Any]] = {}
        for e in evidence:
            if e.get("kind") != "track":
                continue
            key = str(e.get("map_id") or "unknown")
            m = by.setdefault(key, {"trials": 0, "minutes": 0.0, "route_m": 0.0, "interaction_stops": 0})
            m["trials"] += 1
            m["minutes"] = round(m["minutes"] + float(e.get("duration_s", 0.0)) / 60.0, 1)
            m["route_m"] = round(m["route_m"] + float(e.get("route_m", 0.0)), 1)
            m["interaction_stops"] += sum(1 for s in e.get("stops", []) if s.get("what") not in ("idle",))
        return {"by_map": by, "trials": sum(v["trials"] for v in by.values())}

    def evaluate(self, evidence: list[dict[str, Any]], knowledge: dict[str, Any]) -> dict[str, float]:
        return {"trials": float(knowledge.get("trials", 0)), "maps": float(len(knowledge.get("by_map", {})))}

    def describe(self, knowledge: dict[str, Any]) -> list[str]:
        n = int(knowledge.get("trials", 0))
        if not n:
            return []
        km = sum(float(v.get("route_m", 0.0)) for v in knowledge.get("by_map", {}).values()) / 1000.0
        maps = len([k for k in knowledge.get("by_map", {}) if k != "unknown"])
        return [
            f"Routes: {n} trial{'s' if n != 1 else ''}"
            + (f" on {maps} map{'s' if maps != 1 else ''}" if maps else "")
            + f", {km:.1f} km walked"
        ]

    def level(self, knowledge: dict[str, Any]) -> float:
        return float(min(1.0, int(knowledge.get("trials", 0)) / 20.0))


LEARNERS = [TrialTracksLearner()]

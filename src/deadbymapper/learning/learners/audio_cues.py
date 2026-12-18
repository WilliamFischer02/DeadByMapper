"""Audio lane learner: what the game's trial-wide sound cues sound like on this PC.

    extract   per labelled cue moment (HUD generator counter, hook/sacrifice portraits, manual labels):
              a 16 kHz snippet around it; background snippets from the rest of the trial; and (v4) the band steps
              of every WHOLE trial (0.58 MB per 10 minutes) - what the held-out test listens to
    aggregate per cue: fit the template on all sessions (shrinkage LDA, audio/cues.py) and judge it the way the app
              would use it - folds by session, thresholds chosen inside the folds, false alarms counted on whole
              held-out trials, PER SETUP (audio/cue_folds.py); write models.npz
    evaluate  per cue and setup: held-out detection, false alarms per trial-hour, the bar's precision, the control

Labels come from the vision ``trial_timeline`` evidence (``requires``) and from manual labels
(knowledge/labels/<session>.json). A label teaches only if its sound confirms it (unless its reader is
trusted), and a cue publishes for a setup only if that setup's own held-out whole trials pass the bar
(``cue_folds.verdict``) and the shifted-label control falls to chance.

Evidence sidecars are short snippets of the game's own audio (what the player heard) and band levels of whole trials
(24 log band levels per 100 ms, no waveform: speech is not usefully recoverable from them, a coarse impression of the
sound may be), stored only in the local knowledge directory - never in the repository. Nothing thins the whole-trial
files (~3.5 MB per trial-hour); they count in the extracted-data budget (``digest.kept_bytes``). The aggregate is
BOUNDED: it judges per setup the newest ``cue_folds.MAX_TRIAL_H_PER_SETUP`` trial-hours and reads one trial at a time.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ...audio import cue_folds
from ...audio import cues as cuelib
from ...audio.training import audio16k, cue_moments, from_pcm16, timeline_of, to_pcm16, trial_spans
from ...core.events import MatchState, MatchStateChanged, TrialCue
from ..learner import LearnerContext, breathe
from ..session import SessionData

log = logging.getLogger(__name__)

NEG_SNIPPET_S = 6.0
NEG_EVERY_S = 12.0  # one background snippet per 12 s of eligible trial audio ...
NEG_MAX_S = 180.0  # ... up to 3 minutes per session
MAX_NEG_ROWS = 20000  # cap on background patches per cue model (subsampled evenly)
PRE_ROLL_S = 20.0  # whole-trial steps begin this long before IN_MATCH: the detector's 15 s ambient history is warm
MAX_TRIAL_S = 3600.0  # bounded in TIME: a "trial" longer than an hour is a misread, its steps are not kept
CUE_TITLES = {
    TrialCue.GENERATOR_COMPLETED: "Generator done sound",
    TrialCue.EXIT_GATES_POWERED: "Exit gates powered sound",
    TrialCue.EXIT_GATE_OPENED: "Exit gate opening sound",
    TrialCue.SURVIVOR_HOOKED: "Hook scream",
    TrialCue.SURVIVOR_SACRIFICED: "Sacrifice sound",
}
TARGET_EXAMPLES = 10  # examples per cue at which a topic counts as well established
# The publishing bar and the held-out test live in audio/cue_folds.py (whole held-out trials, per setup).
# Labels at or above this reader confidence are trusted (the HUD generator counter reports 0.9; the hook /
# sacrifice portrait reader 0.6 - it reported 20 hooks in one trial): only untrusted labels must be
# confirmed by their sound.
TRUSTED_LABEL_CONF = 0.8


@dataclass
class _Data:
    positives: dict[TrialCue, list[cuelib.PositiveExample]]
    negatives: list[np.ndarray]  # step arrays
    negatives_by_session: dict[str, list[np.ndarray]]
    background_s: float
    trials: int
    trial_s: float = 0.0
    whole: list[cue_folds.WholeTrial] | None = None  # v4: whole trials IN THE WINDOW (steps read when scored)
    setups: dict[str, dict[str, str]] | None = None  # session -> setup fields
    left_out: dict[str, dict[str, Any]] | None = None  # setup key -> trials left out of the window (newest_window)
    out_of_window: frozenset[str] = frozenset()  # sessions older than their setup's window: their snippets are not read


class AudioCuesLearner:
    name = "audio_cues"
    # 2: labels delivered twice (timeline + manual file) are counted once
    # 3: snippets with missing audio blocks are not extracted (starved recordings); examples must be
    #    confirmed by their sound; silence / dropout backgrounds are not scored; publish needs held-out
    #    precision (PUBLISH_MIN_*)
    # 4: band steps of every whole trial (``trial_steps``) and the setup in the summary; trial numbers follow the
    #    timeline's (a rejected trial's items are sieved out); judged on whole held-out trials per setup
    version = 4
    game_audio_only = True  # the digest purges this learner's evidence for sessions that are not game-only
    requires: tuple[str, ...] = ("trial_timeline",)  # its HUD-derived moments label the sounds
    needs_media = True
    title = "Trial sounds"

    def __init__(self) -> None:
        self._cache: tuple[tuple, _Data] | None = None
        self._judged: dict[TrialCue, cue_folds.CueJudgement] = {}
        self.held_out_quality = True  # False (benches only): skip the held-out test; nothing publishes

    # ------------------------------------------------------------------ extract
    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        if not session.has_audio or not getattr(session, "audio_game_only", True):
            return []  # never learn from (or keep snippets of) sound that may contain other apps
        timeline = timeline_of(session, ctx)
        spans = trial_spans(session, timeline)
        moments = cue_moments(timeline, spans)
        numbers = _trial_numbers(timeline, spans)
        out_dir = ctx.sidecar_dir or ctx.store.evidence_dir(self.name, session.id)
        items: list[dict[str, Any]] = []
        busy: list[tuple[int, int]] = []
        for k, m in enumerate(moments):
            spec = cuelib.CUE_SPECS.get(m.cue)
            if spec is None:
                continue
            lo, hi = spec.snippet_window()
            a, b = m.t_ns + int(lo * 1e9), m.t_ns + int(hi * 1e9)
            busy.append((a - int(2e9), b + int(2e9)))
            got = audio16k(session, a, b)
            if got is None:
                continue
            y, first_ns = got
            fname = f"pos_{k:03d}_{m.cue.value}.npy"
            np.save(out_dir / fname, to_pcm16(y))
            items.append(
                {
                    "kind": "positive",
                    "cue": m.cue.value,
                    "t_ns": m.t_ns,
                    "label_s": round((m.t_ns - first_ns) / 1e9, 4),
                    "file": fname,
                    "sr": 16000,
                    "label_source": m.source,
                    "conf": m.conf,
                    "trial": next((numbers[i] for i, (s, e) in enumerate(spans) if s <= m.t_ns <= e), -1),
                }
            )
        # background: evenly spread snippets of in-trial audio away from every labelled moment
        trial_s = sum((e - s) / 1e9 for s, e in spans)
        eligible = _subtract(spans, busy)
        total = sum((e - s) / 1e9 for s, e in eligible if (e - s) / 1e9 >= NEG_SNIPPET_S)
        n_neg = int(min(NEG_MAX_S, total / NEG_EVERY_S * NEG_SNIPPET_S) // NEG_SNIPPET_S)
        starts = _spread(eligible, n_neg, NEG_SNIPPET_S)
        neg_s = 0.0
        for k, s in enumerate(starts):
            got = audio16k(session, s, s + int(NEG_SNIPPET_S * 1e9))
            if got is None:
                continue
            y, first_ns = got
            fname = f"neg_{k:03d}.npy"
            np.save(out_dir / fname, to_pcm16(y))
            neg_s += y.size / 16000
            items.append({"kind": "negative", "file": fname, "start_ns": first_ns, "sr": 16000})
        whole, skipped = self._whole_trials(session, ctx, spans, numbers, moments, out_dir)
        items += whole
        items.append(
            {
                "kind": "summary",
                "trials": len(spans),
                "trial_s": round(trial_s, 1),
                "background_s": round(neg_s, 1),
                "moments": {c.value: sum(1 for m in moments if m.cue == c) for c in TrialCue},
                "game_volume": session.game_settings.get("MainVolume"),
                "setup": cuelib.setup_of(session.game_settings),
                "whole_trials": len(whole),
                "whole_skipped": skipped,
            }
        )
        return items

    def _whole_trials(
        self,
        session: SessionData,
        ctx: LearnerContext,
        spans: list[tuple[int, int]],
        numbers: list[int],
        moments: list[Any],
        out_dir: Path,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """The band steps of each whole trial, 20 s before IN_MATCH to its end, float32 (0.58 MB per 10 minutes): what
        the held-out test runs the detector over. Only a trial whose sound is COMPLETE (a starved stretch glues the
        surviving blocks together at the wrong times - ``audio16k`` refuses it) and no longer than ``MAX_TRIAL_S``."""
        items: list[dict[str, Any]] = []
        skipped: list[str] = []
        openings = _openings(session)
        for k, (a, b) in enumerate(spans):
            ctx.checkpoint()  # seconds of work per trial: a trial that starts waits, a closing app ends it here
            s0, opening = next(((t, o) for t, o in openings if a - int(30e9) <= t <= b), (a, False))
            if (b - s0) / 1e9 > MAX_TRIAL_S:
                skipped.append(f"trial {numbers[k]}: longer than {MAX_TRIAL_S / 60:.0f} minutes")
                continue
            got = audio16k(session, s0 - int(PRE_ROLL_S * 1e9), b)
            if got is None:
                skipped.append(f"trial {numbers[k]}: sound incomplete")
                continue
            y, first_ns = got
            steps = cuelib.steps_of(y).astype(np.float32)
            del y
            if steps.shape[0] == 0:
                skipped.append(f"trial {numbers[k]}: no sound")
                continue
            fname = f"trial_{numbers[k]:03d}.npy"
            np.save(out_dir / fname, steps)
            items.append(
                {
                    "kind": "trial_steps",
                    "trial": numbers[k],  # a rejected trial's steps are sieved out like its other items
                    "file": fname,
                    "first_ns": int(first_ns),
                    "s0_ns": int(s0),
                    "end_ns": int(b),
                    "opening": bool(opening),
                    "steps": int(steps.shape[0]),
                    "moments": [[m.cue.value, int(m.t_ns)] for m in moments if a <= m.t_ns <= b],
                }
            )
        return items, skipped

    # ------------------------------------------------------------------ data loading (cached)
    def _load(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> _Data:
        key = tuple((e.get("_session"), e.get("file"), e.get("kind")) for e in evidence)
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        pos: dict[TrialCue, list[cuelib.PositiveExample]] = {}
        negs: list[np.ndarray] = []
        by_sess: dict[str, list[np.ndarray]] = {}
        bg_s = 0.0
        trials = 0
        trial_s = 0.0
        setups: dict[str, dict[str, str]] = {}
        whole_items: list[dict[str, Any]] = []
        for e in evidence:  # the setups first: they decide the window
            sess = str(e.get("_session", ""))
            if e.get("kind") == "summary":
                setup = e.get("setup")
                if isinstance(setup, dict):
                    setups[sess] = {str(k): str(v) for k, v in setup.items()}
                elif e.get("game_volume") not in (None, ""):  # v3: the volume is all it recorded (a poorer key)
                    setups[sess] = {"MainVolume": str(e["game_volume"])}
            elif e.get("kind") == "trial_steps":
                whole_items.append(e)
        # BOUNDED (review of m20, S2): the newest MAX_TRIAL_H_PER_SETUP trial-hours of each setup are judged, and the
        # snippets of sessions older than a setup's window are not even read - memory and time do not grow with the
        # number of sessions once the window is full
        everything = [w for w in (_whole_trial(e, ctx.store, self.name, setups) for e in whole_items) if w is not None]
        whole, left_out = cue_folds.newest_window(everything)
        out_of_window = _sessions_out_of_window(setups, left_out)
        wanted: dict[str, list[str]] = {}
        for e in evidence:
            if e.get("kind") in ("positive", "negative") and str(e.get("_session", "")) not in out_of_window:
                wanted.setdefault(str(e.get("_session", "")), []).append(str(e.get("file", "")))
        steps_of_session = {
            sess: SessionSteps.load(Path(ctx.store.evidence_dir(self.name, sess)), files)
            for sess, files in wanted.items()
        }
        for e in evidence:
            sess = str(e.get("_session", ""))
            if e.get("kind") == "summary":
                trials += int(e.get("trials", 0))
                trial_s += float(e.get("trial_s", 0.0))
                continue
            if e.get("kind") not in ("positive", "negative") or sess not in steps_of_session:
                continue
            got = steps_of_session[sess].get(str(e.get("file", "")))
            if got is None:
                continue
            steps, n_samples = got
            if e["kind"] == "positive":
                try:
                    cue = TrialCue(e["cue"])
                except (KeyError, ValueError):
                    continue
                trusted = e.get("label_source") == "manual" or float(e.get("conf", 0.0)) >= TRUSTED_LABEL_CONF
                pe = cuelib.PositiveExample(steps, float(e["label_s"]) / cuelib.STEP_S, sess, trusted)
                pos.setdefault(cue, []).append(pe)
            else:
                negs.append(steps)
                by_sess.setdefault(sess, []).append(steps)
                bg_s += n_samples / 16000
        for cache in steps_of_session.values():
            cache.save()  # only where something was (re)computed
        data = _Data(pos, negs, by_sess, bg_s, trials, trial_s, whole, setups, left_out, frozenset(out_of_window))
        self._cache = (key, data)
        return data

    # ------------------------------------------------------------------ aggregate
    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
        data = self._load(evidence, ctx)
        self._judged = {}  # never report a cue's quality from an earlier aggregate
        whole = (data.whole if self.held_out_quality else []) or []  # the window's trials (see ``_load``)
        left_out = data.left_out or {}
        positives, negatives = data.positives, data.negatives_by_session
        # the setups that were judged: every full key a whole trial was recorded under
        setups = {cuelib.setup_key(t.setup): dict(t.setup) for t in whole if t.setup}
        models: list[cuelib.CueModel] = []
        cues: dict[str, Any] = {}
        not_learned: dict[str, str] = {}
        # every cue's models first; then each trial is read ONCE, scored by every cue (the cues of one background
        # length share its medians) and dropped: one trial's steps in memory at a time
        order = sorted(positives, key=lambda c: (cuelib.CUE_SPECS[c].bg_steps, list(cuelib.CUE_SPECS).index(c)))
        judges: dict[TrialCue, cue_folds.CueJudge] = {}
        for cue in order:
            spec = cuelib.CUE_SPECS.get(cue)
            if spec is None or not positives[cue]:
                continue
            try:
                judges[cue] = cue_folds.CueJudge(spec, positives[cue], negatives, whole, setups, breathe)
            finally:
                cuelib.clear_row_cache()
        for i, t in enumerate(whole):
            breathe()
            try:
                feats = cue_folds.TrialPatches(t)
            except (OSError, ValueError) as exc:
                log.warning("audio_cues: whole trial %s of %s unreadable (%s): left out", t.trial, t.session, exc)
                continue
            for judge in judges.values():
                judge.add(i, feats)
            del feats
        for cue, judge in judges.items():
            examples = positives[cue]
            spec = judge.spec
            judged = judge.finish()
            final = judged.final
            if final is None:
                not_learned[cue.value] = judged.why_not
                log.info("audio_cues: %s not learned: %s", cue.value, judged.why_not)
                continue
            self._judged[cue] = judged
            w, off, scale = final.w[judged.shrink]
            used = len(final.accepted)
            offsets = [(final.onsets[i] - examples[i].label_step) * cuelib.STEP_S for i in final.accepted]
            model = cuelib.CueModel(
                cue=cue,
                pattern_steps=spec.pattern_steps,
                bg_steps=spec.bg_steps,
                w=w,
                offset=off,
                scale=scale,
                threshold=float(judged.default_threshold),
                refractory_s=spec.refractory_s,
                examples=used,
                sessions=final.sessions,
                onset_offset_s=float(np.median(offsets)) if offsets else 0.0,
                publish=False,  # never the flat flag: a v4 section publishes per setup (``cuelib.setup_entry``)
                calibrated=used >= 8 and final.sessions >= 2,
            )
            judgements = {}
            for key, j in judged.setups.items():
                published, withheld = j.published, j.withheld
                if published and used < spec.min_examples:
                    published, withheld = False, f"needs {spec.min_examples} confirmed examples"
                judgements[key] = {
                    "label": cuelib.setup_label(setups[key]),
                    "threshold": j.threshold,
                    "published": published,
                    "withheld": withheld,
                    "held_out": j.held_out,
                    "control": j.control,
                }
            model.withheld = _summary(judgements, used, spec)
            models.append(model)
            cues[cue.value] = {
                **cuelib.model_meta(model),
                "setups": judgements,
                "shrink": judged.shrink,
                "rejected": {str(i): r for i, r in sorted(final.rejected.items())},
                "onsets_s": [round(o, 2) for o in offsets],
            }
        del judges
        cues = {
            c.value: cues[c.value] for c in cuelib.CUE_SPECS if c.value in cues
        }  # one order, whatever was fitted first
        trusted = all(j.control_ok for j in self._judged.values())
        bad = ", ".join(c.value for c, j in self._judged.items() if not j.control_ok)
        if not trusted:
            for meta in cues.values():  # nothing is published by a test that finds what is not there
                for j in meta["setups"].values():
                    j["published"] = False
        directory = ctx.store.section_dir(cuelib.SECTION)
        models_id = cuelib.save_models(models, directory) if models else ""
        return {
            "cues": cues,
            "models_file": cuelib.MODELS_FILE,
            "models_id": models_id,
            "examples": {c.value: len(positives.get(c, [])) for c in cuelib.CUE_SPECS},  # labelled, in the window
            "window": {
                "max_trial_h_per_setup": cue_folds.MAX_TRIAL_H_PER_SETUP,
                "left_out": {
                    k: {kk: v for kk, v in d.items() if kk != "cutoff"} | {"older_than": d["cutoff"]}
                    for k, d in sorted(left_out.items())
                },
                "snippet_sessions_left_out": len(data.out_of_window),
            },
            "not_learned": not_learned,
            "trials": data.trials,
            "background_s": round(data.background_s, 1),
            "feature": {"bands": 24, "step_s": cuelib.STEP_S, "kind": "log bands 60-7000 Hz, 16 kHz stream"},
            "calibrated": any(m.calibrated for m in models),
            "trusted": trusted,
            "trust_note": ""
            if trusted
            else f"the shifted-label control found sounds where there were none ({bad}): nothing is published",
            "setups": {
                k: {
                    "label": cuelib.setup_label(f),
                    "fields": f,
                    "whole_trials": sum(1 for t in whole if cuelib.pools_into(t.setup, f)),
                    "trial_h": round(sum(t.hours for t in whole if cuelib.pools_into(t.setup, f)), 3),
                }
                for k, f in sorted(setups.items())
            },
            "evaluation": {
                "kind": "whole held-out trials, folds by session, thresholds chosen inside the folds",
                "outer_folds": cue_folds.OUTER_FOLDS,
                "inner_folds": cue_folds.INNER_FOLDS,
                "target": cue_folds.TARGET,
                "min_trial_h": cue_folds.MIN_TRIAL_H,
                "min_labels": cue_folds.MIN_LABELS,
                "min_detection": cue_folds.PUBLISH_MIN_DETECTION,
                "min_precision": cue_folds.PUBLISH_MIN_PRECISION,
                "whole_trials": len(whole),
            },
        }

    # ------------------------------------------------------------------ evaluate
    def evaluate(self, evidence: list[dict[str, Any]], knowledge: dict[str, Any]) -> dict[str, float]:
        """Per cue and setup, from the last aggregate's held-out whole trials: detection, false alarms per trial-hour,
        the bar's precision estimate, trial-hours, moments and the shifted-label control."""
        if self._cache is None:
            return {}
        data = self._cache[1]
        metrics: dict[str, float] = {"background_s": data.background_s, "whole_trials": float(len(data.whole or []))}
        for cue, judged in self._judged.items():
            for key, j in judged.setups.items():
                name = f"{cue.value}.{cuelib.setup_label(cuelib.setup_fields(key))}"
                h = j.held_out
                for k in ("detection", "fa_per_trial_h", "precision_est", "trial_h", "labels"):
                    if isinstance(h.get(k), (int, float)):
                        metrics[f"{name}.{k}"] = float(h[k])
                metrics[f"{name}.control_detection"] = float(j.control["detection"])
                metrics[f"{name}.published"] = float(j.published)
        return metrics

    # ------------------------------------------------------------------ player-facing
    def describe(self, knowledge: dict[str, Any]) -> list[str]:
        out = []
        examples = knowledge.get("examples", {})
        cues = knowledge.get("cues", {})
        not_learned = knowledge.get("not_learned", {})
        for cue, title in CUE_TITLES.items():
            n = int(examples.get(cue.value, 0))
            if n == 0:
                continue
            meta = cues.get(cue.value)
            if meta is None:  # the fit failed: nothing trained, nothing is listened for
                why = not_learned.get(cue.value, "not learned yet")
                out.append(f"{title}: {_n(n, 'labelled moment')}, nothing learned ({why})")
                continue
            used = int(meta.get("examples", 0))  # the CONFIRMED examples the model was trained on
            sessions = int(meta.get("sessions", 1))
            line = f"{title}: trained on {_n(used, 'example')} from {_n(sessions, 'session')}"
            if used != n:
                line += f" ({n - used} of {n} labelled moments not confirmed by their sound)"
            setups = meta.get("setups")
            if isinstance(setups, dict):  # v4: judged per setup
                in_use = [str(j.get("label")) for j in setups.values() if j.get("published")]
                if in_use and knowledge.get("trusted", True):
                    line += " - in use on " + " and ".join(in_use)
                else:
                    line += f" - not used yet: {meta.get('withheld') or 'not tested on whole trials yet'}"
            elif meta.get("publish"):
                line += " - in use"
            elif meta.get("withheld"):
                line += f" - not used yet: {meta['withheld']}"
            else:
                line += f" - not used yet: needs {cuelib.CUE_SPECS[cue].min_examples} confirmed examples"
            out.append(line)
        return out

    def level(self, knowledge: dict[str, Any]) -> float:
        cues = knowledge.get("cues", {})  # what TRAINED counts, not what was labelled
        vals = [min(1.0, int(cues.get(c.value, {}).get("examples", 0)) / TARGET_EXAMPLES) for c in cuelib.CUE_SPECS]
        return float(np.mean(vals)) if vals else 0.0


# --------------------------------------------------------------------------- per-session feature cache
STEPS_CACHE = "steps_cache.npz"
# Bump when ``cuelib.steps_of`` (the 16 kHz -> 100 ms band steps front end) changes: every cache is then rebuilt.
STEPS_CACHE_VERSION = 1


class SessionSteps:
    """The band steps of one session's snippets, kept beside them (``<evidence>/audio_cues/<session>/steps_cache.npz``).

    Computing the steps of ~3000 snippets (one file open, one FFT pass each) was a third of the aggregate; read from
    one file per session it is a second. The cache is extracted data like the snippets: it lives in the session's
    sidecar folder, so a re-extraction or a purge (which delete that folder) takes it along, and it counts against
    the extracted-data budget (about 10 % of the snippets). Each entry is checked against its snippet's size and
    modification time on every read; whatever does not match is computed from the snippet again. The file is
    written whole (temporary file, then replaced): a process that ends at any line leaves the old cache or none,
    never a wrong one. A cache that cannot be read or written is only slower."""

    def __init__(self, folder: Path, entries: dict[str, tuple[int, int, int, np.ndarray]]) -> None:
        self.folder = folder
        self.entries = entries  # file -> (size, mtime_ns, samples, steps)
        self.dirty = False

    @classmethod
    def load(cls, folder: Path, files: list[str]) -> SessionSteps:
        entries: dict[str, tuple[int, int, int, np.ndarray]] = {}
        try:
            with np.load(folder / STEPS_CACHE) as z:
                meta = json.loads(bytes(z["meta"]).decode())
                if meta.get("version") == STEPS_CACHE_VERSION:
                    for name, (size, mtime, samples, key) in meta["files"].items():
                        entries[name] = (int(size), int(mtime), int(samples), z[key])
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            entries = {}  # none yet, or unreadable: computed again
        me = cls(folder, {})
        for name in files:
            me._fill(name, entries.get(name))
        return me

    def _fill(self, name: str, cached: tuple[int, int, int, np.ndarray] | None) -> None:
        path = self.folder / name
        try:
            st = path.stat()
        except OSError:
            log.warning("audio_cues: missing sidecar %s", path)
            return
        if cached is not None and (cached[0], cached[1]) == (st.st_size, st.st_mtime_ns):
            self.entries[name] = cached
            return
        try:
            y = from_pcm16(np.load(path))
        except (OSError, ValueError):
            log.warning("audio_cues: missing sidecar %s", path)
            return
        self.entries[name] = (st.st_size, st.st_mtime_ns, int(y.size), cuelib.steps_of(y))
        self.dirty = True

    def get(self, name: str) -> tuple[np.ndarray, int] | None:
        e = self.entries.get(name)
        return None if e is None else (e[3], e[2])

    def save(self) -> None:
        if not self.dirty or not self.entries:
            return
        arrays = {f"s{k}": e[3] for k, e in enumerate(self.entries.values())}
        files = {name: [e[0], e[1], e[2], f"s{k}"] for k, (name, e) in enumerate(self.entries.items())}
        meta = json.dumps({"version": STEPS_CACHE_VERSION, "files": files}).encode()
        tmp = self.folder / (STEPS_CACHE + ".tmp.npz")
        try:
            np.savez(tmp, meta=np.frombuffer(meta, dtype=np.uint8), **arrays)
            os.replace(tmp, self.folder / STEPS_CACHE)
            self.dirty = False
        except OSError:
            log.info("audio_cues: could not keep the band steps of %s (only slower next time)", self.folder.name)
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)


# --------------------------------------------------------------------------- helpers
def _whole_trial(
    item: dict[str, Any], store: Any, learner: str, setups: dict[str, dict[str, str]]
) -> cue_folds.WholeTrial | None:
    sess = str(item.get("_session", ""))
    try:
        path = Path(store.evidence_dir(learner, sess)) / str(item["file"])
        if not path.is_file():
            raise OSError(f"missing {path.name}")
        moments = []
        for c, t in item.get("moments", []):
            try:
                moments.append((TrialCue(c), int(t)))
            except ValueError:
                continue
        return cue_folds.WholeTrial(
            sess,
            int(item.get("trial", -1)),
            None,  # read when the trial is scored (the aggregate streams the trials)
            int(item["first_ns"]),
            int(item["s0_ns"]),
            int(item["end_ns"]),
            bool(item.get("opening", False)),
            moments,
            setups.get(sess, {}),
            str(path),
        )
    except (OSError, ValueError, KeyError, TypeError):
        log.warning("audio_cues: whole trial %s of %s unreadable", item.get("trial"), sess)
        return None


def _sessions_out_of_window(setups: dict[str, dict[str, str]], left_out: dict[str, dict[str, Any]]) -> set[str]:
    """Sessions older than the window of a setup their key pools into (only where the window left trials out)."""
    cut = [(cuelib.setup_fields(k), d["cutoff"]) for k, d in left_out.items()]
    if not cut:
        return set()
    return {s for s, f in setups.items() if any(cuelib.pools_into(f, full) and s < c for full, c in cut)}


def _openings(session: Any) -> list[tuple[int, bool]]:
    """(time, opening) of every entry into IN_MATCH; an opening follows a loading screen and was not started by hand
    (as ``AudioKnowledge._on_state``: only then does the earliest-time game rule hold)."""
    events_of = getattr(session, "events_of", None)
    if events_of is None:
        return []
    out, prev = [], None
    for e in events_of(MatchStateChanged):
        if e.state == MatchState.IN_MATCH and prev != MatchState.IN_MATCH:
            out.append((int(e.ts_ns), prev == MatchState.LOADING and not e.manual))
        prev = e.state
    return out


def _trial_numbers(timeline: list[dict[str, Any]], spans: list[tuple[int, int]]) -> list[int]:
    """The number of each span as the timeline (and so ``rejected.Sieve``) knows it: the index of the timeline trial
    that overlaps it most, else its position."""
    trials = [t for t in timeline if t.get("kind") == "trial" and isinstance(t.get("index"), int)]
    out = []
    for k, (a, b) in enumerate(spans):
        best, best_ov = k, 0
        for t in trials:
            ov = min(b, int(t.get("end_ns", 0))) - max(a, int(t.get("start_ns", 0)))
            if ov > best_ov:
                best, best_ov = int(t["index"]), ov
        out.append(best)
    return out


def _summary(judgements: dict[str, dict[str, Any]], used: int, spec: cuelib.CueSpec) -> str:
    """One line for the cue: where it is withheld and why ("" when it is in use on every judged setup)."""
    if used < spec.min_examples:
        return f"needs {spec.min_examples} confirmed examples"
    if not judgements:
        return "not tested on whole trials yet"
    parts = [f"{j['label']}: {j['withheld']}" for j in judgements.values() if not j["published"]]
    return "; ".join(parts)


def _subtract(spans: list[tuple[int, int]], busy: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out = []
    for a, b in spans:
        cur = [(a, b)]
        for x, y in busy:
            nxt = []
            for s, e in cur:
                if y <= s or x >= e:
                    nxt.append((s, e))
                    continue
                if x > s:
                    nxt.append((s, x))
                if y < e:
                    nxt.append((y, e))
            cur = nxt
        out.extend(cur)
    return out


def _spread(spans: list[tuple[int, int]], n: int, length_s: float) -> list[int]:
    """``n`` snippet starts spread evenly over the usable parts of ``spans``."""
    L = int(length_s * 1e9)
    usable = [(a, b - L) for a, b in spans if b - a >= L]
    total = sum(b - a for a, b in usable)
    if n <= 0 or not usable:
        return []
    out = []
    for k in range(n):
        pos = (k + 0.5) / n * total
        for a, b in usable:
            if pos <= b - a:
                out.append(int(a + pos))
                break
            pos -= b - a
    return out


def _n(k: int, word: str) -> str:
    return f"{k} {word}{'' if k == 1 else 's'}"


LEARNERS = [AudioCuesLearner()]

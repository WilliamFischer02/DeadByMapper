"""The whole-trial held-out judgement of the trial-sound cues (audio/cue_folds.py, audio_cues v4), on SYNTHETIC sound:
every vectorised shortcut equals the code it replaces, the firing rules equal the streaming detector, no model scores a
trial it was fitted with, the bar and the control say what they should, and a setup is judged on its own trials."""

from __future__ import annotations

import numpy as np
import pytest

from deadbymapper.audio import cue_folds as cf
from deadbymapper.audio import cues as cuelib
from deadbymapper.core.events import TrialCue

SR = 16000
GEN = cuelib.CUE_SPECS[TrialCue.GENERATOR_COMPLETED]
LAPTOP = {"MainVolume": "60", "ResolutionSizeX": "2560", "ResolutionSizeY": "1600", "UseHeadphones": "True"}
DESKTOP = {"MainVolume": "40", "ResolutionSizeX": "1920", "ResolutionSizeY": "1080", "UseHeadphones": "True"}


def _tone(f0: float, dur: float, amp: float) -> np.ndarray:
    t = np.arange(int(dur * SR)) / SR
    x = sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, 5))
    env = np.minimum(1, t / 0.02) * np.minimum(1, (dur - t) / 0.05)
    return (amp * env * x).astype(np.float32)


def _world(rng: np.random.Generator, dur: float, cues_at: list[float], distractors: int = 6) -> np.ndarray:
    x = (0.03 * rng.standard_normal(int(dur * SR))).astype(np.float32)
    for t in cues_at:
        c = _tone(800.0, 1.2, 0.08)
        i = int(t * SR)
        x[i : i + c.size] += c[: x.size - i]
    for t in rng.uniform(1.0, dur - 1.0, distractors):
        c = _tone(float(rng.uniform(300, 2500)), 0.8, 0.06)
        i = int(t * SR)
        x[i : i + c.size] += c[: x.size - i]
    return x


def _steps_world() -> list[np.ndarray]:
    """Snippets with silence, a dropout and a cue: the background check has to refuse some starts."""
    rng = np.random.default_rng(3)
    a = cuelib.steps_of(_world(rng, 12.0, [6.0]))
    b = cuelib.steps_of(_world(rng, 9.0, []))
    b[:15] = cuelib.SILENCE_DB - 20  # sound switching on
    c = cuelib.steps_of(_world(rng, 20.0, [10.0]))
    c[60:66] -= 40  # a dropout
    return [a, b, c]


# --------------------------------------------------------------------------- the shortcuts equal what they replace
@pytest.mark.parametrize(("p", "b"), [(10, 20), (20, 30), (3, 20)])
def test_patches_of_many_snippets_at_once_are_each_snippets_own(p, b):
    arrays = _steps_world()
    starts = [np.arange(0, a.shape[0], 2) for a in arrays]
    x, rows = cf.snippet_patches(arrays, p, b, starts)
    for a, s, r in zip(arrays, starts, rows, strict=True):
        want, idx = cuelib.patches(a, p, b, s)
        got = {int(v): x[k] for v, k in zip(s.tolist(), r.tolist(), strict=True) if k >= 0}
        assert sorted(got) == idx.tolist()
        for v, row in zip(idx.tolist(), want, strict=True):
            np.testing.assert_array_equal(got[v], row)


def test_whole_trial_patches_are_the_detectors_patches():
    a = np.vstack(_steps_world())
    t = cf.WholeTrial("S", 0, a.astype(np.float32), 0, 0, 10**10, False, [], {})
    feats = cf.TrialPatches(t)
    for p, b in ((10, 20), (20, 30), (15, 20)):
        s, x = feats.patches(p, b)
        want, idx = cuelib.patches(t.steps.astype(np.float64), p, b, range(a.shape[0]))
        assert s.tolist() == idx.tolist()
        np.testing.assert_array_equal(x, want)


def _examples(n: int, seed: int = 1, sessions: int = 3) -> list[cuelib.PositiveExample]:
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        onset = 6.0 + float(rng.uniform(-0.5, 0.5))  # the label jitters around the sound
        y = _world(rng, 13.0, [onset], distractors=2)
        out.append(cuelib.PositiveExample(cuelib.steps_of(y), 6.0 / cuelib.STEP_S, f"S{k % sessions}", False))
    return out


def test_vectorised_alignment_is_the_alignment():
    ex = _examples(9)
    p, b = GEN.pattern_steps, GEN.bg_steps
    folds = cf.CueFolds(GEN, ex, {}, cf.Plan.of([]))
    for subset in (list(range(9)), [0, 3, 4, 8], [5]):
        want = cuelib.align([(ex[i].steps, *folds.win[i]) for i in subset], p, b)
        got = folds._align.align(subset)
        assert [got[i] for i in subset] == want


def test_leave_one_out_medians_from_one_sort_are_the_medians():
    rng = np.random.default_rng(0)
    a = np.round(rng.normal(size=(9, 7)), 1)  # ties on purpose
    accepted = [10, 11, 12, 13, 14, 15, 16, 17, 18]
    got = cf._loo_medians(a, accepted, [*accepted, 99])
    for j, i in enumerate(accepted):
        np.testing.assert_array_equal(got[i], np.median(np.delete(a, j, axis=0), axis=0))
    np.testing.assert_array_equal(got[99], np.median(a, axis=0))
    even = cf._loo_medians(a[:8], accepted[:8], accepted[:8])
    for j, i in enumerate(accepted[:8]):
        np.testing.assert_array_equal(even[i], np.median(np.delete(a[:8], j, axis=0), axis=0))


def test_the_sound_check_is_the_sound_check():
    ex = _examples(10)
    for i in (2, 7):  # labels with no cue at all: the sound must not confirm them
        rng = np.random.default_rng(40 + i)
        ex[i] = cuelib.PositiveExample(cuelib.steps_of(_world(rng, 13.0, [])), ex[i].label_step, ex[i].session, False)
    p, b = GEN.pattern_steps, GEN.bg_steps
    folds = cf.CueFolds(GEN, ex, {}, cf.Plan.of([]))
    idx = list(range(10))
    onsets = folds._align.align(idx)
    want = cuelib.confirm_examples(ex, [onsets[i] for i in idx], p, b)
    got = folds._confirm(idx, onsets)
    assert got[0] == want[0] and got[1] == want[1]
    assert 2 not in got[0] or 7 not in got[0]


# --------------------------------------------------------------------------- the detector's rules
def _trained_model() -> cuelib.CueModel:
    rng = np.random.default_rng(11)
    pos = _examples(12, seed=4)
    negs = [cuelib.steps_of(_world(rng, 30.0, [])) for _ in range(6)]
    model, _ = cuelib.fit_cue_model(GEN, pos, negs)
    model.publish = True
    return model


@pytest.mark.parametrize("opening", [True, False])
def test_firing_on_batch_scores_is_what_the_streaming_detector_publishes(opening):
    model = _trained_model()
    model.threshold = 0.5  # low: plenty of crossings, refractory and guard both matter
    rng = np.random.default_rng(8)
    pre = 20.0
    cues_at = [pre + t for t in (5.0, 6.5, 12.0, 40.0, 41.0, 70.0)]  # two inside the guard, two inside the refractory
    y = _world(rng, pre + 90.0, cues_at, distractors=12)
    first = 10**12
    s0 = first + int(pre * 1e9)
    published = []
    det = cuelib.CueDetector([model], publish=published.append, active=False)
    for i in range(0, y.size, 160):
        ts = first + int((i + 160) * 1e9 / SR)
        if not det.active and ts >= s0:
            det.active = True
            det.trial_started(s0 if opening else None)
        det.feed(y[i : i + 160], ts)
    spec = cuelib.CUE_SPECS[model.cue]
    steps = cuelib.steps_of(y)
    trial = cf.WholeTrial("S", 0, steps.astype(np.float32), first, s0, first + int(len(y) * 1e9 / SR), opening, [], {})
    starts, x = cf.TrialPatches(trial).patches(model.pattern_steps, model.bg_steps)
    scores = (x @ model.w - model.offset) / model.scale
    got = cf.trial_fires(spec, trial, starts, scores, model.threshold)
    assert got == [e.ts_ns for e in published]
    assert len(got) >= 3


def test_published_follows_refractory_guard_and_mute():
    d = np.array([0, 1, 2, 3, 10, 11, 12, 30, 31, 32, 33, 34, 35, 36, 60])
    # muted before 5, guarded 5..20, refractory 3 steps
    assert cf.published(d, 3, 5, 20) == [30, 33, 36, 60]
    assert cf.published(d, 3, 5, 5) == [10, 30, 33, 36, 60]  # not an opening: no guard
    assert cf.published(np.array([3, 4, 5, 6]), 3, 5, 5) == [6]  # the muted crossing at 3 runs the clock


def test_matching_takes_the_first_free_cue_in_each_window():
    spec = GEN  # window: label - 4.5 s .. label + 5.5 s
    s = 10**9
    hits, lags, used = cf.match([10 * s, 11 * s, 30 * s], [12 * s, 13 * s, 50 * s], spec)
    assert hits == 2 and lags == [-2.0, -2.0] and used == {0, 1}


# --------------------------------------------------------------------------- the bar
def test_the_bar_and_what_is_missing():
    ok, why, det, prec = cf.verdict(40, 32, 2, 5.0)
    assert ok and why == "" and det == 0.8 and prec == pytest.approx(32 / 37)
    ok, why, *_ = cf.verdict(40, 16, 0, 5.0)
    assert not ok and "detection 40%" in why
    # 10 found per hour, 1 false: the rule of three's bound passes at 12 / (10 - 4) = 2 h, the minimum is 3 h
    ok, why, *_ = cf.verdict(12, 10, 1, 1.0)
    assert not ok and why == "needs about 2.0 more trial-hours"
    ok, why, *_ = cf.verdict(30, 20, 30, 4.0)
    assert not ok and "too many" in why
    ok, why, *_ = cf.verdict(40, 32, 2, 2.0)  # good enough, but measured on too few hours
    assert not ok and why == "needs about 1.0 more trial-hours"


def test_the_threshold_is_the_lowest_that_reaches_the_target():
    hits = np.array([10, 10, 9, 8, 5] + [0] * (len(cf.GRID) - 5), dtype=float)
    false = np.array([9, 4, 1, 0, 0] + [0] * (len(cf.GRID) - 5), dtype=float)
    assert cf.choose(hits, false, 12) is None  # 8 / (8 + 0 + 3) = 0.73 at best: no threshold reaches 0.85
    assert cf.choose(hits * 3, false, 36) == 2  # 27 / (27 + 1 + 3) = 0.87, 27 of 36 found


def test_the_control_moves_every_label_by_20_to_60_s_the_same_way_every_time():
    moved = [cf.shifted("S1", 10**12 + k * 10**9) - (10**12 + k * 10**9) for k in range(200)]
    assert all(20e9 <= abs(m) <= 60e9 for m in moved)
    assert 60 < sum(m > 0 for m in moved) < 140
    assert moved == [cf.shifted("S1", 10**12 + k * 10**9) - (10**12 + k * 10**9) for k in range(200)]


# --------------------------------------------------------------------------- folds
def test_no_model_ever_scores_a_trial_of_a_session_it_learned_from():
    sessions = [f"2026-12-{d:02d}_1200{k}" for d in range(1, 15) for k in range(2)]
    plan = cf.Plan.of(sessions)
    assert plan.k == cf.OUTER_FOLDS and set(plan.outer.values()) == set(range(plan.k))
    for s in sessions:
        f, g = plan.cell(s)
        scoring = [(f, cf.NO_TRIALS)] + [(ff, g) for ff in range(plan.k) if ff != f]
        assert all(cf.Plan.leaves_out(m, plan.cell(s)) for m in scoring)
    assert not cf.Plan.leaves_out((cf.NO_TRIALS, cf.NO_TRIALS), plan.cell(sessions[0]))
    assert cf.Plan.of(sessions[:3]).k == 3  # a handful of sessions: one per fold, none empty
    # a session keeps its fold when others arrive (enough sessions for every fold)
    more = cf.Plan.of([*sessions, "2026-12-20_120000"])
    assert all(more.outer[s] == plan.outer[s] for s in sessions)


def test_setups_pool_one_way_only():
    poor = {"MainVolume": "60"}
    assert cuelib.pools_into(poor, LAPTOP) and not cuelib.pools_into(LAPTOP, poor)
    assert not cuelib.pools_into({"MainVolume": "40"}, LAPTOP) and not cuelib.pools_into({}, LAPTOP)
    assert cuelib.setup_of({"MainVolume": "60", "FieldOfView": "87", "UseHeadphones": ""}) == {"MainVolume": "60"}
    assert cuelib.setup_fields(cuelib.setup_key(LAPTOP)) == LAPTOP
    assert cuelib.setup_label(LAPTOP) == "2560x1600, volume 60, headphones"


# --------------------------------------------------------------------------- the whole procedure
def _trial_world(sid: str, setup: dict[str, str], seed: int, cue_times: list[float], dur: float = 240.0):
    rng = np.random.default_rng(seed)
    pre = 20.0
    y = _world(rng, pre + dur, [pre + t for t in cue_times], distractors=int(dur / 10))
    first = 10**12 + seed * 10**13
    s0 = first + int(pre * 1e9)
    steps = cuelib.steps_of(y)
    moments = [(TrialCue.GENERATOR_COMPLETED, s0 + int((t + 0.2) * 1e9)) for t in cue_times]  # HUD 0.2 s late
    trial = cf.WholeTrial(sid, 0, steps.astype(np.float32), first, s0, s0 + int(dur * 1e9), True, moments, setup)
    examples = []
    for _c, t in moments:
        a = int((t - first) / 1e8)
        lo, hi = GEN.snippet_window()
        k0, k1 = a + int(lo * 10), a + int(hi * 10)
        examples.append(cuelib.PositiveExample(steps[k0:k1], float(a - k0), sid, True))
    negs = [steps[k : k + 60] for k in range(400, steps.shape[0] - 60, 240)]
    return trial, examples, negs


def _judge(n_sessions: int, setup_of_session, cue_times_of_session, dur: float = 240.0) -> cf.CueJudgement:
    trials, examples, negs = [], [], {}
    for k in range(n_sessions):
        sid = f"2026-12-{k + 1:02d}_120000"
        tr, ex, ng = _trial_world(sid, setup_of_session(k), k, cue_times_of_session(k), dur)
        trials.append(tr)
        examples += ex
        negs[sid] = ng
    setups = {cuelib.setup_key(t.setup): t.setup for t in trials}
    return cf.judge_cue(GEN, examples, negs, trials, setups)


def test_a_clear_cue_passes_on_held_out_whole_trials_and_the_control_falls_to_chance(monkeypatch):
    monkeypatch.setattr(cf, "MIN_TRIAL_H", 0.5)  # 14 trials of 4 minutes
    j = _judge(14, lambda k: LAPTOP, lambda k: [40.0 + 37 * i + (k % 5) for i in range(5)])
    sj = j.setups[cuelib.setup_key(LAPTOP)]
    assert sj.held_out["trials"] == 14 and sj.held_out["labels"] == 70
    assert sj.held_out["detection"] >= 0.8 and sj.held_out["precision_est"] >= cf.PUBLISH_MIN_PRECISION
    assert sj.published and sj.threshold is not None
    assert sj.control["detection"] <= sj.control["chance"] + cf.CONTROL_MARGIN and j.control_ok
    assert sj.held_out["lag_vs_hud_s_median"] == pytest.approx(0.8, abs=0.4)  # pattern end, HUD 0.2 s late


def test_a_setup_is_judged_on_its_own_trials_and_too_little_of_it_publishes_nothing(monkeypatch):
    monkeypatch.setattr(cf, "MIN_TRIAL_H", 0.5)
    j = _judge(16, lambda k: DESKTOP if k < 3 else LAPTOP, lambda k: [40.0 + 37 * i + (k % 5) for i in range(5)])
    desk = j.setups[cuelib.setup_key(DESKTOP)]
    lap = j.setups[cuelib.setup_key(LAPTOP)]
    assert desk.held_out["trials"] == 3 and lap.held_out["trials"] == 13
    # three short trials: a threshold cannot even be chosen inside the folds (it needs ~17 moments found in training)
    assert not desk.published and desk.withheld == (
        "too few of this setup's moments (15 in 3 trials) to choose a threshold inside the folds"
        " (needs 17 found with no false alarm)"
    )
    assert lap.published


def test_a_control_that_finds_sounds_at_the_moved_labels_makes_the_judgement_distrust_itself(monkeypatch):
    monkeypatch.setattr(cf, "MIN_TRIAL_H", 0.5)
    monkeypatch.setattr(cf, "shifted", lambda session, t_ns: t_ns)  # a "control" that does not move the labels
    j = _judge(14, lambda k: LAPTOP, lambda k: [40.0 + 37 * i + (k % 5) for i in range(5)])
    sj = j.setups[cuelib.setup_key(LAPTOP)]
    assert sj.control["labels"] >= cf.MIN_LABELS and not sj.control["ok"]
    assert not j.control_ok


def test_what_the_verdict_says_when_folds_chose_no_threshold():
    """A held-out trial whose fold chose no threshold counts its moments as missed: the reason must say so, not
    "detection too low" alone (the laptop generator read 13 % with 51 of 67 trials unthresholded)."""
    assert cf.MIN_FOUND == 17  # 17 / (17 + 0 + 3) = 0.85
    ok, why = cf.unthresholded_reason(False, "x", 11, 11, 32)
    assert not ok and why == (
        "no threshold reached 50% detection at 85% estimated precision on this setup's training trials in any fold"
        " (32 moments in 11 trials)"
    )
    ok, why = cf.unthresholded_reason(False, "x", 11, 11, 3)
    assert why.startswith("too few of this setup's moments (3 in 11 trials)")
    ok, why = cf.unthresholded_reason(False, "held-out detection 13% < 50%", 67, 51, 250)
    assert not ok and why.startswith("held-out detection 13% < 50%; in 51 of 67 trials no threshold reached")
    _ok, why = cf.unthresholded_reason(
        False, "held-out detection 13% < 50% (more trials alone will not fix it)", 67, 51, 250
    )
    assert why.startswith(
        "held-out detection 13% < 50%; in 51 of 67"
    )  # with folds lacking a threshold, more trials might
    assert cf.unthresholded_reason(True, "", 67, 2, 250) == (True, "")  # passed although two folds found none
    assert cf.unthresholded_reason(False, "y", 67, 0, 250) == (False, "y")


# --------------------------------------------------------------------------- review of m20: S2, N3, N7
def _meta_trial(sid: str, hours: float, setup: dict[str, str], k: int = 0) -> cf.WholeTrial:
    s0 = 10**12
    return cf.WholeTrial(sid, k, None, s0 - 2 * 10**10, s0, s0 + int(hours * 3.6e12), True, [], setup, "unused")


def test_the_window_never_holds_more_than_its_cap_per_setup_whatever_is_fed():
    """S2: the judgement is bounded - per setup at most MAX_TRIAL_H_PER_SETUP trial-hours, the NEWEST ones."""
    rng = np.random.default_rng(3)
    for n in (0, 5, 60, 400):
        trials = [
            _meta_trial(f"2026-{1 + i // 28:02d}-{1 + i % 28:02d}_1200{i % 60:02d}", float(rng.uniform(0.05, 0.6)),
                        LAPTOP if i % 3 else DESKTOP, i)
            for i in range(n)
        ]  # fmt: skip
        kept, left = cf.newest_window(trials)
        for setup in (LAPTOP, DESKTOP):
            key = cuelib.setup_key(setup)
            mine = [t for t in trials if t.setup == setup]
            held = [t for t in kept if t.setup == setup]
            assert sum(t.hours for t in held) <= cf.MAX_TRIAL_H_PER_SETUP
            if held and len(held) < len(mine):  # what is kept is the newest, what is left out is counted
                assert min(t.session for t in held) >= max(t.session for t in mine if t not in held)
                assert left[key]["trials"] == len(mine) - len(held)
                assert left[key]["cutoff"] == min(t.session for t in held)
            else:
                assert key not in left
    assert cf.MAX_TRIAL_H_PER_SETUP >= 3 * cf.MIN_TRIAL_H


def _world_of(n: int, setup_of, times_of):
    trials, examples, negs = [], [], {}
    for k in range(n):
        sid = f"2026-12-{k + 1:02d}_120000"
        tr, ex, ng = _trial_world(sid, setup_of(k), k, times_of(k))
        trials.append(tr)
        examples += ex
        negs[sid] = ng
    return trials, examples, negs, {cuelib.setup_key(t.setup): t.setup for t in trials}


def _run_judge(trials, examples, negs, setups) -> cf.CueJudge:
    judge = cf.CueJudge(GEN, examples, negs, trials, setups)
    for i, t in enumerate(trials):
        judge.add(i, cf.TrialPatches(t))
    judge.verdict = judge.finish()
    return judge


def test_a_folds_threshold_ignores_its_held_out_trials_and_the_published_one_is_never_below_the_folds(monkeypatch):
    """N7: the threshold a fold applies to its held-out trials is chosen without them - making their sound louder,
    noisier, anything, does not move it. N3: the published threshold is at least the lowest threshold a fold chose."""
    monkeypatch.setattr(cf, "MIN_TRIAL_H", 0.5)
    trials, examples, negs, setups = _world_of(
        14, lambda k: LAPTOP, lambda k: [40.0 + 37 * i + (k % 5) for i in range(5)]
    )
    key = cuelib.setup_key(LAPTOP)
    before = _run_judge(trials, examples, negs, setups)
    sj = before.verdict.setups[key]
    assert sj.held_out["fold_thresholds"] and sj.threshold is not None
    assert sj.threshold >= min(sj.held_out["fold_thresholds"])
    f = before.plan.outer[trials[0].session]
    assert before.fold_thresholds[key][f] is not None
    rng = np.random.default_rng(11)
    changed = list(trials)
    for i, t in enumerate(trials):
        if before.plan.outer[t.session] == f:  # every held-out trial of fold f: a different sound altogether
            noisy = (t.steps + rng.normal(0, 3.0, t.steps.shape)).astype(np.float32)
            changed[i] = cf.WholeTrial(t.session, t.trial, noisy, t.first_ns, t.s0_ns, t.end_ns, t.opening,
                                       t.moments, t.setup)  # fmt: skip
    after = _run_judge(changed, examples, negs, setups)
    assert after.fold_thresholds[key][f] == before.fold_thresholds[key][f]
    assert after.verdict.setups[key].held_out != sj.held_out  # ... while its held-out score did change


def test_trials_are_streamed_one_at_a_time_and_read_from_disk(tmp_path, monkeypatch):
    """S2: a trial's steps are read when it is scored and dropped after; the judgement is the same as with the steps
    in memory."""
    import gc
    import weakref

    monkeypatch.setattr(cf, "MIN_TRIAL_H", 0.5)
    trials, examples, negs, setups = _world_of(
        12, lambda k: LAPTOP, lambda k: [40.0 + 37 * i + (k % 5) for i in range(5)]
    )
    lazy = []
    for t in trials:
        p = tmp_path / f"{t.session}.npy"
        np.save(p, t.steps)
        lazy.append(cf.WholeTrial(t.session, t.trial, None, t.first_ns, t.s0_ns, t.end_ns, t.opening, t.moments,
                                  t.setup, str(p)))  # fmt: skip
    alive: weakref.WeakSet = weakref.WeakSet()
    most = [0]
    judge = cf.CueJudge(GEN, examples, negs, lazy, setups)
    for i, t in enumerate(lazy):
        feats = cf.TrialPatches(t)
        alive.add(feats)
        gc.collect()
        most[0] = max(most[0], len(alive))
        judge.add(i, feats)
        del feats
    assert most[0] == 1
    key = cuelib.setup_key(LAPTOP)
    assert (
        judge.finish().setups[key].held_out == _run_judge(trials, examples, negs, setups).verdict.setups[key].held_out
    )

"""PerceptionPipeline: one frame in, typed observations out - the same code live and offline.

``process(image, ts_ns)`` runs the cheap screen classifier on every call and schedules the expensive
readers by state (all rates are maxima; each reader also self-throttles on ``ts_ns``):

    state            readers
    intro / early    map title OCR (4 Hz, stops after 3 agreeing reads the identifier would believe)
    in_match         gen counter (4 Hz), progress label OCR (3 Hz), portraits (2 Hz), collapse bar (2 Hz),
                     heart + optical flow (every call), the player's acts at fixed places (player_acts.py:
                     score feed <= 2 Hz behind a cheap gate, the prompt only around presses of the vault /
                     pallet key, which the caller hands in with ``on_press``)
    tally / result   match-result words (from the classifier's text anchors) -> own DEAD / ESCAPED

A trial starts at the first intro / in-match reading after a non-trial screen and ends at a confirmed
tally / lobby reading; readers are reset at trial start. A menu during a trial is the game's Esc menu
drawn over it (the live state machine's rule, ``MENU_ENDS_TRIAL_NS``): it ends the trial only when it
stays that long, and then the trial ends where the menu began. Nothing here touches the bus - the
caller (PerceptionService live, the trial_timeline learner offline) publishes ``FrameResult.events``.

A running action (``InteractionObserved``) ends when its label is gone, and AT ONCE when the player's
own state takes the bar over (RECOVER / WIGGLE read) or the portrait says downed / carried / hooked /
dead - the language-free bar must not keep a repair alive through a RECOVER bar.

Checkpoints (checkpoints.py, m14): every generator / gate switch / hook the player stands at, ONE per visit,
in ``FrameResult.checkpoints``. Evidence: the action label (one read is enough - no debounce), the offer row
"REPAIR" / "OPEN ESCAPE" at the bottom centre (3 Hz, behind a cheap ink gate) - the prompt alone means the
player is within arm's reach. The bar keeps a visit alive, never opens one. Only in a trial that began on
screen (not SPECTATE), never after the own death / escape; movement keys (``on_move``) decide a pause.

Aspect ratio: the classifier decides the HUD layout from the frames (hud_layout.py); whenever its
layout changes the readers here are re-pointed (regions, portrait / progress-bar geometry). While the
layout is undecided the title and action-label OCR read the union of the candidate boxes and the other
readers use the model leading the vote. At 16:9 nothing changes.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np

from ..capture.regions import HudLayout, Region, load_regions
from ..core.events import (
    CheckpointObserved,
    Event,
    InteractionObserved,
    MapCandidate,
    PlaceObserved,
    PlayerStatus,
    PlayerStatusObserved,
)
from ..world.map_registry import MapRegistry
from .checkpoints import Checkpoint, CheckpointTracker, OfferReader
from .digits import GlyphDigitReader
from .exit_gate import GateModel, GateOpeningInference, GateSighter
from .heart import HeartSample, VisualHeartReader
from .hud_reader import CollapseBarReader, GenCounterReader, PortraitTracker
from .map_identifier import OCR_ACCEPT
from .map_title import MapTitleReader
from .motion_flow import HFOV_DEG, FlowMotionEstimator
from .ocr import OcrBackend
from .player_acts import BUSY_WITHIN_S, ActReader, PlayerAct
from .prompt_reader import BAR_VISIBLE, ProgressReader, progress_bar_score
from .screen_features import analysis_gray
from .screen_text import TextSpotter, UiStrings, load_ui_strings
from .state_classifier import ScreenClassifier, ScreenReading, StoreFactory
from .state_machine import AGREE as SM_AGREE
from .state_machine import MENU_ENDS_TRIAL_NS
from .state_machine import MIN_CONF as SM_MIN_CONF

TRIAL_LABELS = ("intro", "in_match")
# a trial whose intro was missed still began on screen if the HUD follows a loading screen this closely
REAL_START_AFTER_LOADING_NS = 60_000_000_000
END_LABELS = ("tally", "lobby")  # end a trial on two agreeing reads; "menu" only after MENU_ENDS_TRIAL_NS;
# "loading" on SM_AGREE reads in a row, as the live state machine
TITLE_WINDOW_S = 15.0  # read the title during the intro and the first seconds of the trial
# own states in which the player cannot be working on anything (a running action ends at once)
OWNED_STATES = frozenset({PlayerStatus.DOWNED, PlayerStatus.CARRIED, PlayerStatus.HOOKED, PlayerStatus.DEAD})
# a press of the vault / pallet key in these own states is a wiggle / struggle, never a pallet or a vault
NO_ACT_STATES = frozenset(s.value for s in OWNED_STATES)
ACTS_END_STATES = frozenset({PlayerStatus.DEAD.value, PlayerStatus.ESCAPED.value})
STALE_PRESS_NS = 2_000_000_000
PRESS_QUEUE_MAX = 64  # presses waiting for the next analysed frame (bounded: a stuck key cannot grow it)
# The portrait column's m21 reader (hud_reader, docs/research/2026-12-18/hud.md) in the live app and --replay. OFF: on
# the held-out half it removed 15 of 15 false and 14 of 15 missed teammate hooks and all 10 missed own hooks, but one
# pre-registered criterion read strictly (per-read recall of a teammate's "carried" read, 17/17 -> 16/17, n = 17) and
# two teammate deaths it misses (34 of 36) keep it off until the lead decides. True: the m21 reader.
PORTRAITS_M21_LIVE = False


def place_event(a: PlayerAct) -> PlaceObserved:
    """The contract's event for a settled act; published when settled, placed at ``act_ns``."""
    return PlaceObserved(
        ts_ns=a.confirmed_ns or a.ts_ns,
        kind=str(a.kind),
        act_ns=a.ts_ns,
        detail=a.detail,
        confidence=a.confidence,
        source=a.source,
    )


@dataclass
class StageStats:
    calls: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    ms: dict[str, float] = field(default_factory=lambda: defaultdict(float))

    def add(self, stage: str, ms: float) -> None:
        self.calls[stage] += 1
        self.ms[stage] += ms

    def summary(self) -> dict[str, tuple[int, float]]:
        """stage -> (calls, mean ms per call)."""
        return {k: (self.calls[k], self.ms[k] / max(self.calls[k], 1)) for k in sorted(self.calls)}


@dataclass(frozen=True, slots=True)
class FrameResult:
    reading: ScreenReading
    events: list[Event]
    heart: HeartSample | None = None
    in_trial: bool = False
    # the player stood at a generator / gate switch / hook (one per visit, perception/checkpoints.py)
    checkpoints: tuple[Checkpoint, ...] = ()


class PerceptionPipeline:
    def __init__(
        self,
        registry: MapRegistry,
        ocr: OcrBackend | None = None,
        *,
        regions: dict[str, Region] | None = None,
        strings: UiStrings | None = None,
        hud_scale: float = 1.0,
        heart_enabled: bool = True,
        flow_enabled: bool = True,
        hfov_deg: float = HFOV_DEG,
        gate_models: list[GateModel] | None = None,
        store_factory: StoreFactory | None = None,
        portraits_legacy: bool | None = None,
    ) -> None:
        """``portraits_legacy``: read the portrait column as trial_timeline v6 did (hud_reader.PortraitTracker);
        None: as ``PORTRAITS_M21_LIVE`` says (default: the v6 reader)."""
        if portraits_legacy is None:
            portraits_legacy = not PORTRAITS_M21_LIVE
        base = regions or load_regions()
        regs = {k: v.scaled(hud_scale) for k, v in base.items()}
        self.regions = regs
        self.spotter = TextSpotter(ocr)
        self.strings = strings or load_ui_strings("en")
        self.classifier = ScreenClassifier(
            base, self.spotter, self.strings, hud_scale=hud_scale, store_factory=store_factory
        )
        self._layout_version = -1
        self.digits = GlyphDigitReader(ocr)
        self.gens = GenCounterReader(
            regs["gen_counter"], self.digits, agree=3, gen_icon=regs.get("gen_icon"), gates_icon=regs.get("gates_icon")
        )
        self.collapse = CollapseBarReader(regs["collapse_bar"]) if "collapse_bar" in regs else None
        self.portraits = PortraitTracker(hud_scale=hud_scale, legacy=portraits_legacy)
        self.progress = ProgressReader(regs["progress_label"], self.spotter, self.strings, hud_scale=hud_scale)
        self.flow = FlowMotionEstimator(hfov_deg=hfov_deg) if flow_enabled else None
        self.hud_scale = hud_scale
        self.layout: HudLayout = self.classifier.layout
        self.gate_open = GateOpeningInference()
        self.gate_sighter = GateSighter(gate_models, hfov_deg=hfov_deg)  # silent without learned models
        self.title = MapTitleReader(regs["intro_map_title"], self.spotter, registry)
        self.heart = VisualHeartReader(regs["heart_search"]) if heart_enabled else None
        self.acts = ActReader(self.spotter, regs) if "score_feed" in regs else None
        self.offers = OfferReader(self.spotter, regs["interaction_prompt"]) if "interaction_prompt" in regs else None
        self.checkpoints = CheckpointTracker()
        self._cp_open = False  # checkpoints only in a trial that began on screen (see _start_trial)
        self._moving: bool | None = None  # a movement key is held (on_move); None: not known
        self._presses: deque[int] = deque(maxlen=PRESS_QUEUE_MAX)  # filled by on_press (any thread)
        self._acts_open = False  # the score feed / prompt may be read now (see _start_trial)
        self.stats = StageStats()
        self.in_trial = False
        self.trial_start_ns: int | None = None
        self.trial_end_ns: int | None = None  # where the last trial ended (a long menu: where it began)
        self.menu_since_ns: int | None = None  # a menu has been showing during the trial since then
        self.trial_index = -1
        self._end_votes = 0
        self._loading_run = 0  # loading reads in a row during the trial (see process)
        self._last_gens_ns = -(10**18)
        self._last_portrait_ns = -(10**18)
        self._last_collapse_ns = -(10**18)
        self._title_votes: dict[str, int] = defaultdict(int)
        self._result_published = False
        self._last_loading_ns = -(10**18)

    # ------------------------------------------------------------------ helpers
    def _timed(self, stage: str, fn, *args):
        t0 = time.perf_counter()
        try:
            return fn(*args)
        finally:
            self.stats.add(stage, (time.perf_counter() - t0) * 1000.0)

    def _start_trial(self, ts_ns: int, *, real_start: bool = False) -> None:
        """``real_start``: the trial began on screen (intro, or the HUD right after a loading screen) -
        only then may the portrait column learn each slot's own portrait (hud_reader.PortraitTracker)."""
        self.in_trial = True
        self.trial_start_ns = ts_ns
        self.trial_end_ns = None
        self.menu_since_ns = None
        self.trial_index += 1
        self._end_votes = 0
        self._loading_run = 0
        self.gens.reset()
        self.portraits.reset(learn_refs=real_start)
        self.progress.reset()
        self.title.reset()
        if self.collapse is not None:
            self.collapse.reset()
        if self.flow is not None:
            self.flow.reset()
        self.gate_open.reset()
        self.gate_sighter.reset()
        self._title_votes.clear()
        self._result_published = False
        if self.heart is not None:
            self.heart.reset()
        if self.acts is not None:
            self.acts.reset()
        self.checkpoints.reset()
        if self.offers is not None:
            self.offers.reset()
        # a checkpoint is the PLAYER's visit: not in a "trial" entered from the scoreboard (SPECTATE shows another
        # player's camera and prompts) or joined late - the same rule as the score feed below
        self._cp_open = real_start
        self._presses.clear()
        # the score feed is the player's own only in a trial that began on screen: a "trial" entered from the
        # scoreboard (SPECTATE) or joined late may show another player's feed - closed without evidence
        self._acts_open = real_start

    def _end_trial(self, ts_ns: int, out: list[Event]) -> None:
        if self.progress.interp.active is not None:
            out.append(
                InteractionObserved(
                    ts_ns=ts_ns, kind=self.progress.interp.active, active=False, detail=self.progress.interp.detail
                )
            )
            self.progress.interp.reset()
        if self.heart is not None and self.heart.present:
            self.heart.reset()
        self.in_trial = False
        self.trial_end_ns = ts_ns
        self.menu_since_ns = None
        self.portraits.reset()  # the trial's portraits (references) do not sit in memory through menus
        self.checkpoints.flush(ts_ns)
        self._cp_open = False
        if self.acts is not None:  # what is settled now is final; nothing of the trial stays in memory
            out.extend(place_event(a) for a in self.acts.flush(ts_ns))
        self._presses.clear()

    def _acts_after_menu(self, ts_ns: int, out: list[Event]) -> None:
        """A "menu" in a trial is the Esc menu - or a misread scoreboard, after which SPECTATE shows another
        player's HUD. The acts stay open only if the player was in play when it came: own status last
        healthy / injured and generators still to do; otherwise they are closed for this trial (review 11)."""
        if self.acts is None or not self._acts_open:
            return
        own = self.portraits.states[0]
        if own in (PlayerStatus.HEALTHY.value, PlayerStatus.INJURED.value) and (self.gens.value or 0) > 0:
            return
        self._acts_open = False
        self._presses.clear()
        out.extend(place_event(a) for a in self.acts.flush(ts_ns))
        self.acts.reset()

    def on_move(self, held: bool | None) -> None:
        """Whether a movement key is held now (the caller's own input, gated; None: unknown). Only tells the
        checkpoint tracker whether the player walked away from an object."""
        self._moving = held

    def _checkpoints(self, image_bgr: np.ndarray, ts_ns: int, label_read: bool) -> list[Checkpoint]:
        """Generator / gate / hook visits from the action label (read this frame?), the offer row and the bar."""
        if not self._cp_open:
            return []
        own = self.portraits.states[0]
        if own in ACTS_END_STATES:
            self._cp_open = False  # out of the trial: the screen may follow someone else from here
            self.checkpoints.flush(ts_ns)
            return []
        label: tuple[str, ...] = ()
        bar = False
        if label_read and self.progress.last is not None:
            label = self.progress.last.phrases
            if not label and self.checkpoints.open_kinds:
                bar = progress_bar_score(image_bgr, self.layout) >= BAR_VISIBLE
        offer: tuple[str, ...] = ()
        if (
            self.offers is not None
            and own not in NO_ACT_STATES
            and "interaction_prompt" not in self.classifier.union_regions
        ):
            offer = self.offers.read(image_bgr, ts_ns) or ()
        gens = self.gens.value if self.gens.value is not None and self.gens.value >= 0 else None
        return self.checkpoints.update(
            ts_ns, label=label, offer=offer, bar=bar, own=own, gens=gens, moving=self._moving
        )

    def on_press(self, ts_ns: int) -> None:
        """A press of the vault / pallet key (thread-safe; only queues the time - read on the next frame)."""
        self._presses.append(ts_ns)

    def _player_acts(self, image_bgr: np.ndarray, ts_ns: int) -> list[Event]:
        """The player's own pallet drops, vaults, basement exits (``in_match`` frames only)."""
        acts = self.acts
        if acts is None or not self._acts_open or "score_feed" in self.classifier.union_regions:
            # (an undecided trial layout reads through the UNION of the candidates' boxes - at 16:10 that
            # reaches the challenge tracker under the feed: nothing is read or queued until it is decided)
            self._presses.clear()
            return []
        if self.portraits.states[0] in ACTS_END_STATES:
            # the player is out (dead): from here the screen may follow someone else - settle what was
            # seen, read nothing more this trial, keep nothing in memory
            self._acts_open = False
            self._presses.clear()
            done = [place_event(a) for a in acts.flush(ts_ns)]
            acts.reset()
            return done
        acts.on_frame(image_bgr, ts_ns)
        while self._presses and self._presses[0] <= ts_ns:
            t = self._presses.popleft()
            if ts_ns - t > STALE_PRESS_NS:
                continue  # waited through non-trial frames (a menu over the trial): its prompt is long gone
            if self.portraits.states[0] in NO_ACT_STATES:
                continue  # wiggling, struggling: never a pallet or a vault
            last = self.progress.last
            busy = bool(last and last.phrases and abs(t - last.ts_ns) <= BUSY_WITHIN_S * 1e9)
            acts.on_press(t, busy=busy)
        return [place_event(a) for a in acts.poll(ts_ns)]

    def _gate_opening(self, image_bgr: np.ndarray, ts_ns: int) -> list[InteractionObserved]:
        powered = self.gens.value == 0
        known = self.progress.interp.active is not None or bool(self.progress.last and self.progress.last.phrases)
        bar = powered and not known and progress_bar_score(image_bgr, self.layout) >= BAR_VISIBLE
        collapse = self.collapse.seen_ns if self.collapse is not None else None
        return self.gate_open.update(
            ts_ns, gates_powered=powered, bar_visible=bar, label_known=known, collapse_ns=collapse
        )

    def _use_layout(self) -> None:
        """Point the readers at the classifier's current layout (regions incl. per-PC calibration)."""
        c = self.classifier
        self._layout_version = c.layout_version
        regs, union = c.regions, c.union_regions
        self.regions = regs
        self.layout = c.layout
        self.gens.region = regs["gen_counter"]
        self.gens.gen_icon = regs.get("gen_icon")
        self.gens.gates_icon = regs.get("gates_icon")
        if self.collapse is not None and "collapse_bar" in regs:
            self.collapse.region = regs["collapse_bar"]
        self.portraits.set_layout(c.layout)
        self.progress.region = union.get("progress_label") or regs["progress_label"]
        if self.offers is not None:
            self.offers.set_region(regs["interaction_prompt"])
        self.progress.layout = c.layout
        self.title.region = union.get("intro_map_title") or regs["intro_map_title"]
        self.title.alt_regions = c.alternatives("intro_map_title")  # each candidate's own box while open
        if self.heart is not None:
            self.heart.region = regs["heart_search"]
        if self.acts is not None:  # union of the candidates while undecided; names blacked out by the spotter
            self.acts.set_regions(
                union.get("score_feed") or regs["score_feed"],
                union.get("interaction_prompt") or regs["interaction_prompt"],
            )

    @property
    def layout_status(self) -> str:
        """Which HUD layout model is in use and whether it is decided (ServiceHealth detail)."""
        return self.classifier.layout_status()

    # ------------------------------------------------------------------ main entry
    def process(self, image_bgr: np.ndarray, ts_ns: int) -> FrameResult:
        out: list[Event] = []
        gray = self._timed("gray", analysis_gray, image_bgr)
        reading: ScreenReading = self._timed("classify", lambda: self.classifier.read(image_bgr, ts_ns, gray=gray))
        if self.classifier.layout_version != self._layout_version:
            self._use_layout()
        label = reading.label
        if label == "loading":
            self._last_loading_ns = ts_ns
        if self.in_trial and label != "unknown" and reading.to_event().confidence >= SM_MIN_CONF:
            # the live state machine's row of agreeing reads, for "loading" (an Esc menu, the HUD, a scoreboard
            # break it; unknown and weak reads neither count nor break it)
            self._loading_run = self._loading_run + 1 if label == "loading" else 0
        if label in TRIAL_LABELS and not self.in_trial:
            real = label == "intro" or ts_ns - self._last_loading_ns <= REAL_START_AFTER_LOADING_NS
            self._start_trial(ts_ns, real_start=real)
        elif self.in_trial and label in END_LABELS:
            self._end_votes += 1
            if self._end_votes >= 2:
                self._end_trial(ts_ns, out)
        elif self.in_trial and label == "loading":
            # Scoreboard and lobby both missed: the next trial's loading screen ends this one - on the reads the
            # live state machine needs (SM_AGREE in a row), never on one misread frame (the next trial would
            # otherwise get no title window: it never "began").
            if self._loading_run >= SM_AGREE:
                self._end_trial(ts_ns, out)
        elif self.in_trial and label == "menu":
            # The game's Esc menu drawn over the trial (same rule as the live state machine): the
            # trial goes on underneath; only a menu that stays MENU_ENDS_TRIAL_NS means the player
            # left (and the tally screen was missed). The trial then ends where the menu began.
            if self.menu_since_ns is None:
                self.menu_since_ns = ts_ns
                self._acts_after_menu(ts_ns, out)
            if ts_ns - self.menu_since_ns >= MENU_ENDS_TRIAL_NS:
                self._end_trial(self.menu_since_ns, out)
        elif label in TRIAL_LABELS:
            self._end_votes = 0
            self.menu_since_ns = None

        # own result (tally screens right after the trial)
        status = self.classifier.last_result_status
        if status and not self._result_published and self.trial_index >= 0 and label in ("tally", "unknown"):
            self._result_published = True
            st = PlayerStatus.DEAD if status == "dead" else PlayerStatus.ESCAPED
            out.append(
                PlayerStatusObserved(ts_ns=ts_ns, status=st, confidence=0.95 if st == PlayerStatus.DEAD else 0.7)
            )
            self.portraits.force_own(st.value)

        heart: HeartSample | None = None
        cps: list[Checkpoint] = []
        if self.in_trial:
            age_s = (ts_ns - (self.trial_start_ns or ts_ns)) / 1e9
            # --- map title (intro + first seconds)
            # Only on frames that ARE the trial (letterboxed intro, or the HUD is up): an unknown or
            # misread frame could be a lobby or tally screen, whose bottom-left corner is the chat.
            title_frame = label == "intro" or (label == "in_match" and age_s <= TITLE_WINDOW_S)
            if title_frame and max(self._title_votes.values(), default=0) < 3:
                self.title.may_be_unlisted = label == "intro" and self._cp_open
                cands: list[MapCandidate] = self._timed("title_ocr", self.title.update, image_bgr, ts_ns)
                # Only a read the identifier would believe is a vote. The realm line fades in BEFORE the
                # map name: on Gas Heaven three fragments of "AUTOHAVEN WRECKERS" were read as the title,
                # matched Wreckers' Yard at 0.64-0.68 - and three "agreeing reads" stopped the reader a
                # second before the real title appeared (2026-11-11, no map for that trial).
                if cands and cands[0].confidence >= OCR_ACCEPT:
                    self._title_votes[cands[0].map_id] += 1
                out.extend(cands)
            if label == "in_match":
                # --- generator counter (4 Hz: a change is stamped within 0.25 s of the swap)
                if ts_ns - self._last_gens_ns >= 250_000_000:
                    self._last_gens_ns = ts_ns
                    out.extend(self._timed("gen_counter", self.gens.update, image_bgr, ts_ns))
                # --- progress label (interactions + own-status cues)
                label_read = self.progress.due(ts_ns)
                if label_read:
                    events, cue = self._timed("progress_ocr", self.progress.update, image_bgr, ts_ns)
                    out.extend(events)
                    if cue in ("downed", "carried") and self.portraits.states[0] != cue:
                        self.portraits.force_own(cue)
                        out.append(
                            PlayerStatusObserved(
                                ts_ns=ts_ns,
                                status=PlayerStatus.DOWNED if cue == "downed" else PlayerStatus.CARRIED,
                                confidence=0.85,
                            )
                        )
                # --- portraits (own status + teammates' hooks / deaths)
                if ts_ns - self._last_portrait_ns >= 500_000_000:
                    self._last_portrait_ns = ts_ns
                    found = self._timed("portraits", self.portraits.update, image_bgr, ts_ns)
                    for e in found:
                        if isinstance(e, PlayerStatusObserved) and e.status in OWNED_STATES:
                            # the player can no longer be working on anything: end it now, not when
                            # the label misses run out (a visible RECOVER bar would keep it alive)
                            out.extend(
                                self.progress.interp.end_now(e.ts_ns, keep_being_healed=e.status == PlayerStatus.DOWNED)
                            )
                    out.extend(found)
                # --- checkpoints: the player at a generator / gate switch / hook, one per visit
                cps = self._timed("checkpoints", self._checkpoints, image_bgr, ts_ns, label_read)
                out.extend(
                    CheckpointObserved(
                        ts_ns=c.ts_ns, kind=str(c.kind), visit=c.visit, confidence=c.confidence, source=c.source
                    )
                    for c in cps
                )
                # --- end-game collapse timer (an exit gate was opened)
                if self.collapse is not None and ts_ns - self._last_collapse_ns >= 500_000_000:
                    self._last_collapse_ns = ts_ns
                    out.extend(self._timed("collapse", self.collapse.update, image_bgr, ts_ns))
                    # the player opening an exit gate: language-free (exit_gate.py)
                    out.extend(self._timed("gate_open", self._gate_opening, image_bgr, ts_ns))
                # --- exit gates on screen (only once a gate appearance has been learned)
                if self.gate_sighter.due(ts_ns):
                    out.extend(self._timed("gate_sight", self.gate_sighter.update, gray, ts_ns))
                # --- optical flow: translating? camera yaw rate? (only while the camera is ours)
                if self.flow is not None:
                    m = self._timed("flow", self.flow.update, gray, ts_ns)
                    if m is not None:
                        out.append(m)
                # --- the player's own acts at fixed places (pallet dropped, vaulted, basement left)
                out.extend(self._timed("player_acts", self._player_acts, image_bgr, ts_ns))
            # --- visual terror-radius heart (needs a steady sample rate for the beat)
            if self.heart is not None and label in ("in_match", "unknown"):
                heart, tr = self._timed("heart", self.heart.update, image_bgr, ts_ns)
                out.extend(tr)
        if not self.in_trial:
            self._presses.clear()  # a press outside a trial is nobody's pallet
        return FrameResult(reading, out, heart, self.in_trial, tuple(cps))

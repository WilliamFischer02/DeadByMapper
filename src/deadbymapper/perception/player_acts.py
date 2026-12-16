"""The player's own acts at fixed places: a pallet pulled down, a vault, time in the basement.

Offline detector (lane m12/places, docs/research/2026-12-15/2_pallets_stairs_basement.md). NOT wired into
the app: the event it would publish is a proposal for the lead.

Evidence - all of it is what the player sees on their own screen, read through ``TextSpotter`` (only
whitelisted phrases ever leave the OCR call):

* the SCORE FEED at the right edge of the trial HUD (``score_feed`` region): the game's score events for
  the PLAYER's own actions - ``PALLET DROP``, ``KILLER STUN`` (the dropped pallet hit the killer; other stuns
  exist, so a stun counts only right after a pull-down), ``VAULT`` (awarded for fast vaults),
  ``BASEMENT TIME``. A line stays on screen ~2-4 s, so a 3 Hz read does not miss it.
* the CONTEXT PROMPT under the progress bar: ``[SPACE] PULL DOWN`` next to a standing pallet,
  ``[SPACE] VAULT`` / ``FAST-VAULT`` at a window or a dropped pallet. It shows only while the act is
  possible and vanishes when it starts, so it is read in the frames just BEFORE a press of the vault /
  pallet key (space), never on a timer. After a PULL DOWN press it is read twice more (+1.0, +1.6 s): a
  pallet that fell offers VAULT there, one that did not still offers PULL DOWN.
* the press itself (Raw Input, gated): WHEN the player acted - the marker's time; the breadcrumb at that
  moment is the marker's place.

A teammate's pallet out of view, a pallet the killer broke, a vault the score feed did not report and that
no press-time prompt confirms: unknown, and stay unknown.
"""

from __future__ import annotations

import enum
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

S = 1_000_000_000

# score-feed phrases (verified on captured frames, data/game/prompts.en.json "score_feed")
FEED_PALLET_DROP = "PALLET DROP"
FEED_KILLER_STUN = "KILLER STUN"
FEED_VAULT = "VAULT"
FEED_BASEMENT = "BASEMENT TIME"
FEED_DROP_WORD = "DROP"  # PALLET DROP read without PALLET: confirms a PULL DOWN press, never alone
# context prompts (offers, read just before the key press)
PROMPT_PULL_DOWN = "PULL DOWN"
PROMPT_VAULT = "VAULT"
PROMPT_FAST_VAULT = "FAST VAULT"  # the game prints FAST-VAULT; normalise() turns the hyphen into a space

FEED_GAP_S = 3.0  # a feed line seen again after this long without it is a new score event
PRESS_GROUP_S = 0.6  # presses closer than this are one act (the player mashes the key)
MAX_GROUP_S = 2.0  # ... but a group never spans more than this (bounds how long an act stays open)
DROP_CONFIRM_S = 2.5  # PALLET DROP / KILLER STUN onset at most this long after the pull-down press
VAULT_CONFIRM_S = 4.0  # the VAULT score line comes when the vault ENDS: measured 0.4-3.7 s after the press
FEED_ONLY_LOOKBACK_S = 3.0  # a feed line without a confirmed press: the act is the last press before it
FEED_ONLY_LAG_S = (0.5, 1.4)  # ... or, with no press at all, this long before the line (drop, vault)
AFTER_READ_S = (0.3, 3.0)  # after a pull-down press: a fallen pallet offers VAULT here (measured 0.8-1.5 s)


class ActKind(enum.StrEnum):
    PALLET_DROPPED = "pallet_dropped"
    VAULTED = "vaulted"
    BASEMENT = "basement_exit"


@dataclass(frozen=True, slots=True)
class FeedSample:
    """Whitelisted phrases of one score-feed read."""

    ts_ns: int
    phrases: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PressRead:
    """A press of the vault / pallet key and the prompt phrases read in the frames just before it."""

    ts_ns: int
    prompt: tuple[str, ...] = ()
    busy: bool = False  # an action label was on screen (a skill check, wiggling): not a vault / pallet press
    after: tuple[str, ...] = ()  # prompt phrases read ``AFTER_READ_S`` after a PULL DOWN press (drop check)


@dataclass(frozen=True, slots=True)
class PlayerAct:
    kind: ActKind
    ts_ns: int  # when the act began at the player's position (the press, else estimated from the feed)
    confirmed_ns: int  # when the evidence that settles it was on screen (feed onset or the press itself)
    detail: str = ""  # pallet: "stun" when the pallet hit the killer; vault: "fast" (scored) | "" (unscored)
    confidence: float = 0.0
    source: str = ""  # "prompt+feed" | "prompt" | "feed"


def normalise_feed(phrases: Iterable[str]) -> frozenset[str]:
    """Join the words OCR splits: KILLER / STUN -> KILLER STUN, a lone BASEMENT -> BASEMENT TIME.

    Only for phrases that come out of the whitelisted vocabulary - nothing here sees raw text."""
    s = set(phrases)
    if s & {"STUN", "KILLER STUN"} or ("KILLER" in s and "STUN" in s):
        s.add(FEED_KILLER_STUN)
    if "PALLET" in s and "DROP" in s:
        s.add(FEED_PALLET_DROP)
    if "BASEMENT" in s:
        s.add(FEED_BASEMENT)
    return frozenset(s)


def feed_onsets(samples: Sequence[FeedSample], phrase: str, gap_s: float = FEED_GAP_S) -> list[int]:
    """Times at which ``phrase`` appears in the feed after at least ``gap_s`` without it."""
    out: list[int] = []
    last = None
    for smp in sorted(samples, key=lambda x: x.ts_ns):
        if phrase in normalise_feed(smp.phrases):
            if last is None or smp.ts_ns - last > gap_s * S:
                out.append(smp.ts_ns)
            last = smp.ts_ns
    return out


def group_presses(presses: Sequence[PressRead], gap_s: float = PRESS_GROUP_S) -> list[list[PressRead]]:
    groups: list[list[PressRead]] = []
    for p in sorted(presses, key=lambda x: x.ts_ns):
        if groups and p.ts_ns - groups[-1][-1].ts_ns < gap_s * S and p.ts_ns - groups[-1][0].ts_ns <= MAX_GROUP_S * S:
            groups[-1].append(p)
        else:
            groups.append([p])
    return groups


def _prompt_of(group: list[PressRead]) -> frozenset[str]:
    s: set[str] = set()
    for p in group:
        s |= set(p.prompt)
    if "PULL" in s and "DOWN" in s:
        s.add(PROMPT_PULL_DOWN)
    return frozenset(s)


def _first_in(onsets: list[int], lo: int, hi: int, used: set[int] | None = None) -> int | None:
    return next((t for t in onsets if lo <= t <= hi and (used is None or t not in used)), None)


def detect_acts(feed: Sequence[FeedSample], presses: Sequence[PressRead]) -> list[PlayerAct]:
    """Pallet drops, vaults and basement visits of the player, in time order.

    Rules (each measured on the owner's recordings; see the research note):
    * PALLET_DROPPED: a press with PULL DOWN on screen just before it, confirmed by a PALLET DROP or KILLER
      STUN line within ``DROP_CONFIRM_S`` (confidence 0.95); a PALLET DROP line with no such press (the
      prompt was missed) is still a drop, timed by the last press before it (0.8). A lone DROP read confirms
      a pull-down press (OCR loses PALLET now and then: 2026-12-14_201801 532.9) but is never a drop by
      itself (the challenge tracker "DROP 1 PALLET(S) WHILE IN CHASE" sits under the feed). A pull-down press
      without a feed line counts only when the prompt read after it offers VAULT and no longer PULL DOWN
      (the pallet lies there now; 0.85). A press that came too early leaves PULL DOWN on screen, one that
      came too late (the player was hit) leaves no prompt: neither is reported.
    * VAULTED: a press with VAULT / FAST-VAULT on screen just before it (0.9; ``fast`` when a VAULT line
      follows); a VAULT line without such a press (0.75).
    * BASEMENT: each BASEMENT TIME line onset (0.9). The marker is the breadcrumb AT the line - the player is
      inside or on the basement stairs then.
    """
    drop_feed = feed_onsets(feed, FEED_PALLET_DROP)
    lone = [
        FeedSample(x.ts_ns, (FEED_DROP_WORD,))
        for x in feed
        if FEED_DROP_WORD in x.phrases and FEED_PALLET_DROP not in normalise_feed(x.phrases)
    ]
    drop_word = feed_onsets(lone, FEED_DROP_WORD)
    stun_feed = feed_onsets(feed, FEED_KILLER_STUN)
    vault_feed = feed_onsets(feed, FEED_VAULT)
    # busy = an action label showed (a skill check): not a pallet / vault press - unless PULL DOWN was read (a
    # medkit's HEAL SELF offer shows in the label row next to it: 2026-12-14_194422 268.6). Not for VAULT: a
    # busy press with VAULT on screen did not vault twice in the recordings (194422 271.2, 231840 205.9)
    groups = [g for g in group_presses(presses) if not all(p.busy for p in g) or PROMPT_PULL_DOWN in _prompt_of(g)]
    used_feed: set[tuple[str, int]] = set()
    acts: list[PlayerAct] = []

    for g in groups:
        t = g[0].ts_ns
        pr = _prompt_of(g)
        if PROMPT_PULL_DOWN in pr:
            hi = g[-1].ts_ns + int(DROP_CONFIRM_S * S)
            f_drop = _first_in(drop_feed, t, hi, {f for k, f in used_feed if k == FEED_PALLET_DROP})
            f_stun = _first_in(stun_feed, t, hi, {f for k, f in used_feed if k == FEED_KILLER_STUN})
            f_word = None
            recent = any(a.kind == ActKind.PALLET_DROPPED and 0 <= t - a.ts_ns <= DROP_CONFIRM_S * S for a in acts)
            if f_drop is None and f_stun is None and not recent:  # mashing on is not a second drop
                f_word = _first_in(drop_word, t, hi, {f for k, f in used_feed if k == FEED_DROP_WORD})
            hits = [f for f in (f_drop, f_stun, f_word) if f is not None]
            if hits:
                if f_word is not None:
                    used_feed.add((FEED_DROP_WORD, f_word))
                if f_drop is not None:
                    used_feed.add((FEED_PALLET_DROP, f_drop))
                if f_stun is not None:
                    used_feed.add((FEED_KILLER_STUN, f_stun))
                acts.append(
                    PlayerAct(
                        ActKind.PALLET_DROPPED,
                        t,
                        min(hits),
                        detail="stun" if f_stun is not None else "",
                        confidence=0.95,
                        source="prompt+feed",
                    )
                )
            else:
                after = {x for p in g for x in p.after}
                # (recent: the key mashed through the drop - PULL DOWN lingers a moment after the first press)
                if after & {PROMPT_VAULT, PROMPT_FAST_VAULT} and PROMPT_PULL_DOWN not in after and not recent:
                    acts.append(PlayerAct(ActKind.PALLET_DROPPED, t, t, confidence=0.85, source="prompt"))
        elif pr & {PROMPT_VAULT, PROMPT_FAST_VAULT}:
            f = _first_in(
                vault_feed, t, g[-1].ts_ns + int(VAULT_CONFIRM_S * S), {f for k, f in used_feed if k == FEED_VAULT}
            )
            if f is not None:
                used_feed.add((FEED_VAULT, f))
            acts.append(
                PlayerAct(
                    ActKind.VAULTED,
                    t,
                    f if f is not None else t,
                    detail="fast" if f is not None else "",
                    confidence=0.9,
                    source="prompt+feed" if f is not None else "prompt",
                )
            )

    press_starts = [g[0].ts_ns for g in groups]

    def last_press_before(f: int) -> int | None:
        cands = [p for p in press_starts if f - int(FEED_ONLY_LOOKBACK_S * S) <= p <= f]
        return cands[-1] if cands else None

    def reported(kind: ActKind, t: int) -> bool:  # a late line for an act its press already reported
        return any(a.kind == kind and a.ts_ns == t for a in acts)

    for f in drop_feed:
        if (FEED_PALLET_DROP, f) in used_feed:
            continue
        p = last_press_before(f)
        if p is not None and reported(ActKind.PALLET_DROPPED, p):
            continue
        t = p if p is not None else f - int(FEED_ONLY_LAG_S[0] * S)
        acts.append(PlayerAct(ActKind.PALLET_DROPPED, t, f, detail="", confidence=0.8, source="feed"))
    for f in vault_feed:
        if (FEED_VAULT, f) in used_feed:
            continue
        p = last_press_before(f)
        if p is not None and reported(ActKind.VAULTED, p):
            continue
        t = p if p is not None else f - int(FEED_ONLY_LAG_S[1] * S)
        acts.append(PlayerAct(ActKind.VAULTED, t, f, detail="fast", confidence=0.75, source="feed"))
    for f in feed_onsets(feed, FEED_BASEMENT):
        acts.append(PlayerAct(ActKind.BASEMENT, f, f, confidence=0.9, source="feed"))
    return sorted(acts, key=lambda a: a.ts_ns)


# --------------------------------------------------------------------------- streaming
HISTORY_S = 40.0  # reads and presses kept (bounded memory); detect_acts runs over this window
SETTLE_S = 8.0  # an act is final this long after its last input could arrive (group 2 s + 0.6 + vault 4 s)
EMIT_MARGIN_S = 15.0  # ... and is emitted only while this far inside the window (its past is all there)


def _key_ns(a: PlayerAct) -> int:
    return max(a.ts_ns, a.confirmed_ns)


POLL_EVERY_S = 0.5  # the rules run at most this often (~0.2 ms each over a 40 s window)


class ActStream:
    """:func:`detect_acts` live: each act exactly once, as soon as nothing that may still come can change it.

    The rules look at most ~6 s past an act's press (a press group <= 2 s, its feed line <= 4 s later) and
    ~9 s before it (feed-line gaps, the last press before a line, an earlier drop). So with every input in
    time order, an act whose newest time is ``SETTLE_S`` old is final, and the same as the whole-trial
    batch would find it - provided it lies ``EMIT_MARGIN_S`` inside the kept window. ``flush`` at the end of
    a trial emits the rest (no more input will come)."""

    def __init__(self) -> None:
        self.feed: list[FeedSample] = []
        self.presses: list[PressRead] = []
        self._emitted: dict[tuple[str, int], int] = {}  # (kind, ts_ns) -> key time
        self._polled = -(1 << 62)

    def reset(self) -> None:
        self.feed.clear()
        self.presses.clear()
        self._emitted.clear()
        self._polled = -(1 << 62)

    def _new(self, acts: list[PlayerAct], lo: int, hi: int) -> list[PlayerAct]:
        out = []
        for a in acts:
            k = _key_ns(a)
            if lo <= k <= hi and (str(a.kind), a.ts_ns) not in self._emitted:
                self._emitted[(str(a.kind), a.ts_ns)] = k
                out.append(a)
        return out

    def poll(self, now_ns: int) -> list[PlayerAct]:
        if now_ns - self._polled < int(POLL_EVERY_S * S):
            return []  # (the emit window is 17 s wide: nothing slips through between two polls)
        self._polled = now_ns
        horizon = now_ns - int(HISTORY_S * S)
        if self.feed and self.feed[0].ts_ns < horizon:
            self.feed = [x for x in self.feed if x.ts_ns >= horizon]
        if self.presses and self.presses[0].ts_ns < horizon:
            self.presses = [x for x in self.presses if x.ts_ns >= horizon]
        if len(self._emitted) > 64:
            self._emitted = {k: v for k, v in self._emitted.items() if v >= horizon}
        if not self.presses and not any(x.phrases for x in self.feed):
            return []
        lo = horizon + int(EMIT_MARGIN_S * S)
        return self._new(detect_acts(self.feed, self.presses), lo, now_ns - int(SETTLE_S * S))

    def flush(self, now_ns: int) -> list[PlayerAct]:
        """The trial is over: everything left in the window is final."""
        lo = now_ns - int((HISTORY_S - EMIT_MARGIN_S) * S)
        out = self._new(detect_acts(self.feed, self.presses), lo, 1 << 62) if (self.feed or self.presses) else []
        self.reset()
        return out


# --------------------------------------------------------------------------- reading the screen
FEED_FRAGMENTS = ("STUN", "BASEMENT", FEED_DROP_WORD)  # OCR splits a line now and then; normalise_feed joins
FEED_HZ = 2.0  # a score line stays ~2-4 s; at most this many feed reads a second (after the gates below)
# ... but OCR reads a line in only some of its frames (motion, a busy scene: 2026-12-14_201801 531.9, PALLET DROP
# in 1 of 9 reads): after a press with a pallet / vault prompt the feed is read this often for BOOST_S
BOOST_HZ = 5.0
BOOST_S = 4.5  # a press group (<= 2 s) + its line (VAULT up to 3.7 s after the press)
# the prompt is read in kept crops from 0.9 s before the press to the first analysed frame after it: a frame
# carries its arrival time, and a window prompt can show up in the very frame after the press
# (2026-12-14_200702 316.76: VAULT first in the frame 28 ms after it, nothing in the one 60 ms before)
PROMPT_LOOKBACK_S = (0.9, -0.15)
PROMPT_READS = 4  # at most this many kept crops are read per press (~1.5 ms each, median)
PROMPT_KEEP = 12  # crops kept (masked copies of the prompt box only - never whole frames)
AFTER_AT_S = (1.0, 1.6)  # after a PULL DOWN press the prompt is read again at these offsets (one read each)
BUSY_WITHIN_S = 0.7  # an action label read this close to the press makes it busy (skill check, wiggle)
# cheap gates before a feed read (``feed_gate``), measured on the owner's recordings
GATE_LIGHT = 150  # score lines are white / light grey: every channel at least this ...
GATE_GREY = 45  # ... and grey (max - min channel below this)
GATE_EDGE = 60  # ... and this much brighter than the darkest pixel around it (strokes, not fog)
GATE_MIN_PX = 6  # stroke pixels (at half size) for "there is text"
GATE_SAME = 1.5  # mean absolute difference (grey levels, 1/8 size) under which the crop "did not change"


def feed_gate(crop_bgr) -> tuple[bool, object]:
    """(is there light text at all, a small signature of the crop) - about a millisecond instead of an OCR."""
    import cv2
    import numpy as np

    if crop_bgr.size == 0:
        return False, None
    h, w = crop_bgr.shape[:2]
    half = cv2.resize(crop_bgr, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    mx = half.max(axis=2).astype(np.int16)
    mn = half.min(axis=2).astype(np.int16)
    gray = cv2.cvtColor(half, cv2.COLOR_BGR2GRAY)
    near_min = cv2.erode(gray, np.ones((3, 3), np.uint8)).astype(np.int16)
    strokes = (mn >= GATE_LIGHT) & (mx - mn < GATE_GREY) & (gray.astype(np.int16) - near_min >= GATE_EDGE)
    sig = cv2.resize(gray, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA)
    return int(strokes.sum()) >= GATE_MIN_PX, sig


def load_act_vocab(lang: str = "en", path=None) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(context-prompt phrases, score-feed phrases) of ``prompts.<lang>.json`` - verified entries only."""
    import json

    from ..config.paths import data_dir
    from .screen_text import normalise

    raw = json.loads((path or data_dir() / "game" / f"prompts.{lang}.json").read_text(encoding="utf-8"))
    prompt = tuple(
        normalise(e["keyword"])
        for e in raw.get("entries", [])
        if e.get("verified") and e.get("where") == "prompt" and e.get("kind") in ("pallet", "ambiguous_vault")
    )
    feed = tuple(normalise(e["text"]) for e in raw.get("score_feed", []) if e.get("verified"))
    return prompt, (feed + FEED_FRAGMENTS) if feed else ()


@dataclass
class ReadCost:
    feed_ocr: int = 0
    feed_skipped_dark: int = 0
    feed_skipped_same: int = 0
    prompt_ocr: int = 0
    ms: float = 0.0  # everything this reader spent (gates, crops, OCR)


class ActReader:
    """Frames + presses of the vault / pallet key -> settled :class:`PlayerAct` s, live.

    * the score feed at <= ``FEED_HZ``, and only when the gate says there is light text that changed since
      the last read (otherwise the last read stands, or nothing is there);
    * the prompt only around a press: a masked copy of the prompt box is kept for the last ~1 s of frames
      (never whole frames), and after a PULL DOWN press it is read twice more.

    Every read goes through ``TextSpotter`` (whitelisted phrases only; every possible place of a player's
    name blacked out, under the layouts still possible). ``reset()`` drops everything (trial start / end).
    """

    def __init__(
        self,
        spotter,
        regions: dict,
        *,
        lang: str = "en",
        feed_hz: float = FEED_HZ,
        gate: bool = True,
        boost_hz: float = BOOST_HZ,
    ):
        self.spotter = spotter
        self.feed_region = regions["score_feed"]
        self.prompt_region = regions["interaction_prompt"]
        self.prompt_vocab, self.feed_vocab = load_act_vocab(lang)
        self.period_ns = int(S / feed_hz)
        self.boost_ns = int(S / boost_hz) if boost_hz > 0 else self.period_ns
        self.gate = gate
        self.stream = ActStream()
        self.cost = ReadCost()
        self.reset()

    def set_regions(self, feed_region, prompt_region) -> None:
        self.feed_region, self.prompt_region = feed_region, prompt_region
        self._recent.clear()  # crops of the old box would be read as the new one
        self._last_sig = None

    def reset(self) -> None:
        self._last_feed = -(10**18)
        self._boost_until = -(10**18)
        self._last_sig = None
        self._last_phrases: tuple[str, ...] = ()
        self._recent: list[tuple[int, object]] = []  # (ts_ns, masked prompt crop)
        self._after: list[tuple[int, int, list[int]]] = []  # (press index, press ns, offsets left in ns)
        self.stream.reset()

    @property
    def feed(self) -> list[FeedSample]:
        return self.stream.feed

    @property
    def presses(self) -> list[PressRead]:
        return self.stream.presses

    def _prompt(self, crop) -> tuple[str, ...]:
        self.cost.prompt_ocr += 1
        return self.spotter.phrases_in_crop(crop, self.prompt_region, self.prompt_vocab, binarize_fallback=True)

    def on_frame(self, image_bgr, ts_ns: int) -> FeedSample | None:
        import time

        t0 = time.perf_counter()
        try:
            crop = self.spotter.masked_crop(image_bgr, self.prompt_region).copy()
            self._recent.append((ts_ns, crop))
            horizon = ts_ns - int((PROMPT_LOOKBACK_S[0] + 0.2) * S)
            self._recent = [(t, c) for t, c in self._recent if t >= horizon][-PROMPT_KEEP:]
            self._read_after(crop, ts_ns)
            period = self.boost_ns if ts_ns <= self._boost_until else self.period_ns
            if ts_ns - self._last_feed < period or not self.feed_vocab:
                return None
            self._last_feed = ts_ns
            fcrop = self.spotter.masked_crop(image_bgr, self.feed_region)
            phrases: tuple[str, ...]
            if self.gate:
                has_text, sig = feed_gate(fcrop)
                if not has_text:
                    self.cost.feed_skipped_dark += 1
                    phrases, self._last_sig = (), None
                elif (
                    self._last_sig is not None
                    and getattr(sig, "shape", None) == self._last_sig.shape
                    and float(abs(sig.astype("int16") - self._last_sig.astype("int16")).mean()) < GATE_SAME
                ):
                    self.cost.feed_skipped_same += 1
                    phrases = self._last_phrases
                else:
                    self.cost.feed_ocr += 1
                    phrases = self.spotter.phrases_in_crop(fcrop, self.feed_region, self.feed_vocab)
                    self._last_sig = sig
            else:
                self.cost.feed_ocr += 1
                phrases = self.spotter.phrases_in_crop(fcrop, self.feed_region, self.feed_vocab)
            self._last_phrases = phrases
            smp = FeedSample(ts_ns, phrases)
            self.stream.feed.append(smp)
            return smp
        finally:
            self.cost.ms += (time.perf_counter() - t0) * 1000.0

    def on_press(self, ts_ns: int, *, busy: bool = False) -> PressRead:
        """The key went down at ``ts_ns``. Call it right after ``on_frame`` of the first frame at or after the
        press (the pipeline does): the kept crops then cover 0.9 s before it and that one frame."""
        import time

        t0 = time.perf_counter()
        lo, hi = ts_ns - int(PROMPT_LOOKBACK_S[0] * S), ts_ns - int(PROMPT_LOOKBACK_S[1] * S)
        # nearest to the press first: the last crop before it, the one after it, then further back. A window's
        # VAULT can show for only the last ~0.2 s before the press (2026-11-11_174648 157.23); a spread over the
        # window missed it there and in five more held-out trials
        before = [c for t, c in reversed(self._recent) if lo <= t <= ts_ns]
        after = [c for t, c in self._recent if ts_ns < t <= hi]
        crops = (before[:1] + after[:1] + before[1:])[:PROMPT_READS]
        found: set[str] = set()
        for c in crops:
            found |= set(self._prompt(c))
            if found:
                break
        pr = PressRead(ts_ns, tuple(sorted(found)), busy)
        if found and not busy:  # its score line may follow: read the feed more often for a moment
            self._boost_until = max(self._boost_until, ts_ns + int(BOOST_S * S))
        self.stream.presses.append(pr)
        if PROMPT_PULL_DOWN in found:
            self._after.append((len(self.stream.presses) - 1, ts_ns, [int(x * S) for x in AFTER_AT_S]))
        self.cost.ms += (time.perf_counter() - t0) * 1000.0
        return pr

    def _read_after(self, crop, ts_ns: int) -> None:
        """Did the pallet fall? Its prompt turns from PULL DOWN into VAULT about a second after the press."""
        keep = []
        for i, t0, pending in self._after:
            offs = pending
            if offs and ts_ns - t0 >= offs[0]:
                offs = offs[1:]
                got = self._prompt(crop)
                # the press list may have been trimmed or reset meanwhile: find the press by its time
                for j in range(len(self.stream.presses) - 1, -1, -1):
                    old = self.stream.presses[j]
                    if old.ts_ns == t0:
                        after = tuple(sorted({*old.after, *got}))
                        self.stream.presses[j] = PressRead(old.ts_ns, old.prompt, old.busy, after)
                        break
            if offs and ts_ns - t0 <= int(AFTER_READ_S[1] * S):
                keep.append((i, t0, offs))
        self._after = keep

    def poll(self, now_ns: int) -> list[PlayerAct]:
        return self.stream.poll(now_ns)

    def flush(self, now_ns: int) -> list[PlayerAct]:
        self._recent.clear()
        self._after.clear()
        return self.stream.flush(now_ns)

    def acts(self) -> list[PlayerAct]:
        """Every act of the kept window at once (offline / tests)."""
        return detect_acts(self.stream.feed, self.stream.presses)

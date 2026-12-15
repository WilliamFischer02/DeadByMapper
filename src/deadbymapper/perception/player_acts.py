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
# context prompts (offers, read just before the key press)
PROMPT_PULL_DOWN = "PULL DOWN"
PROMPT_VAULT = "VAULT"
PROMPT_FAST_VAULT = "FAST VAULT"  # the game prints FAST-VAULT; normalise() turns the hyphen into a space

FEED_GAP_S = 3.0  # a feed line seen again after this long without it is a new score event
PRESS_GROUP_S = 0.6  # presses closer than this are one act (the player mashes the key)
DROP_CONFIRM_S = 2.5  # PALLET DROP / KILLER STUN onset at most this long after the pull-down press
VAULT_CONFIRM_S = 4.0  # the VAULT score line comes when the vault ENDS: measured 0.4-3.7 s after the press
FEED_ONLY_LOOKBACK_S = 3.0  # a feed line without a confirmed press: the act is the last press before it
FEED_ONLY_LAG_S = (0.5, 1.4)  # ... or, with no press at all, this long before the line (drop, vault)
AFTER_READ_S = (0.3, 3.0)  # after a pull-down press: a fallen pallet offers VAULT here (measured 0.8-1.5 s)


class ActKind(enum.StrEnum):
    PALLET_DROPPED = "pallet_dropped"
    VAULTED = "vaulted"
    BASEMENT = "basement"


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
    if "DROP" in s:  # PALLET DROP is the only score line with DROP in it; OCR drops PALLET now and then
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
        if groups and p.ts_ns - groups[-1][-1].ts_ns < gap_s * S:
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
      prompt was missed) is still a drop, timed by the last press before it (0.8). A pull-down press
      without a feed line counts only when the prompt read after it offers VAULT and no longer PULL DOWN
      (the pallet lies there now; 0.85). A press that came too early leaves PULL DOWN on screen, one that
      came too late (the player was hit) leaves no prompt: neither is reported.
    * VAULTED: a press with VAULT / FAST-VAULT on screen just before it (0.9; ``fast`` when a VAULT line
      follows); a VAULT line without such a press (0.75).
    * BASEMENT: each BASEMENT TIME line onset (0.9). The marker is the breadcrumb AT the line - the player is
      inside or on the basement stairs then.
    """
    drop_feed = feed_onsets(feed, FEED_PALLET_DROP)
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
            hits = [f for f in (f_drop, f_stun) if f is not None]
            if hits:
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
                recent = any(
                    a.kind == ActKind.PALLET_DROPPED and 0 <= t - a.ts_ns <= DROP_CONFIRM_S * S for a in acts
                )  # the key mashed through the drop: PULL DOWN lingers for a moment after the first press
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

    for f in drop_feed:
        if (FEED_PALLET_DROP, f) in used_feed:
            continue
        p = last_press_before(f)
        t = p if p is not None else f - int(FEED_ONLY_LAG_S[0] * S)
        acts.append(PlayerAct(ActKind.PALLET_DROPPED, t, f, detail="", confidence=0.8, source="feed"))
    for f in vault_feed:
        if (FEED_VAULT, f) in used_feed:
            continue
        p = last_press_before(f)
        t = p if p is not None else f - int(FEED_ONLY_LAG_S[1] * S)
        acts.append(PlayerAct(ActKind.VAULTED, t, f, detail="fast", confidence=0.75, source="feed"))
    for f in feed_onsets(feed, FEED_BASEMENT):
        acts.append(PlayerAct(ActKind.BASEMENT, f, f, confidence=0.9, source="feed"))
    return sorted(acts, key=lambda a: a.ts_ns)


# --------------------------------------------------------------------------- reading the screen
FEED_FRAGMENTS = ("STUN", "BASEMENT", "DROP")  # OCR splits a line now and then; normalise_feed() joins them
FEED_HZ = 3.0  # a score line stays ~2-4 s; evaluated at 3 Hz. One read ~12 ms (WinRT, median) = ~3.5 % of a core
PROMPT_LOOKBACK_S = (0.9, 0.0)  # read the prompt in buffered frames this long before the press .. at it
PROMPT_READS = 3  # at most this many buffered frames are read per press (~1.5 ms each, median)
AFTER_AT_S = (1.0, 1.6)  # after a PULL DOWN press the prompt is read again at these offsets (one read each)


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


class ActReader:
    """Frames + key presses -> the inputs of :func:`detect_acts` (score feed at <= ``FEED_HZ``; the prompt
    only in the frames just before a press of the vault / pallet key).

    Every read goes through ``TextSpotter`` (whitelisted phrases only, the name column blacked out). The
    frames kept for the press-time read are references to the last second of analysed frames (at most a
    handful), dropped as they age.
    """

    def __init__(self, spotter, regions: dict, *, lang: str = "en", feed_hz: float = FEED_HZ) -> None:
        self.spotter = spotter
        self.feed_region = regions["score_feed"]
        self.prompt_region = regions["interaction_prompt"]
        self.prompt_vocab, self.feed_vocab = load_act_vocab(lang)
        self.period_ns = int(S / feed_hz)
        self._last_feed = -(10**18)
        self._recent: list[tuple[int, object]] = []  # (ts_ns, frame) of the last ~1 s
        self.feed: list[FeedSample] = []
        self.presses: list[PressRead] = []
        self._after: list[tuple[int, int, list[int]]] = []  # (index in presses, press ns, offsets left in ns)

    def on_frame(self, image_bgr, ts_ns: int) -> FeedSample | None:
        self._recent.append((ts_ns, image_bgr))
        horizon = ts_ns - int((PROMPT_LOOKBACK_S[0] + 0.2) * S)
        self._recent = [(t, f) for t, f in self._recent if t >= horizon][-12:]
        self._read_after(image_bgr, ts_ns)
        if ts_ns - self._last_feed < self.period_ns or not self.feed_vocab:
            return None
        self._last_feed = ts_ns
        smp = FeedSample(ts_ns, self.spotter.phrases(image_bgr, self.feed_region, self.feed_vocab))
        self.feed.append(smp)
        return smp

    def on_press(self, ts_ns: int, *, busy: bool = False) -> PressRead:
        """The key went down at ``ts_ns``: read the prompt in up to ``PROMPT_READS`` frames before it."""
        lo, hi = ts_ns - int(PROMPT_LOOKBACK_S[0] * S), ts_ns - int(PROMPT_LOOKBACK_S[1] * S)
        frames = [f for t, f in self._recent if lo <= t <= hi]
        if len(frames) > PROMPT_READS:  # spread over the window, the newest always included
            idx = sorted({round(i * (len(frames) - 1) / (PROMPT_READS - 1)) for i in range(PROMPT_READS)})
            frames = [frames[i] for i in idx]
        found: set[str] = set()
        for f in reversed(frames):
            found |= set(self.spotter.phrases(f, self.prompt_region, self.prompt_vocab, binarize_fallback=True))
            if found:
                break
        pr = PressRead(ts_ns, tuple(sorted(found)), busy)
        self.presses.append(pr)
        if PROMPT_PULL_DOWN in found:
            self._after.append((len(self.presses) - 1, ts_ns, [int(x * S) for x in AFTER_AT_S]))
        return pr

    def _read_after(self, image_bgr, ts_ns: int) -> None:
        """Did the pallet fall? Its prompt turns from PULL DOWN into VAULT about a second after the press."""
        keep = []
        for i, t0, pending in self._after:
            offs = pending
            if offs and ts_ns - t0 >= offs[0]:
                offs = offs[1:]
                got = self.spotter.phrases(image_bgr, self.prompt_region, self.prompt_vocab, binarize_fallback=True)
                old = self.presses[i]
                self.presses[i] = PressRead(old.ts_ns, old.prompt, old.busy, tuple(sorted({*old.after, *got})))
            if offs and ts_ns - t0 <= int(AFTER_READ_S[1] * S):
                keep.append((i, t0, offs))
        self._after = keep

    def acts(self) -> list[PlayerAct]:
        return detect_acts(self.feed, self.presses)

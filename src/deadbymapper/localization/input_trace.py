"""The player's own recorded input as time arrays (for offline learners and replay analysis).

Replays KeyEvent / MouseDelta / MouseButton / InputFocusChanged through the same ``InputState`` the
live localizer uses, so gating (focus, menus) and bindings are identical, and samples the state after
every input event. Queries are vectorised (``searchsorted``).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..core.events import Event, InputFocusChanged, KeyEvent, MouseButton, MouseDelta
from ..input.input_state import InputState
from ..input.keymap import KeyMap

I64 = NDArray[np.int64]
F64 = NDArray[np.float64]
B = NDArray[np.bool_]

INPUT_TYPES = (KeyEvent, MouseDelta, MouseButton, InputFocusChanged)


@dataclass
class InputTrace:
    ts: I64  # (N,) time of each sample (after the input event at that time)
    yaw: F64  # cumulative gated X counts
    pitch: F64
    forward: B
    back: B
    left: B
    right: B
    sprint: B
    crouch: B
    m1: B  # interact held (left mouse on default binds)
    control: B  # camera_control (game focused, no menu)

    @classmethod
    def from_events(cls, events: Iterable[Event], keymap: KeyMap | None = None) -> InputTrace:
        km = keymap or KeyMap.load()
        st = InputState(km)
        rows: list[tuple[int, int, int, bool, bool, bool, bool, bool, bool, bool, bool]] = []
        m1 = False
        for e in events:
            if not isinstance(e, INPUT_TYPES):
                continue
            st.apply(e)
            if isinstance(e, MouseButton) and e.button == "left":
                m1 = e.down
            if isinstance(e, InputFocusChanged) and not e.camera_control:
                m1 = False
            s = st.snapshot()
            rows.append(
                (
                    e.ts_ns,
                    s.yaw_counts,
                    s.pitch_counts,
                    s.forward,
                    s.back,
                    s.left,
                    s.right,
                    s.sprint,
                    s.crouch,
                    m1 and s.camera_control,
                    s.camera_control,
                )
            )
        if not rows:
            z = np.zeros(0, dtype=bool)
            return cls(np.zeros(0, np.int64), np.zeros(0), np.zeros(0), z, z, z, z, z, z, z, z)
        a = list(zip(*rows, strict=True))
        return cls(
            np.asarray(a[0], dtype=np.int64),
            np.asarray(a[1], dtype=np.float64),
            np.asarray(a[2], dtype=np.float64),
            *(np.asarray(col, dtype=bool) for col in a[3:]),
        )

    def __len__(self) -> int:
        return len(self.ts)

    @property
    def moving(self) -> B:
        """A movement key is held while the camera is controlled."""
        return (self.forward | self.back | self.left | self.right) & self.control

    def index_at(self, t: I64 | F64 | int) -> I64:
        """Index of the last sample at or before ``t`` (-1 before the first)."""
        return np.searchsorted(self.ts, np.asarray(t), side="right") - 1

    def yaw_at(self, t: I64 | F64 | int) -> F64:
        i = self.index_at(t)
        return np.where(i >= 0, self.yaw[np.clip(i, 0, None)], 0.0)

    def moving_at(self, t: I64 | F64 | int) -> B:
        i = self.index_at(t)
        return np.where(i >= 0, self.moving[np.clip(i, 0, None)], False)

    @property
    def strafing(self) -> B:
        """A key other than plain forward is held (back / left / right)."""
        return (self.back | self.left | self.right) & self.control

    def any_between(self, mask: B, t0: I64, t1: I64) -> B:
        """True where ``mask`` held at some moment in [t0, t1] (state at t0 included)."""
        t0 = np.asarray(t0)
        t1 = np.asarray(t1)
        cum = np.concatenate([[0], np.cumsum(mask.astype(np.int64))])
        i0 = np.searchsorted(self.ts, t0, side="right")  # samples strictly after t0
        i1 = np.searchsorted(self.ts, t1, side="right")
        inside = (cum[i1] - cum[i0]) > 0
        j = i0 - 1
        at0 = np.where(j >= 0, mask[np.clip(j, 0, None)], False) if len(mask) else np.zeros(np.shape(t0), bool)
        return inside | at0

    def moving_between(self, t0: I64, t1: I64) -> B:
        """True where any movement key was held at some moment in [t0, t1]."""
        return self.any_between(self.moving, t0, t1)

    def window(self, start_ns: int, end_ns: int) -> InputTrace:
        lo = int(np.searchsorted(self.ts, start_ns, side="left"))
        hi = int(np.searchsorted(self.ts, end_ns, side="right"))
        sl = slice(lo, hi)
        return InputTrace(
            self.ts[sl], self.yaw[sl], self.pitch[sl], self.forward[sl], self.back[sl], self.left[sl],
            self.right[sl], self.sprint[sl], self.crouch[sl], self.m1[sl], self.control[sl],
        )  # fmt: skip

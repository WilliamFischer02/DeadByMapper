# m20/quit - the freeze after "Save" in the quit question (2026-12-17)

## Verdict
- Reproduced: YES, offscreen, on the REAL app (`deadbymapper.__main__.main`, live mode, real sensors, throw-away
  `DBM_USER_DIR`), driving the Routes page: route changed, `requestQuit()`, `answerQuit("save")`. MEASURED.
- Cause: found and fixed at the cause (`DashboardWindow.qml` `onClosing`). Regression tests fail without the fix.
- Diagnostics so that no quit ends silently again: built (`core/hang_watch.py`, fallback exit, timed teardown steps).

## The cause, with evidence
`bridge._end_app()` calls `QCoreApplication.quit()`. In Qt 6 a GUI quit first asks every top-level window to close and
is CANCELLED if one refuses. The dashboard's handler was

    onClosing: { bridge.requestQuit(); close.accepted = bridge.quitAsk === 0 }

After "Save", `quitAsk` is -1 (saving, then quitting), so `requestQuit()` returned at once and the close was refused:
the quit was cancelled, the event loop ran on, the bar said "Saving... the app closes when it is written." for ever, and
every further X was refused the same way. The same for "Discard" (quitAsk still N), for Save during a trial, and for
`quit.request` / the recorder's hand-over while the question was up (the hand-over would never have got its lock).
Every earlier test replaced `_end_app` with a lambda, so none saw it.

Thread stacks of the reproduction (faulthandler, 40 s after `quit()`): the main thread is inside `qapp.exec()`
(`qt_app.py` line 152), every other thread idle in its normal wait (capture supervisor, perception `wait_newer`, audio
analysis, digest poll, bus queue, playback decoder `_cv.wait()`). A heartbeat timer on the main thread printed every
5 s after `quit()`: `event loop alive: quitAsk=-1 quitting=True dashboard visible=True` (and `quitAsk=1` for Discard).

Matches the owner's log: the save was written 17:46:41.99 / 17:46:42.20, the next refresh called `_end_app`, nothing
more was logged (the quit path logged nothing). Windows' `AppHangB1` at 17:48:48 then fits the player ending the task
of a window that refused to close (READ: that "End task" on a window that refuses WM_CLOSE is reported this way is my
understanding of Windows, not checked on this PC). The event loop itself was NOT blocked in the reproduction.

Hypotheses (a) a blocking teardown step and (c) teardown during QML destruction: not the cause here - after the fix the
whole teardown takes 0.2-0.6 s (MEASURED, below). (b) a save that never reports: actions are never dropped by
`RoutesJob.begin`; still bounded now (`QUIT_SAVE_WAIT_S`).

## What changed (commits on m20/quit)
- `263d461` QML: once `bridge.quitting`, the dashboard always accepts its close. `tests/test_ui_quit.py` runs the real
  `_end_app` inside a real `exec()` (guard exit code 7): 4 of 4 failed before (7 == 0), pass after.
- `7092e09` `core/hang_watch.py`: `arm()` at quit begin writes "quit began" into the process's faulthandler log, arms
  `faulthandler.dump_traceback_later(20 s, all threads)` and a last bound (120 s: second dump, `os._exit(5)`);
  `disarm()` writes "quit finished in N s". Enabled only by `__main__` (app, recorder), never in a test process.
  `bridge._quit_anyway`: a quit Qt still cancels is left 3 s later with `exit(0)` and a warning. `run_ui` hides the
  windows as soon as the loop ends. `App.stop()` and `ServiceGroup.stop_all()` name any step over its bound.
- `128287d` the bar says "Saving 1 route... DeadByMapper closes when it is written" (quitAsk = -N); the quit waits for
  saves 30 s at most (drafts are on disk before each save starts).
- `1a38e4a` (review of M19) watching back: the words for a hidden stretch are true per case (pruned / never recorded /
  own death / own escape / Esc menu / results screen / not proven).

## Runs (all MEASURED, offscreen, throw-away user folders)
| variant | before the fix | after |
|---|---|---|
| Save, real app | quit cancelled, loop alive 40 s, killed by the watchdog | quit 0.5 s, exit 0 |
| Discard | cancelled | 0.5 s |
| Save while the video plays | - | 0.6 s |
| dry background recorder of this build beside it (hand-over in, take back out) | - | 0.3 s, recorder took the lock back, stopped rc 0 |
| a "worker" that ignores its stop flag (kill path) | - | 3.7 s; log: `quit: stopping learn.digest took 3.2 s` |
| BUILT exe (`128287d`, not installed) + dry recorder exe, `quit.request` | - | exit 0, 0.5 s, faulthandler.log: began / finished lines |

## Not verified
- The Save click itself in the FROZEN exe (no UI automation offscreen); the source run uses the same `__main__` path.
- A real (non-dry) recorder stopping through `App.stop()` in the exe.
- That "End task" produced the owner's AppHangB1 entry (see above).
- On the owner's real display (not offscreen).

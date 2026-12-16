"""Pure view builders for the QML bridge (ui/bridge.py): snapshot -> plain dicts and lists, no Qt objects.

One module per topic; AppBridge keeps the Qt surface (properties, signals, slots, the timer, the change-only
``_set``). Nothing here holds a QObject (CLAUDE.md: a worker thread must never hold the bridge)."""

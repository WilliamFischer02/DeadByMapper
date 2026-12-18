"""Model files the app may run: ONNX only, installed by the owner, found in the user's folder (the lanes' contract).

* A model is a FILE in ``<user folder>/models/<name>/`` with a ``card.json`` beside it. The app never downloads one
  (the reference-overhead fetch tool stays the only network code); ``tools/install_net.py`` copies it in.
* Only a licence in ``ALLOWED_LICENCES`` is loaded, and only a file whose SHA-256 is the card's.
* A model is optional. No file, no ``onnxruntime``, a wrong hash: ``open_net`` returns ``None`` and ``find`` says why.
  The caller degrades and the app keeps running.
* Models run in the digest worker, after a trial. Nothing here may be called from the live app while a trial runs.
* A model is shown the player's own trial picture only (the windows ``trial_pictures`` keeps), never a name.
"""

from .store import ALLOWED_LICENCES, Net, NetCard, find, install, installed, nets_dir, open_net

__all__ = ["ALLOWED_LICENCES", "Net", "NetCard", "find", "install", "installed", "nets_dir", "open_net"]

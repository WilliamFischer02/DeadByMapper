"""The learned scan depth source: absent file -> None; masks; focal rescale; never raises."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from deadbymapper.perception.scan_depth_model import ScanDepthModel, box_mask, focal_scale
from deadbymapper.perception.view_scan import ViewCamera


class _Inp:
    name = "image"


class FakeSession:
    """Stands in for onnxruntime.InferenceSession: returns a constant depth and remembers its input."""

    def __init__(self, value: float = 5.0, shape: tuple[int, ...] | None = None) -> None:
        self.value = value
        self.shape = shape
        self.seen: list[np.ndarray] = []

    def get_inputs(self) -> list[_Inp]:
        return [_Inp()]

    def run(self, _outs: object, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        x = feeds["image"]
        self.seen.append(x)
        n, _c, h, w = x.shape
        return [np.full(self.shape or (n, 1, h, w), self.value, np.float32)]


def _model(tmp_path: Path, sess: FakeSession, **cfg: object) -> ScanDepthModel:
    p = tmp_path / "depth.onnx"
    p.write_bytes(b"not used by the fake")
    side = {"input_w": 64, "input_h": 36, "canonical_hfov_deg": 87.0, **cfg}
    p.with_suffix(".json").write_text(json.dumps(side))
    return ScanDepthModel(p, session_factory=lambda _p, _t: sess)


def _frame(h: int = 180, w: int = 320) -> np.ndarray:
    rng = np.random.default_rng(1)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


def test_no_file_gives_none(tmp_path: Path) -> None:
    cam = ViewCamera(hfov_deg=87.0)
    assert ScanDepthModel(None).depth(_frame(), 1, cam) is None
    m = ScanDepthModel(tmp_path / "missing.onnx")
    assert m.depth(_frame(), 1, cam) is None
    assert not m.available


def test_constant_depth_masked_and_not_metric_by_default(tmp_path: Path) -> None:
    sess = FakeSession(5.0)
    m = _model(tmp_path, sess)
    vd = m.depth(_frame(), 42, ViewCamera(hfov_deg=87.0))
    assert vd is not None
    assert vd.source == "model" and vd.ts_ns == 42 and vd.metric is False
    assert vd.depth_m.shape == (36, 64) and vd.depth_m.dtype == np.float32
    mask = box_mask(36, 64)
    assert np.isnan(vd.depth_m[mask]).all()
    assert np.allclose(vd.depth_m[~mask], 5.0)
    # the network never saw the HUD / own character: masked pixels are the normalised black
    x = sess.seen[0][0]
    assert np.allclose(x[:, mask], x[:, mask][:, :1])


def test_metric_flag_only_from_sidecar(tmp_path: Path) -> None:
    m = _model(tmp_path, FakeSession(5.0), metric_verified=True)
    vd = m.depth(_frame(), 1, ViewCamera(hfov_deg=87.0))
    assert vd is not None and vd.metric is True


def test_focal_rescale_wider_fov_is_nearer(tmp_path: Path) -> None:
    m = _model(tmp_path, FakeSession(10.0))
    vd = m.depth(_frame(), 1, ViewCamera(hfov_deg=95.0))
    assert vd is not None
    expect = 10.0 * math.tan(math.radians(43.5)) / math.tan(math.radians(47.5))
    assert np.nanmedian(vd.depth_m) == pytest.approx(expect, rel=1e-5)
    assert focal_scale(87.0, 87.0) == pytest.approx(1.0)


def test_letterboxed_frame_is_cropped_to_trial_picture(tmp_path: Path) -> None:
    sess = FakeSession(5.0)
    m = _model(tmp_path, sess)
    assert m.depth(_frame(200, 320), 1, ViewCamera(hfov_deg=87.0)) is not None  # 16:10
    assert sess.seen[0].shape == (1, 3, 36, 64)


def test_out_of_range_and_bad_output_never_raise(tmp_path: Path) -> None:
    m = _model(tmp_path, FakeSession(500.0))
    vd = m.depth(_frame(), 1, ViewCamera(hfov_deg=87.0))
    assert vd is not None and np.isnan(vd.depth_m).all()
    assert _model(tmp_path, FakeSession(5.0, shape=(1, 1, 7, 7))).depth(_frame(), 1, ViewCamera(87.0)) is None

    def boom(_p: Path, _t: int) -> object:
        raise RuntimeError("no runtime")

    p = tmp_path / "depth.onnx"
    bad = ScanDepthModel(p, session_factory=boom)
    assert bad.depth(_frame(), 1, ViewCamera(87.0)) is None
    assert bad.depth(_frame(), 1, ViewCamera(87.0)) is None  # failed once, never retried per frame

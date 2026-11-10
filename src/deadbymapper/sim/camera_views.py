"""Synthetic camera views for testing yaw calibration without real game frames.

A random, horizontally periodic texture is wrapped on a unit cylinder around the camera; ``render``
produces the planar-perspective view for a yaw (and small pitch) with a known horizontal FOV. Pure
rotation only - the orbit-camera parallax of the real game is not modelled (documented bias).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


class CylinderScene:
    def __init__(self, seed: int = 0, pano_w: int = 4096, pano_h: int = 1024, h_extent: float = 1.6) -> None:
        import cv2

        rng = np.random.default_rng(seed)
        tex = np.zeros((pano_h, pano_w), np.float32)
        pad = 128  # wrap-pad horizontally so the blurred texture stays periodic around the cylinder
        for sigma, amp in ((24.0, 1.0), (8.0, 0.6), (2.5, 0.35)):
            n = rng.normal(0.0, 1.0, (pano_h, pano_w)).astype(np.float32)
            n = np.pad(n, ((0, 0), (pad, pad)), mode="wrap")
            tex += amp * cv2.GaussianBlur(n, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)[:, pad:-pad]
        tex -= tex.min()
        tex *= 255.0 / max(float(tex.max()), 1e-6)
        self.tex = tex.astype(np.uint8)
        self.pano_w, self.pano_h = pano_w, pano_h
        self.h_extent = h_extent  # cylinder covers heights [-h_extent, h_extent]

    def render(
        self, yaw_deg: float, *, hfov_deg: float, width: int = 640, height: int = 360, pitch_deg: float = 0.0
    ) -> NDArray[np.uint8]:
        import cv2

        f = width / 2.0 / math.tan(math.radians(hfov_deg) / 2.0)
        u = np.arange(width, dtype=np.float32) - (width - 1) / 2.0
        v = np.arange(height, dtype=np.float32) - (height - 1) / 2.0
        uu, vv = np.meshgrid(u, v)
        # camera ray (x right, y down, z forward), pitched about x, then yawed
        p = math.radians(pitch_deg)
        y = vv * math.cos(p) - f * math.sin(p)
        z = vv * math.sin(p) + f * math.cos(p)
        x = uu
        theta = math.radians(yaw_deg) + np.arctan2(x, z)
        hz = -y / np.sqrt(x * x + z * z)
        mx = (theta / (2.0 * math.pi) * self.pano_w) % self.pano_w
        my = (hz + self.h_extent) / (2.0 * self.h_extent) * (self.pano_h - 1)
        img = cv2.remap(
            self.tex, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP
        )
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

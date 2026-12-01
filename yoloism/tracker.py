"""Keeps stable ids across frames and smooths jitter with a One-Euro filter.

The filter only touches what is *sent*; detection itself is unchanged.
One-Euro adapts: when a person stands still it smooths a lot (no jitter),
when they move fast it smooths little (no lag).
"""

from __future__ import annotations

import math

import numpy as np

from .pose import Detection


class OneEuro:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.05, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x: np.ndarray | None = None
        self.dx: np.ndarray | None = None
        self.t: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        if self.x is None or self.t is None or t <= self.t:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x
        dt = t - self.t
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        tau = 1.0 / (2 * math.pi * cutoff)
        a = 1.0 / (1.0 + tau / dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x.copy()


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class Track:
    def __init__(self, tid: int, det: Detection, t: float, smooth: bool, min_cutoff: float, beta: float):
        self.id = tid
        self.det = det
        self.missed = 0
        self.hits = 1
        self.smooth = smooth
        self.box_f = OneEuro(min_cutoff, beta)
        self.kpt_f = OneEuro(min_cutoff, beta)
        self.box = det.box
        self.kpts = det.kpts
        self._apply(det, t)

    def _apply(self, det: Detection, t: float) -> None:
        self.det = det
        if self.smooth:
            self.box = self.box_f(det.box, t)
            if len(det.kpts):
                xy = self.kpt_f(det.kpts[:, :2], t)
                self.kpts = np.concatenate([xy, det.kpts[:, 2:3]], axis=1)
        else:
            self.box, self.kpts = det.box, det.kpts

    def update(self, det: Detection, t: float) -> None:
        self.missed = 0
        self.hits += 1
        self._apply(det, t)


class Tracker:
    """Greedy IoU matching. Good enough for a handful of people on stage."""

    def __init__(self, iou_thres: float = 0.3, max_missed: int = 3, smooth: bool = True,
                 min_cutoff: float = 1.0, beta: float = 0.05):
        self.iou_thres = iou_thres
        self.max_missed = max_missed
        self.smooth = smooth
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.tracks: list[Track] = []
        self._next_id = 1

    def update(self, dets: list[Detection], t: float) -> list[Track]:
        pairs = sorted(
            ((iou(tr.box, d.box), ti, di) for ti, tr in enumerate(self.tracks) for di, d in enumerate(dets)
             if tr.det.cls == d.cls),
            reverse=True)
        used_t, used_d = set(), set()
        for score, ti, di in pairs:
            if score < self.iou_thres:
                break
            if ti in used_t or di in used_d:
                continue
            self.tracks[ti].update(dets[di], t)
            used_t.add(ti)
            used_d.add(di)
        for ti, tr in enumerate(self.tracks):
            if ti not in used_t:
                tr.missed += 1
        self.tracks = [tr for tr in self.tracks if tr.missed <= self.max_missed]
        for di, d in enumerate(dets):
            if di not in used_d:
                self.tracks.append(Track(self._next_id, d, t, self.smooth, self.min_cutoff, self.beta))
                self._next_id += 1
        # Only report tracks seen in this frame; a missed track keeps its id for re-matching.
        return [tr for tr in self.tracks if tr.missed == 0]

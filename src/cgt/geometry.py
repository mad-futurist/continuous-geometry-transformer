"""Numerical arc-length sampling and observation-only endpoint estimation."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def unit(v: Array) -> Array:
    """Normalize vectors without producing NaNs for coincident coordinates."""
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def arc_table(points: Array) -> Array:
    """Cumulative polyline arc length."""
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def sample_arc(points: Array, start: float, stop: float, count: int) -> Array:
    """Invert cumulative arc length; start and stop are distances, not parameters."""
    s = arc_table(points)
    keep = np.r_[True, np.diff(s) > 1e-12]
    s, points = s[keep], points[keep]
    if len(s) < 2:
        return np.repeat(points[:1], count, axis=0)
    q = np.linspace(max(0., start), min(stop, s[-1]), count)
    return np.column_stack([np.interp(q, s, points[:, k]) for k in range(2)])


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Union overlapping masks before creating ground-truth links."""
    out: list[tuple[float, float]] = []
    for lo, hi in sorted(intervals):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(hi, out[-1][1]))
        else:
            out.append((lo, hi))
    return out


def endpoint_features(points: Array, curvature: bool = False) -> Array:
    """Features at both ends: xy, outward tangent, length, kappa, valid, spacing.

    Estimates use ONLY the supplied visible points. Curvature is signed in the
    outward direction and disabled by default; no clean derivatives are used.
    """
    length = arc_table(points)[-1]
    rows = []
    for q in (points, points[::-1]):
        tangent = unit(q[0] - q[min(3, len(q) - 1)])
        kappa, reliable = 0., 0.
        if curvature and len(q) >= 6:
            local = q[:min(8, len(q))]
            s = arc_table(local)
            if s[-1] > 1e-6 and np.unique(s).size >= 3:
                # Fitted parameter points inward, so reverse signed curvature.
                coef = np.polynomial.polynomial.polyfit(s / s[-1], local, 2)
                v, acc = coef[1], 2 * coef[2]
                denom = np.linalg.norm(v) ** 3
                if denom > 1e-10:
                    kappa = -float(v[0]*acc[1]-v[1]*acc[0]) / denom
                    reliable = float(abs(kappa) * max(length, 1e-6) < 20)
                    kappa *= reliable
        rows.append([*q[0], *tangent, length, kappa, reliable,
                     length / max(len(q) - 1, 1)])
    return np.asarray(rows, dtype=np.float64)


def pair_features(x: Array, same: NDArray[np.bool_]) -> Array:
    """Directed local geometry; mirrored signs are tested, not claimed invariant."""
    scale = max(float(np.median(x[:, 4])), 1e-4)
    delta = (x[None, :, :2] - x[:, None, :2]) / scale
    distance = np.linalg.norm(delta, axis=-1)
    u = delta / np.maximum(distance[..., None], 1e-10)
    ti, tj = x[:, None, 2:4], x[None, :, 2:4]
    ai = (ti * u).sum(-1)
    aj = -(tj * u).sum(-1)
    ni = np.stack([-ti[..., 1], ti[..., 0]], -1)
    nj = np.stack([-tj[..., 1], tj[..., 0]], -1)
    return np.stack([distance, ai, aj, -(ti * tj).sum(-1),
                     (delta * ni).sum(-1), -(delta * nj).sum(-1),
                     same.astype(float)], -1).astype(np.float32)


def normalized_nodes(x: Array) -> Array:
    """Visible-only scale normalization, retaining the fixed coordinate origin.

    Do not center by the whole set: that would transmit D into the local ABC
    embeddings in the context-pair control. No exact translation invariance is
    claimed for models that consume these absolute coordinates.
    """
    out = x.copy()
    scale = max(float(np.median(x[:, 4])), 1e-4)
    out[:, :2] = x[:, :2] / scale
    out[:, 4] /= scale
    out[:, 5] *= scale
    out[:, 7] /= scale
    return out.astype(np.float32)


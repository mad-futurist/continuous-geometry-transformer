"""Versioned procedural benchmark with independent RNG streams and manifests."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .geometry import arc_table, endpoint_features, merge_intervals, sample_arc
from .geometry import normalized_nodes, pair_features

VERSION = "endpoint-v1.0"
SPLITS = {"train": 11, "val": 23, "iid": 37, "gap": 41,
          "composition": 53, "gap_val": 67, "context": 79, "ambiguous": 83,
          "family": 97}


@dataclass
class Scene:
    """Observations and separately held supervision; -1 denotes NONE."""
    x: np.ndarray
    same: np.ndarray
    target: np.ndarray
    fragments: list[np.ndarray]
    curve_ids: np.ndarray
    meta: dict[str, Any]


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.round(array, 7).astype("<f8").tobytes()).hexdigest()


def make_scene(fragments: list[np.ndarray], curves: list[int],
               links: list[tuple[int, int]], rng: np.random.Generator,
               meta: dict[str, Any], curvature: bool = False) -> Scene:
    """Shuffle endpoint observations, updating supervision by the inverse map."""
    x = np.concatenate([endpoint_features(p, curvature) for p in fragments])
    n = len(x)
    target = np.full(n, -1, dtype=np.int64)
    for i, j in links:
        assert target[i] == target[j] == -1 and i // 2 != j // 2
        target[i], target[j] = j, i
    perm = rng.permutation(n)
    inv = np.argsort(perm)
    shuffled = target[perm].copy()
    paired = shuffled >= 0
    shuffled[paired] = inv[shuffled[paired]]
    same = perm[:, None] // 2 == perm[None, :] // 2
    meta = {**meta, "endpoint_permutation": perm.tolist(),
            "observations_sha256": digest(x[perm]), "n_endpoints": n}
    return Scene(x[perm], same, shuffled, fragments,
                 np.repeat(curves, 2)[perm], meta)


def curve_points(rng: np.random.Generator, family: str, count: int = 4097) -> np.ndarray:
    """Dense regular curve used only to generate geometry and invert length."""
    u = np.linspace(0, 1, count)
    length = rng.uniform(.7, 1.5)
    if family == "line":
        points = np.column_stack([length * (u - .5), u * 0])
    elif family == "arc":
        angle = rng.uniform(.4, 2.5)
        t = (u - .5) * angle
        points = np.column_stack([np.sin(t), np.cos(t) - 1]) * length / angle
    elif family == "sine":
        x = length * (u - .5)
        points = np.column_stack([x, rng.uniform(.025, .16) *
                                  np.sin(rng.uniform(3, 10) * x + rng.uniform(0, 6.28))])
    elif family == "bezier":
        c = np.array([[-.5, 0], [-.2, rng.uniform(-.6, .6)],
                      [.2, rng.uniform(-.6, .6)], [.5, 0]]) * length
        points = ((1-u)[:, None]**3*c[0] + 3*((1-u)**2*u)[:, None]*c[1]
                  + 3*((1-u)*u**2)[:, None]*c[2] + u[:, None]**3*c[3])
    elif family == "spiral":
        a = u * rng.uniform(3., 6.)
        r = .1 + .3*u
        points = np.column_stack([r*np.cos(a), r*np.sin(a)]) * length
    else:
        raise ValueError(family)
    return points


def generate(index: int, split: str, seed: int = 20270117,
             curvature: bool = False) -> Scene:
    """Generate independent bases for each split, with separate corruption RNGs."""
    key = [seed, SPLITS[split], index]
    geo, mask, noise, perm = [np.random.default_rng(np.random.SeedSequence(key+[k]))
                              for k in range(4)]
    fragments, curves, links, clean = [], [], [], []
    families, gaps_meta = [], []
    n_curves = int(geo.integers(2, 6))
    shared_angle = geo.uniform(-np.pi, np.pi)
    for ci in range(n_curves):
        family = "spiral" if split == "family" else str(geo.choice(["line", "arc", "sine", "bezier"]))
        points = curve_points(geo, family)
        angle = geo.uniform(-np.pi, np.pi)
        shift = geo.uniform(-.8, .8, 2)
        if split == "composition":
            # Near parallel and shallow crossings at higher distractor density.
            angle = shared_angle + geo.normal(0, .13)
            shift = geo.normal(0, .13, 2)
        rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        points = points @ rot.T + shift
        # Random crop removes fixed family endpoint coordinates.
        total = arc_table(points)[-1]
        points = sample_arc(points, mask.uniform(0, .12)*total,
                            mask.uniform(.88, 1)*total, 2049)
        s = arc_table(points)
        total = s[-1]
        num_gaps = int(mask.choice([0, 1, 2], p=[.25, .45, .30]))
        # Visible lengths are IID regardless of whether a fragment has a true
        # free end. A fixed parent length otherwise makes no-gap strokes longer.
        visible_lengths = mask.uniform(.15,.40,num_gaps+1)
        typical = float(np.median(visible_lengths))
        gap_lengths = mask.uniform(.12,.35,num_gaps)*typical
        desired = float(visible_lengths.sum()+gap_lengths.sum())
        center = points.mean(0)
        points = (points-center)*(desired/total)+center
        total = desired
        clean.append(points)
        families.append(family)
        masks=[]
        position=0.
        for k,gap_length in enumerate(gap_lengths):
            position+=visible_lengths[k]
            masks.append((float(position),float(position+gap_length)))
            position+=gap_length
        if split in ("gap","gap_val"):
            # Change ONLY the observation mask, retaining the clean geometry
            # distribution and base arc length of the IID construction.
            enlarged = mask.uniform(.60,.90,num_gaps)*typical
            masks=[(max(0.,(a+b-g)/2),min(total,(a+b+g)/2))
                   for (a,b),g in zip(masks,enlarged)]
        masks=merge_intervals(masks)
        intervals = list(zip([0.] + [b for a,b in masks], [a for a,b in masks] + [total]))
        first = len(fragments)
        spacings=[]
        for a,b in intervals:
            if b-a < 1e-6:
                continue
            spacing = float(noise.uniform(.012,.035))
            spacings.append(spacing)
            count = max(6, int(np.ceil((b-a)/spacing))+1)
            observed = sample_arc(points, a, b, count)
            observed += noise.normal(0, .002, observed.shape)
            fragments.append(observed)
            curves.append(ci)
            if len(fragments) > first+1:
                links.append((2*(len(fragments)-2)+1, 2*(len(fragments)-1)))
        for k,(a,b) in enumerate(masks):
            gaps_meta.append({"length": b-a,
                              "length_over_spacing": (b-a)/np.mean(spacings[k:k+2]),
                              "relative_length": (b-a)/total,
                              "relative_visible_length": (b-a)/typical})
    base = np.concatenate(clean)
    # Translation/scale-normalized sampled geometry fingerprint; transformations
    # of a base are never assigned a different split by this generator.
    normalized = base-base.mean(0)
    normalized /= max(np.linalg.norm(normalized), 1e-9)
    meta = {"version": VERSION, "split": split, "index": index, "data_seed": seed,
            "base_id": f"{seed}:{SPLITS[split]}:{index}",
            "source_sha256": digest(base), "normalized_sha256": digest(normalized),
            "families": families, "gaps": gaps_meta, "rng_streams": key}
    return make_scene(fragments, curves, links, perm, meta, curvature)


def context_pair(index: int, seed: int = 20270117,
                 ambiguous: bool = False) -> list[Scene]:
    """ABC identical; D changes to resolve competition under one-to-one prior.

    D above pairs with B, leaving A-C; D below pairs with C, leaving A-B.
    This is an explicit routing prior, not a claim of unique physical geometry.
    In ambiguous scenes D is unchanged and both matchings are admissible.
    """
    rng = np.random.default_rng([seed, 79, index])
    abc = [np.array([0., 0.]), np.array([.22, .065]), np.array([.22, -.065])]
    shift = rng.uniform(-.5, .5, 2)
    angle = rng.uniform(-np.pi, np.pi)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    common = []
    for p,t in zip(abc, [np.array([1.,0.]), np.array([-1.,0.]), np.array([-1.,0.])]):
        q = p-np.linspace(.13, 0, 12)[:,None]*t
        common.append(q@rot.T+shift)
    out = []
    for variant in (0,1):
        dy = .14 if (variant == 0 or ambiguous) else -.14
        dp = np.array([.04, dy])-np.linspace(.13,0,12)[:,None]*[1.,0.]
        fragments = common+[dp@rot.T+shift]
        links = [(1,5),(7,3)] if variant == 0 else [(1,3),(7,5)]
        curves = [0,1,0,1] if variant == 0 else [0,0,1,1]
        out.append(make_scene(fragments, curves, links, np.random.default_rng(0),
                   {"version": VERSION, "split": "ambiguous" if ambiguous else "context",
                    "index": index*2+variant, "base_id": f"context:{seed}:{index}",
                    "variant": variant, "source_sha256": digest(np.concatenate(fragments)),
                    "ambiguous": ambiguous}))
    return out


def dataset(split: str, count: int, seed: int = 20270117,
            curvature: bool = False) -> list[Scene]:
    if split in ("context", "ambiguous"):
        return [s for i in range(count) for s in context_pair(i, seed, split == "ambiguous")]
    return [generate(i, split, seed, curvature) for i in range(count)]


def save_dataset(scenes: list[Scene], path: Path) -> None:
    """Store replayable manifests and exact visible fragments / supervision."""
    path.mkdir(parents=True, exist_ok=True)
    with (path / "manifest.jsonl").open("w", encoding="utf-8") as file:
        for k, s in enumerate(scenes):
            file.write(json.dumps(s.meta, ensure_ascii=False)+"\n")
            arrays = {f"fragment_{i}": p for i,p in enumerate(s.fragments)}
            np.savez_compressed(path / f"{k:05d}.npz", x=s.x, same=s.same,
                                target=s.target, curve_ids=s.curve_ids, **arrays)


def collate(scenes: list[Scene], device: str = "cpu") -> dict[str, torch.Tensor]:
    """Pad scene sets; padding never contributes to the objective."""
    b, n = len(scenes), max(len(s.x) for s in scenes)
    x, g = np.zeros((b,n,8), np.float32), np.zeros((b,n,n,7), np.float32)
    valid, same = np.zeros((b,n), bool), np.ones((b,n,n), bool)
    target = np.full((b,n), -100, np.int64)
    for i,s in enumerate(scenes):
        m = len(s.x)
        x[i,:m], g[i,:m,:m] = normalized_nodes(s.x), pair_features(s.x,s.same)
        same[i,:m,:m], valid[i,:m] = s.same, True
        target[i,:m] = np.where(s.target < 0, n, s.target)
    return {k: torch.as_tensor(v, device=device) for k,v in
            dict(x=x,g=g,valid=valid,same=same,target=target).items()}

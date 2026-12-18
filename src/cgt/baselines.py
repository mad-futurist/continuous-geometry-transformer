"""Classical and shortcut-audit baselines using visible observations only."""
from __future__ import annotations

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from .data import Scene
from .geometry import pair_features, normalized_nodes


def hermite_cost(scene: Scene) -> np.ndarray:
    """Approximate normalized bending energy, length and loop penalties.

    Cubic bridges use outward t_i and terminal -t_j. Tangent magnitudes are
    selected over a fixed grid. Degenerate distances are stabilized explicitly.
    """
    x = scene.x
    scale = max(float(np.median(x[:,4])),1e-4)
    p0,p1 = x[:,None,:2]/scale, x[None,:,:2]/scale
    delta = p1-p0
    dist = np.linalg.norm(delta,axis=-1)
    chord = delta/np.maximum(dist[...,None],1e-8)
    best = np.full(dist.shape,np.inf)
    t = np.linspace(0,1,17)[None,None,:,None]
    for a in (.5,1.,2.):
        for b in (.5,1.,2.):
            m0 = a*dist[...,None]*x[:,None,2:4]
            m1 = -b*dist[...,None]*x[None,:,2:4]
            v = ((6*t*t-6*t)*p0[:,:,None] + (3*t*t-4*t+1)*m0[:,:,None]
                 + (-6*t*t+6*t)*p1[:,:,None] + (3*t*t-2*t)*m1[:,:,None])
            acc = ((12*t-6)*p0[:,:,None]+(6*t-4)*m0[:,:,None]
                   +(-12*t+6)*p1[:,:,None]+(6*t-2)*m1[:,:,None])
            speed = np.linalg.norm(v,axis=-1)
            cross = v[...,0]*acc[...,1]-v[...,1]*acc[...,0]
            bend = np.mean(cross**2/np.maximum(speed,1e-3)**5,axis=-1)
            length = np.mean(speed,axis=-1)
            reverse = np.minimum((v*chord[:,:,None]).sum(-1),0.)**2
            cost = .01*bend + length + 5*reverse.mean(-1)
            best = np.minimum(best,cost)
    return np.nan_to_num((best+best.T)/2,nan=1e6,posinf=1e6)


def heuristic(scene: Scene, kind: str, coefficient: float = .2) -> np.ndarray:
    g = pair_features(scene.x,scene.same)
    distance, a, b, agree = [g[...,i] for i in range(4)]
    if kind == "distance":
        return -distance
    if kind == "tangent":
        return -distance-coefficient*(3-a-b-agree)
    if kind == "hermite":
        return -hermite_cost(scene)
    raise ValueError(kind)


def nuisance_rows(scene: Scene) -> np.ndarray:
    """Audit shortcuts: radius, visible length, spacing; no tangent/pair geometry."""
    x = normalized_nodes(scene.x)
    return np.column_stack([np.linalg.norm(x[:,:2]-x[:,:2].mean(0),axis=1),x[:,4],x[:,7]])


def fit_nuisance(scenes: list[Scene]):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(np.concatenate([nuisance_rows(s) for s in scenes]),
              np.concatenate([s.target < 0 for s in scenes]))
    return model

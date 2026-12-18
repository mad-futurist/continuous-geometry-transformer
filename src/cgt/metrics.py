"""Endpoint, edge, contour and topology metrics; scene is the sampling unit."""
from __future__ import annotations

import networkx as nx
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

from .data import Scene
from .decoding import decode, gain, true_edges


def counts(pred: set, truth: set) -> tuple[int,int,int]:
    return len(pred & truth),len(pred-truth),len(truth-pred)


def f1(tp: float, fp: float, fn: float) -> float:
    return 2*tp / max(2*tp+fp+fn,1)


def scene_counts(scene: Scene, pred: set[tuple[int,int]]) -> dict:
    truth = true_edges(scene.target)
    tp,fp,fn = counts(pred,truth)
    internal = set(zip(*np.where(np.triu(scene.same,1))))
    graph = nx.Graph()
    graph.add_nodes_from(range(len(scene.x)))
    graph.add_edges_from(internal | pred)
    components = list(nx.connected_components(graph))
    labels = scene.curve_ids
    good, splits = 0,0
    for ci in np.unique(labels):
        nodes = set(np.flatnonzero(labels == ci))
        expected = {e for e in truth if e[0] in nodes}
        got = {e for e in pred if e[0] in nodes or e[1] in nodes}
        component_count = sum(bool(nodes & comp) for comp in components)
        splits += max(0,component_count-1)
        good += int(got == expected)
    merges = sum(max(0,len(set(labels[list(c)]))-1) for c in components)
    return {"tp":tp,"fp":fp,"fn":fn,"micro_f1":f1(tp,fp,fn),
            "scene_f1":1. if not pred and not truth else f1(tp,fp,fn),
            "exact_scene":int(pred == truth), "exact_contours":good,
            "n_contours":len(np.unique(labels)), "false_merges":merges,
            "false_splits":splits,"cycles":len(nx.cycle_basis(graph)),
            "base_id":scene.meta["base_id"],"index":scene.meta["index"]}


def evaluate(scenes: list[Scene], outputs: list[tuple[np.ndarray,np.ndarray]],
             tau: float, algorithm: str = "matching") -> tuple[dict,list[dict],dict]:
    rows, ranking, reciprocal, endpoint_correct, confs, nll = [],[],[],[],[],[]
    edge_y, edge_score, none_y, none_pred = [],[],[],[]
    predictions = []
    for scene,(score,none) in zip(scenes,outputs):
        n = len(scene.x)
        weights = gain(score,none)
        pred = decode(weights,scene.same,tau,algorithm)
        predictions.append(pred)
        row = scene_counts(scene,pred)
        rows.append(row)
        z = np.c_[np.where(scene.same,-1e9,score),none]
        prob = np.exp(z-z.max(1,keepdims=True))
        prob /= prob.sum(1,keepdims=True)
        target = np.where(scene.target < 0,n,scene.target)
        arg = z.argmax(1)
        endpoint_correct.extend(arg == target)
        confs.extend(prob.max(1))
        nll.extend(-np.log(np.maximum(prob[np.arange(n),target],1e-12)))
        none_y.extend(scene.target < 0)
        none_pred.extend(arg == n)
        for i,j in enumerate(scene.target):
            if j < 0:
                continue
            competitors = np.where(scene.same[i],-np.inf,score[i])
            # Stable, conservative ranking counts ties as occupying higher ranks.
            rank = 1+np.sum(competitors > score[i,j])
            ranking.append(float(rank == 1))
            reciprocal.append(1/float(rank))
        i,j = np.where(np.triu(~scene.same,1))
        edge_y.extend(scene.target[i] == j)
        edge_score.extend(weights[i,j])
    total = {k:sum(r[k] for r in rows) for k in
             ("tp","fp","fn","exact_scene","exact_contours","n_contours",
              "false_merges","false_splits","cycles")}
    tp,fp,fn = (total[k] for k in ("tp","fp","fn"))
    ny,npred = np.asarray(none_y),np.asarray(none_pred)
    ntp,nfp,nfn = np.sum(ny&npred),np.sum(~ny&npred),np.sum(ny&~npred)
    conf,correct = np.asarray(confs),np.asarray(endpoint_correct)
    ece = 0.
    for lo in np.linspace(0,.9,10):
        take = (conf >= lo)&(conf < lo+.1+1e-9)
        if take.any():
            ece += take.mean()*abs(conf[take].mean()-correct[take].mean())
    result = {**total,"micro_f1":f1(tp,fp,fn),"precision":tp/max(tp+fp,1),
              "recall":tp/max(tp+fn,1),"macro_scene_f1":np.mean([r["scene_f1"] for r in rows]),
              "exact_scene_rate":total["exact_scene"]/len(rows),
              "exact_contour_rate":total["exact_contours"]/max(total["n_contours"],1),
              "top1_linked":np.mean(ranking) if ranking else 0.,
              "mrr_linked":np.mean(reciprocal) if reciprocal else 0.,
              "edge_ap":average_precision_score(edge_y,edge_score) if any(edge_y) else 0.,
              "none_f1":f1(ntp,nfp,nfn),"endpoint_ece":ece,"endpoint_nll":np.mean(nll),
              "tau":tau,"n_scenes":len(rows)}
    if scenes[0].meta["split"] == "context":
        result["both_context_scenes_correct"] = np.mean([
            rows[k]["exact_scene"] and rows[k+1]["exact_scene"] for k in range(0,len(rows),2)])
    # Keep a compact PR curve for plots (AP above uses every permissible edge).
    precision,recall,thresholds = precision_recall_curve(edge_y,edge_score)
    idx = np.linspace(0,len(precision)-1,min(300,len(precision))).astype(int)
    curves = {"precision":precision[idx].tolist(),"recall":recall[idx].tolist(),
              "predictions":[sorted(p) for p in predictions]}
    return result,rows,curves


def calibrate(scenes: list[Scene], outputs: list[tuple[np.ndarray,np.ndarray]],
              grid_size: int = 13) -> float:
    """Same validation-only quantile search and objective for every method."""
    values = np.concatenate([gain(s,a)[np.triu(~scene.same,1)]
                             for scene,(s,a) in zip(scenes,outputs)])
    # Candidate best-per-end gains cover useful thresholds better than all negatives.
    best = np.concatenate([np.where(scene.same,-np.inf,gain(s,a)).max(1)
                           for scene,(s,a) in zip(scenes,outputs)])
    grid = np.unique(np.r_[np.quantile(best,np.linspace(0,1,grid_size)),
                           np.quantile(values,[0,.25,.5,.75]),0.])
    best_tau, best_f1 = float(grid[0]),-1.
    for tau in grid:
        tp=fp=fn=0
        for scene,(s,a) in zip(scenes,outputs):
            p = decode(gain(s,a),scene.same,float(tau))
            t,f,m = counts(p,true_edges(scene.target))
            tp,fp,fn=tp+t,fp+f,fn+m
        value = f1(tp,fp,fn)
        if value > best_f1:
            best_tau,best_f1=float(tau),value
    return best_tau


def paired_bootstrap(a: list[list[dict]], b: list[list[dict]],
                     repetitions: int = 2000, seed: int = 991) -> dict:
    """Paired resampling of training seeds and independent scene groups."""
    rng = np.random.default_rng(seed)
    assert len(a) == len(b)
    keys = [r["base_id"] for r in a[0]]
    groups = list(dict.fromkeys(keys))
    groups_idx = [np.flatnonzero(np.asarray(keys) == k) for k in groups]
    def array(rows):
        return np.asarray([[r[k] for k in ("tp","fp","fn")] for r in rows])
    aa,bb = np.stack([array(r) for r in a]),np.stack([array(r) for r in b])
    def score(arr):
        totals=arr.sum(0)
        return f1(*totals)
    differences=[score(x)-score(y) for x,y in zip(aa,bb)]
    samples=[]
    for _ in range(repetitions):
        seeds=rng.integers(0,len(a),len(a))
        ids=np.concatenate([groups_idx[i] for i in rng.integers(0,len(groups),len(groups))])
        samples.append(np.mean([score(aa[s,ids])-score(bb[s,ids]) for s in seeds]))
    lo,hi=np.quantile(samples,[.025,.975])
    return {"mean_difference":float(np.mean(differences)),"per_seed":differences,
            "ci95":[float(lo),float(hi)],"n_seeds":len(a),"n_base_scenes":len(groups),
            "bootstrap_repetitions":repetitions,
            "practical_criterion_met":bool(np.mean(differences)>=.02 and lo>0)}

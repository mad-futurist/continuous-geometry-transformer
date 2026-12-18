"""Publication-friendly dataset, precision-recall, gap and failure figures."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import Scene
from .decoding import true_edges


def draw(ax,scene: Scene,pred=None,title: str=""):
    for p in scene.fragments:
        ax.plot(p[:,0],p[:,1],color=".35",lw=1.5)
    ax.scatter(*scene.x[:,:2].T,s=9,color="black",zorder=4)
    if pred is None:
        for i,j in true_edges(scene.target):
            p=scene.x[[i,j],:2]
            ax.plot(*p.T,"--",color="#25834a",lw=1.2)
    else:
        truth=true_edges(scene.target)
        for i,j in truth-set(map(tuple,pred)):
            ax.plot(*scene.x[[i,j],:2].T,":",color="#e09420",lw=1.5)
        for i,j in pred:
            color="#25834a" if (i,j) in truth else "#cf3030"
            ax.plot(*scene.x[[i,j],:2].T,color=color,lw=1.5)
    ax.set_aspect("equal"); ax.set_title(title,fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])


def dataset_figure(scenes: list[Scene],path: Path):
    path.parent.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(2,3,figsize=(10,6))
    for ax,s in zip(axes.flat,scenes): draw(ax,s,title=f"Scene {s.meta['index']}; {len(s.x)} endpoints")
    fig.suptitle("Visible observations; dashed green = true endpoint links (not reconstructed geometry)")
    fig.tight_layout(); fig.savefig(path); fig.savefig(path.with_suffix(".png"),dpi=180); plt.close(fig)


def report_figures(config,sets,summary,bundles):
    out=Path(config["output"])/"figures"; out.mkdir(exist_ok=True)
    methods=config["methods"]
    # Learning curves average over seeds without aligning separate best epochs.
    fig,ax=plt.subplots(figsize=(7,4))
    for kind in methods:
        if (kind,config["seeds"][0]) not in bundles: continue
        histories=[bundles[(kind,s)]["timing"]["history"] for s in config["seeds"]]
        values=np.array([[r["val_loss"] for r in h] for h in histories])
        ax.plot(np.arange(values.shape[1])+1,values.mean(0),label=kind)
    ax.set(xlabel="Epoch",ylabel="Validation endpoint cross entropy",yscale="log")
    ax.legend(ncol=2); fig.tight_layout(); fig.savefig(out/"learning_curves.svg"); plt.close(fig)
    # PR uses same seed for readable curves; full AP for all seeds is in CSV.
    fig,ax=plt.subplots(figsize=(6,4))
    for kind in methods:
        seed=0 if (kind,0) in bundles else config["seeds"][0]
        curve=bundles[(kind,seed)]["details"]["composition"]["matching"]["pr"]
        ax.plot(curve["recall"],curve["precision"],label=kind)
    ax.set(xlabel="Recall",ylabel="Precision",title="Composition OOD: admissible pair PR, seed 42")
    ax.legend(ncol=2); fig.tight_layout(); fig.savefig(out/"pr_composition.svg"); plt.close(fig)
    # Scene-level gap-bin F1: bins by mean gap / typical visible length.
    fig,ax=plt.subplots(figsize=(7,4))
    bins=np.array([0,.15,.25,.35,.5,.7,.9,1.1])
    for kind in methods:
        seed=0 if (kind,0) in bundles else config["seeds"][0]
        totals=np.zeros((len(bins)-1,3))
        for split in ("iid","gap"):
            rows=bundles[(kind,seed)]["details"][split]["matching"]["rows"]
            for scene,row in zip(sets[split],rows):
                gaps=scene.meta.get("gaps",[])
                if not gaps: continue
                x=np.mean([g["relative_visible_length"] for g in gaps])
                k=np.clip(np.searchsorted(bins,x)-1,0,len(totals)-1)
                totals[k]+=[row["tp"],row["fp"],row["fn"]]
        keep=totals.sum(1)>0
        y=2*totals[:,0]/np.maximum(2*totals[:,0]+totals[:,1]+totals[:,2],1)
        ax.plot(((bins[:-1]+bins[1:])/2)[keep],y[keep],"o-",label=kind)
    ax.set(xlabel="Mean missing length / typical visible-fragment length",
           ylabel="Micro-F1 within scene bin",title="IID + Gap OOD, frozen validation threshold; seed 42")
    ax.legend(ncol=2); fig.tight_layout(); fig.savefig(out/"f1_vs_gap.svg"); plt.close(fig)
    # A reproducible counterexample, selected after evaluation, never for tuning.
    seed=config["seeds"][0]
    c=bundles[("cgt",seed)]["details"]["composition"]["matching"]
    p=bundles[("pair",seed)]["details"]["composition"]["matching"]
    differences=[r["scene_f1"]-s["scene_f1"] for r,s in zip(c["rows"],p["rows"])]
    idx=int(np.argmin(differences))
    panels=[("Ground-truth links",None)]
    for kind in methods:
        s=0 if (kind,0) in bundles else seed
        panels.append((kind,bundles[(kind,s)]["details"]["composition"]["matching"]["pr"]["predictions"][idx]))
    fig,axes=plt.subplots(3,3,figsize=(11,9))
    for ax,(name,pred) in zip(axes.flat,panels): draw(ax,sets["composition"][idx],pred,name)
    fig.suptitle("Same scene; green correct, red false, orange dotted missed links")
    fig.tight_layout(); fig.savefig(out/"failure_comparison.svg"); fig.savefig(out/"failure_comparison.png",dpi=160); plt.close(fig)
    (out.parent/"counterexample.json").write_text(json.dumps({"split":"composition","index":idx,
        "seed":seed,"cgt_scene_f1":c["rows"][idx]["scene_f1"],"pair_scene_f1":p["rows"][idx]["scene_f1"],
        "simple_beats_complex":bool(differences[idx]<0)},indent=2))


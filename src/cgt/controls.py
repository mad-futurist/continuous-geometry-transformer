"""Executed tiny-set overfit, shuffled-label negative control and bias ablation."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from .data import dataset
from .training import train,infer
from .metrics import evaluate,calibrate


def shuffle_targets(scenes,seed=804):
    """Fixed random admissible matchings, preserving the number of true edges."""
    rng=np.random.default_rng(seed)
    result=copy.deepcopy(scenes)
    for scene in result:
        count=int((scene.target>=0).sum()//2)
        n=len(scene.x)
        target=np.full(n,-1,dtype=np.int64)
        available=list(rng.permutation(n))
        for _ in range(count):
            possibilities=[(i,j) for i in available for j in available if i<j and not scene.same[i,j]]
            if not possibilities: break
            i,j=possibilities[rng.integers(len(possibilities))]
            target[i],target[j]=j,i
            available.remove(i); available.remove(j)
        scene.target=target
    return result


def run_controls(config):
    from .cli import write_json
    out=Path(config["output"]); result={}
    tr=dataset("train",config["train"],config["data_seed"])
    va=dataset("val",config["val"],config["data_seed"])
    tiny_config={**config,"epochs":200,"batch_size":8}
    tiny,timing=train(tr[:8],tr[:8],"cgt",42,tiny_config,out/"checkpoints"/"overfit8")
    outputs=infer(tiny,tr[:8],8)[0]
    tau=calibrate(tr[:8],outputs)
    result["overfit8"]={"metrics":evaluate(tr[:8],outputs,tau)[0],"timing":timing,
                        "threshold_fit_on_training":True}
    shuffled,timing=train(shuffle_targets(tr),va,"cgt",42,config,out/"checkpoints"/"shuffled_labels")
    vo=infer(shuffled,va)[0]; tau=calibrate(va,vo)
    result["shuffled_labels"]={"validation_true_labels":evaluate(va,vo,tau)[0],"timing":timing,
        "note":"training links randomized; true validation labels used for checkpoint/threshold, conservative negative control"}
    random,timing=train(tr,va,"cgt_random",42,config,out/"checkpoints"/"cgt_random_42")
    vo=infer(random,va)[0]; tau=calibrate(va,vo)
    result["random_bias_initialization"]={"timing":timing,"tau":tau,"metrics":{}}
    for split in ("iid","gap","composition"):
        scenes=dataset(split,config["test"],config["data_seed"])
        result["random_bias_initialization"]["metrics"][split]=evaluate(scenes,infer(random,scenes)[0],tau)[0]
    write_json(out/"controls.json",result)
    print("CONTROLS",result["overfit8"]["metrics"]["exact_scene_rate"],flush=True)

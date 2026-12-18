"""Post-hoc correction of context scale, with original results kept intact.

Original ABC gap/fragment = 0.229/0.13 = 1.76, versus training 0.12--0.35.
Keep endpoint geometry and labels; lengthen each observed straight fragment to
0.8, resample at 0.026 spacing. This makes the gap ratio 0.286, in training range.
All methods, original weights, original tau. No retraining or tuning.
"""
import copy
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from cgt.data import context_pair,make_scene,save_dataset,digest
from cgt.models import LinkNet
from cgt.training import infer,seed_all
from cgt.baselines import heuristic
from cgt.metrics import evaluate
from cgt.visualization import draw
from cgt.cli import write_json,write_csv


def corrected_pair(index: int,seed: int=20270117):
    originals=context_pair(index,seed)
    out=[]
    for original in originals:
        fragments=[]
        for points in original.fragments:
            tangent=(points[-1]-points[0]); tangent/=np.linalg.norm(tangent)
            fragments.append(points[-1]-np.linspace(.8,0,32)[:,None]*tangent)
        order=np.argsort(original.meta["endpoint_permutation"])
        unshuffled=original.target[order]
        perm=np.array(original.meta["endpoint_permutation"])
        target=np.where(unshuffled<0,-1,perm[unshuffled])
        links=[(i,int(j)) for i,j in enumerate(target) if j>i]
        curves=[int(original.curve_ids[order][2*k]) for k in range(4)]
        out.append(make_scene(fragments,curves,links,np.random.default_rng(0),
            {**original.meta,"version":"endpoint-v1.0-context-diagnostic-v1.1",
             "diagnostic_amendment":"visible length 0.13 -> 0.8, no change to ABCD linked endpoint positions",
             "original_source_sha256":original.meta["source_sha256"],
             "source_sha256":digest(np.concatenate(fragments)),
             "original_observations_sha256":original.meta["observations_sha256"]}))
    return out


def main():
    config=yaml.safe_load(Path("configs/smoke.yaml").read_text())
    root=Path(config["output"])
    seed_all(42)
    # Protocol states rationale before evaluating any v1.1 model outputs.
    write_json(root/"context_v1_1_protocol.json",{
        "created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
        "status":"post-hoc secondary diagnostic, never part of primary confirmatory metric",
        "reason":"original gap/fragment ratio 1.76 vs training 0.12--0.35",
        "change":"fragment length 0.8 and 32 points; fixed ABCD connection-end coordinates",
        "frozen_weights_and_thresholds":True,"n_pairs":config["context_pairs"]})
    scenes=[s for i in range(config["context_pairs"]) for s in corrected_pair(i,config["data_seed"])]
    save_dataset(scenes,root/"datasets"/"context_v1_1")
    (root/"manifests"/"context_v1_1.jsonl").write_bytes((root/"datasets"/"context_v1_1"/"manifest.jsonl").read_bytes())
    all_rows=[]; details={}
    for kind in config["methods"]:
        seeds=[0] if kind in ("distance","tangent","hermite") else config["seeds"]
        for seed in seeds:
            bundle=json.loads((root/"runs"/f"{kind}_{seed}.json").read_text())
            if seed:
                saved=torch.load(root/"checkpoints"/f"{kind}_{seed}"/"best.pt",map_location="cpu",weights_only=False)
                model=LinkNet(kind,config["d"]); model.load_state_dict(saved["model"])
                output=infer(model,scenes)[0]
            else:
                output=[(heuristic(s,kind,bundle["coefficient"]),np.zeros(len(s.x))) for s in scenes]
            for algorithm in ("greedy","matching"):
                metrics,rows,curve=evaluate(scenes,output,bundle["tau"],algorithm)
                all_rows.append({"model":kind,"seed":seed,"decoder":algorithm,**metrics})
                details[f"{kind}_{seed}_{algorithm}"]={"rows":rows,"curve":curve}
    write_csv(root/"context_v1_1_metrics.csv",all_rows)
    write_json(root/"context_v1_1_details.json",details)
    fig,axes=plt.subplots(1,3,figsize=(11,4))
    draw(axes[0],scenes[0],title="Context v1.1: D above")
    draw(axes[1],scenes[1],title="Context v1.1: D below")
    curve=details["pair_42_matching"]["curve"]
    draw(axes[2],scenes[0],curve["predictions"][0],"Pair MLP + matching, seed42")
    fig.tight_layout(); fig.savefig(root/"figures"/"context_v1_1.svg"); plt.close(fig)
    print("Context v1.1 complete")


if __name__=="__main__": main()

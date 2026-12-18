"""Command line runner: protocol freeze, audit, train/evaluate and report."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score,balanced_accuracy_score

from .data import dataset,save_dataset,Scene,VERSION
from .baselines import heuristic,fit_nuisance,nuisance_rows
from .decoding import gain,decode,true_edges
from .geometry import endpoint_features
from .metrics import evaluate,calibrate,paired_bootstrap
from .training import train,infer,seed_all


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    def convert(x):
        if isinstance(x,np.generic): return x.item()
        if isinstance(x,np.ndarray): return x.tolist()
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=convert),encoding="utf-8")


def write_csv(path: Path,rows: list[dict]) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def environment() -> dict:
    return {"python":sys.version,"platform":platform.platform(),"device":"cpu",
            "cuda_available_in_this_build":torch.cuda.is_available(),
            "packages":{k:importlib.metadata.version(k) for k in
                        ("numpy","scipy","torch","scikit-learn","networkx","matplotlib","PyYAML")}}


def freeze(config: dict,out: Path) -> None:
    """Immutable contract established before generating independent tests."""
    sources={str(p).replace("\\","/"):hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(Path("src/cgt").glob("*.py"))}
    contract={"config":config,"generator_version":VERSION,"source_hashes":sources,
              "primary":"CGT minus B5 micro-F1 on Composition OOD, maximum-weight matching",
              "criterion":"mean paired delta >= 0.02 and lower paired bootstrap CI > 0",
              "tuning":"one fixed hyperparameter trial per method; checkpoint by val CE; validation-only threshold grid",
              "scope":"CPU smoke, not target 10k benchmark; no raster superiority claim",
              "created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
    path=out/"frozen_protocol.json"
    if path.exists():
        old=json.loads(path.read_text(encoding="utf-8"))
        if old["config"]!=config:
            raise RuntimeError("Protocol/config mismatch: choose a new output directory")
        approved=old["source_hashes"]
        amendment=out/"protocol_amendment.json"
        if amendment.exists():
            approved=json.loads(amendment.read_text(encoding="utf-8"))["approved_final_source_hashes"]
        if sources!=approved:
            raise RuntimeError("Source/protocol mismatch: use a new output directory or document and rerun affected results")
        return
    write_json(path,contract)
    (out/"frozen_protocol.sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest()+"\n")


def audit(config: dict) -> None:
    out=Path(config["output"])
    tr=dataset("train",config["train"],config["data_seed"])
    va=dataset("val",config["val"],config["data_seed"])
    model=fit_nuisance(tr)
    x=np.concatenate([nuisance_rows(s) for s in va]); y=np.concatenate([s.target<0 for s in va])
    p=model.predict_proba(x)[:,1]
    result={"features":["radius_from_visible_scene_center","visible_fragment_length","visible_spacing"],
            "validation_auc":roc_auc_score(y,p),
            "validation_balanced_accuracy":balanced_accuracy_score(y,p>.5),
            "none_prevalence":y.mean(),"constant_accuracy":max(y.mean(),1-y.mean()),
            "development_generator_before_fix_auc":0.6583343425780147,
            "fix":"IID visible fragment lengths independent of free ends; independent density per fragment",
            "remaining_limitation":"weak radial/end-location cue remains; not claimed perfectly artifact-free"}
    write_json(out/"nuisance_audit.json",result)
    print(json.dumps(result,indent=2),flush=True)


def duplicate_audit(sets: dict[str,list[Scene]]) -> dict:
    """Exact source/normalized hashes and a visible rotation-invariant near-duplicate screen."""
    hashes={}; collisions=[]; descriptors=[]; labels=[]
    for split,scenes in sets.items():
        if split in ("context","ambiguous"): continue
        for scene in scenes:
            for key in ("source_sha256","normalized_sha256"):
                h=scene.meta[key]
                if h in hashes and hashes[h]!=split: collisions.append([hashes[h],split,h])
                hashes[h]=split
            p=scene.x[:,:2]; p=p-p.mean(0)
            distances=np.linalg.norm(p[:,None]-p[None,:],axis=-1)
            d=distances[np.triu_indices(len(p),1)]
            signature=np.r_[len(p)/50,np.quantile(d/max(np.median(d),1e-8),np.linspace(0,1,16))]
            descriptors.append(signature); labels.append(split)
    from scipy.spatial.distance import cdist
    dd=cdist(np.array(descriptors),np.array(descriptors))
    labels=np.array(labels)
    dd[labels[:,None]==labels[None,:]]=np.inf
    nearest=dd.min(1)
    return {"cross_split_hash_collisions":collisions,
            "near_duplicate_descriptor":"endpoint count + 16 quantiles of scale-normalized pair distances",
            "near_duplicate_min_distance":nearest.min(),
            "near_duplicate_screen_threshold":1e-5,
            "near_duplicate_screen_count":int((nearest<1e-5).sum()),
            "limitation":"descriptor screen is not a proof of non-equivalence"}


def classical_outputs(scenes: list[Scene],kind: str,coefficient: float=.2):
    return [(heuristic(s,kind,coefficient),np.zeros(len(s.x))) for s in scenes]


def measure_decoder(scenes,outputs,tau):
    t=time.perf_counter()
    for scene,(s,a) in zip(scenes[:32],outputs[:32]): decode(gain(s,a),scene.same,tau)
    return (time.perf_counter()-t)*1000/min(32,len(scenes))


def run(config: dict) -> None:
    out=Path(config["output"]); out.mkdir(parents=True,exist_ok=True)
    seed_all(42,config.get("threads",2))
    audit(config)
    freeze(config,out)
    write_json(out/"environment.json",environment())
    sets={}
    for split in ("train","val","iid","gap","composition","gap_val","family","context","ambiguous"):
        count=(config[split] if split in ("train","val") else config["context_pairs"] if split=="context"
               else 20 if split=="ambiguous" else config["val"] if split=="gap_val" else config["test"])
        t=time.perf_counter()
        sets[split]=dataset(split,count,config["data_seed"],config.get("curvature",False))
        save_dataset(sets[split],out/"datasets"/split)
        print(f"generated {split}: {len(sets[split])} scenes ({time.perf_counter()-t:.1f}s)",flush=True)
    write_json(out/"duplicate_audit.json",duplicate_audit(sets))
    # Manifests remain reviewable even when compressed scene arrays are ignored by Git.
    for split in sets:
        target=out/"manifests"/f"{split}.jsonl"
        target.parent.mkdir(exist_ok=True)
        target.write_bytes((out/"datasets"/split/"manifest.jsonl").read_bytes())
    from .visualization import dataset_figure
    dataset_figure(sets["train"][:6],out/"figures"/"dataset.svg")
    summary=[]
    per_seed={}
    for kind in config["methods"]:
        seeds=[0] if kind in ("distance","tangent","hermite") else config["seeds"]
        for seed in seeds:
            result_path=out/"runs"/f"{kind}_{seed}.json"
            if result_path.exists():
                bundle=json.loads(result_path.read_text(encoding="utf-8"))
                summary+=bundle["summary"]
                per_seed[(kind,seed)]=bundle
                print(f"reusing completed {kind} {seed}",flush=True)
                continue
            started=time.perf_counter()
            print(f"RUN {kind} seed={seed}",flush=True)
            timing={"active_parameters":0}
            coefficient=.2
            if seed:
                model,timing=train(sets["train"],sets["val"],kind,seed,config,out/"checkpoints"/f"{kind}_{seed}")
                val_output,_=infer(model,sets["val"],config["batch_size"])
            else:
                if kind=="tangent":
                    candidates=[]
                    for coefficient in (.05,.2,.8):
                        vo=classical_outputs(sets["val"],kind,coefficient)
                        threshold=calibrate(sets["val"],vo)
                        score=evaluate(sets["val"],vo,threshold)[0]["micro_f1"]
                        candidates.append((score,coefficient))
                    coefficient=max(candidates)[1]
                val_output=classical_outputs(sets["val"],kind,coefficient)
            tau=calibrate(sets["val"],val_output)
            rows,details=[],{}
            for split in ("val","iid","gap","composition","family","context"):
                scenes=sets[split]
                if seed:
                    output,inference_timing=infer(model,scenes,config["batch_size"])
                else:
                    t=time.perf_counter(); output=classical_outputs(scenes,kind,coefficient)
                    inference_timing={"batched_model_ms_per_scene":1000*(time.perf_counter()-t)/len(scenes)}
                decoder_ms=measure_decoder(scenes,output,tau)
                details[split]={}
                for algorithm in ("greedy","matching"):
                    metrics,scene_rows,curve=evaluate(scenes,output,tau,algorithm)
                    row={"model":kind,"seed":seed,"split":split,"decoder":algorithm,**metrics,
                         "active_parameters":timing["active_parameters"],**inference_timing,
                         "matching_ms_per_scene":decoder_ms}
                    rows.append(row)
                    details[split][algorithm]={"rows":scene_rows,"pr":curve}
                    write_csv(out/"scene_metrics"/f"{kind}_{seed}_{split}_{algorithm}.csv",scene_rows)
                path=out/"predictions"/f"{kind}_{seed}_{split}.npz"
                path.parent.mkdir(exist_ok=True)
                np.savez_compressed(path,**{f"{i}_{k}":v for i,z in enumerate(output) for k,v in zip(("score","none"),z)})
                if split=="gap":
                    recal_scenes=sets["gap_val"]
                    recal_output=(infer(model,recal_scenes,config["batch_size"])[0] if seed
                                  else classical_outputs(recal_scenes,kind,coefficient))
                    recal_tau=calibrate(recal_scenes,recal_output)
                    metrics,_,_=evaluate(scenes,output,recal_tau)
                    rows.append({"model":kind,"seed":seed,"split":"gap_recalibrated","decoder":"matching",**metrics})
            # Ambiguous inputs are scored against either admissible ground truth,
            # and are deliberately excluded from the primary/test aggregate.
            amb=sets["ambiguous"]
            ao=infer(model,amb,config["batch_size"])[0] if seed else classical_outputs(amb,kind,coefficient)
            coverage=[]
            for k in range(0,len(amb),2):
                p=decode(gain(*ao[k]),amb[k].same,tau)
                coverage.append(p in (true_edges(amb[k].target),true_edges(amb[k+1].target)))
            bundle={"model":kind,"seed":seed,"tau":tau,"coefficient":coefficient,
                    "timing":timing,"summary":rows,"details":details,
                    "ambiguous_admissible_exact_rate":np.mean(coverage),
                    "total_seconds":time.perf_counter()-started}
            write_json(result_path,bundle)
            summary+=rows; per_seed[(kind,seed)]=bundle
            write_csv(out/"metrics.csv",summary)
            current=next(r for r in rows if r["split"]=="composition" and r["decoder"]=="matching")
            print(f"DONE {kind} {seed} composition F1={current['micro_f1']:.4f} ({bundle['total_seconds']:.1f}s)",flush=True)
    a=[per_seed[("cgt",s)]["details"]["composition"]["matching"]["rows"] for s in config["seeds"]]
    b=[per_seed[("transformer",s)]["details"]["composition"]["matching"]["rows"] for s in config["seeds"]]
    primary=paired_bootstrap(a,b,config["bootstrap"])
    write_json(out/"primary_result.json",primary)
    write_csv(out/"metrics.csv",summary)
    from .visualization import report_figures
    report_figures(config,sets,summary,per_seed)
    print("PRIMARY",json.dumps(primary),flush=True)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["run","audit","generate","train","evaluate","report","controls"])
    parser.add_argument("--config",default="configs/smoke.yaml")
    parser.add_argument("--method",default="cgt")
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    config=yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.command=="audit": audit(config)
    elif args.command=="generate":
        for split,n in (("train",config["train"]),("val",config["val"])):
            save_dataset(dataset(split,n,config["data_seed"]),Path(config["output"])/"datasets"/split)
    elif args.command=="train":
        train(dataset("train",config["train"],config["data_seed"]),
              dataset("val",config["val"],config["data_seed"]),args.method,args.seed,config,
              Path(config["output"])/"checkpoints"/f"{args.method}_{args.seed}")
    elif args.command=="evaluate":
        # Resume run reuses completed checkpoints and evaluates remaining methods.
        config["methods"]=[args.method]
        evaluate_checkpoint(config,args.method,args.seed)
    elif args.command=="report":
        from .report import build_report
        build_report(config)
    elif args.command=="controls":
        from .controls import run_controls
        run_controls(config)
    else: run(config)


def evaluate_checkpoint(config: dict,kind: str,seed: int) -> None:
    from .models import LinkNet
    checkpoint=Path(config["output"])/"checkpoints"/f"{kind}_{seed}"/"best.pt"
    saved=torch.load(checkpoint,map_location="cpu",weights_only=False)
    model=LinkNet(kind,config["d"],random_bias=kind=="cgt_random")
    model.load_state_dict(saved["model"])
    val=dataset("val",config["val"],config["data_seed"])
    tau=calibrate(val,infer(model,val)[0])
    scenes=dataset("composition",config["test"],config["data_seed"])
    result=evaluate(scenes,infer(model,scenes)[0],tau)[0]
    print(json.dumps(result,indent=2))


if __name__=="__main__": main()

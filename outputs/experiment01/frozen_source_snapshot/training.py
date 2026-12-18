"""Deterministic CPU training, checkpoints, resumption and inference timing."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from .data import Scene, collate
from .models import LinkNet, objective


def seed_all(seed: int, threads: int = 2) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def take(batch: dict, indices) -> dict:
    return {k:v[indices] for k,v in batch.items()}


def train(train_scenes: list[Scene], val_scenes: list[Scene], kind: str,
          seed: int, config: dict, directory: Path, resume: bool = True) -> tuple[LinkNet,dict]:
    """One fixed hyperparameter trial for every learned method, no test access."""
    seed_all(seed,config.get("threads",2))
    device=config.get("device","cpu")
    model=LinkNet(kind,config["d"],random_bias=kind=="cgt_random").to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=config["lr"],weight_decay=1e-4)
    tr,va=collate(train_scenes,device),collate(val_scenes,device)
    directory.mkdir(parents=True,exist_ok=True)
    checkpoint=directory/"last.pt"
    history,best,start,best_state=[],float("inf"),0,None
    generator=torch.Generator().manual_seed(seed+1000)
    if resume and checkpoint.exists():
        state=torch.load(checkpoint,map_location=device,weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history,best,start=state["history"],state["best"],state["epoch"]
        best_state=state["best_state"]
        generator.set_state(state["shuffle_rng"])
    started=time.perf_counter()
    for epoch in range(start,config["epochs"]):
        model.train()
        total,count=0.,0
        for idx in torch.randperm(len(train_scenes),generator=generator).split(config["batch_size"]):
            batch=take(tr,idx.to(device))
            loss=objective(model(batch),batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            total+=float(loss.detach())*len(idx)
            count+=len(idx)
        model.eval()
        with torch.no_grad():
            validation=sum(float(objective(model(b:=take(va,ids.to(device))),b))*len(ids)
                           for ids in torch.arange(len(val_scenes)).split(config["batch_size"])) / len(val_scenes)
        history.append({"epoch":epoch+1,"train_loss":total/count,"val_loss":validation})
        if validation < best:
            best=validation
            best_state=copy.deepcopy(model.state_dict())
            torch.save({"model":best_state,"kind":kind,"seed":seed,"config":config},directory/"best.pt")
        torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"epoch":epoch+1,
                    "history":history,"best":best,"best_state":best_state,
                    "shuffle_rng":generator.get_state()},checkpoint)
        if epoch in (0,config["epochs"]-1) or (epoch+1)%10 == 0:
            print(f"{kind} seed={seed} epoch={epoch+1} train={total/count:.4f} val={validation:.4f}",flush=True)
    model.load_state_dict(best_state)
    model.eval()
    timing={"training_seconds_this_invocation":time.perf_counter()-started,
            "active_parameters":model.active_parameters(),"best_val_loss":best,
            "best_epoch":min(history,key=lambda r:r["val_loss"])["epoch"],"history":history}
    (directory.parent.parent/f"{kind}_{seed}_training.json").write_text(json.dumps(timing,indent=2),encoding="utf-8")
    return model,timing


@torch.no_grad()
def infer(model: LinkNet, scenes: list[Scene], batch_size: int = 32,
          device: str = "cpu") -> tuple[list[tuple[np.ndarray,np.ndarray]],dict]:
    model.eval()
    result,feature_time,model_time=[],0.,0.
    # Warm up on the same shape, without consuming or changing model state.
    warm=collate(scenes[:min(batch_size,len(scenes))],device)
    model(warm)
    for k in range(0,len(scenes),batch_size):
        chunk=scenes[k:k+batch_size]
        t=time.perf_counter()
        batch=collate(chunk,device)
        feature_time+=time.perf_counter()-t
        t=time.perf_counter()
        out=model(batch).cpu().numpy()
        model_time+=time.perf_counter()-t
        for s,z in zip(chunk,out):
            n=len(s.x)
            result.append((z[:n,:n].astype(float),z[:n,-1].astype(float)))
    return result,{"feature_encoding_ms_per_scene":1000*feature_time/len(scenes),
                   "batched_model_ms_per_scene":1000*model_time/len(scenes)}


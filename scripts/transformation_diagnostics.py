"""Descriptive diagnostics of model transformations; never tune on these scores."""
import copy
import json
from pathlib import Path

import numpy as np
import torch

from cgt.data import dataset
from cgt.models import LinkNet
from cgt.training import infer,seed_all
from cgt.metrics import evaluate
from cgt.decoding import decode,gain

root=Path("outputs/experiment01")
scenes=dataset("val",40)
seed_all(42)
results={}
for kind in ("pair","local","transformer","gnn","cgt"):
    saved=torch.load(root/"checkpoints"/f"{kind}_42"/"best.pt",map_location="cpu",weights_only=False)
    model=LinkNet(kind,saved["config"]["d"])
    model.load_state_dict(saved["model"])
    tau=json.loads((root/"runs"/f"{kind}_42.json").read_text())["tau"]
    original=infer(model,scenes)[0]
    rows={}
    for mode in ("rotation","translation","scaling","reflection"):
        angle=.83
        rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        matrix={"rotation":rot,"translation":np.eye(2),"scaling":np.eye(2)*2,
                "reflection":np.diag([-1.,1.])}[mode]
        scale=2. if mode=="scaling" else 1.
        shift=np.array([.5,-.4]) if mode=="translation" else np.zeros(2)
        transformed=copy.deepcopy(scenes)
        for scene in transformed:
            scene.x[:,:2]=scene.x[:,:2]@matrix.T+shift
            scene.x[:,2:4]=scene.x[:,2:4]@matrix.T/scale
            scene.x[:,4]*=scale; scene.x[:,7]*=scale
            scene.x[:,5]/=scale
            if mode=="reflection": scene.x[:,5]*=-1
        output=infer(model,transformed)[0]
        changes=[]; maxdiff=0.
        for scene,(a,an),(b,bn) in zip(scenes,original,output):
            take=~scene.same
            maxdiff=max(maxdiff,float(np.max(abs(a[take]-b[take]))),float(np.max(abs(an-bn))))
            changes.append(decode(gain(a,an),scene.same,tau)!=decode(gain(b,bn),scene.same,tau))
        rows[mode]={"max_valid_logit_difference":maxdiff,
                    "fraction_scenes_changed_edges":np.mean(changes),
                    "transformed_micro_f1":evaluate(transformed,output,tau)[0]["micro_f1"]}
    results[kind]=rows
(root/"transformation_diagnostics.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
print(json.dumps(results,indent=2))

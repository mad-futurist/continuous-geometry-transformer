"""Describe frozen observations and hard negatives without selecting test scenes."""
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cgt.data import Scene
from cgt.geometry import endpoint_features
from cgt.baselines import nuisance_rows

root=Path("outputs/experiment01")
results={}
fig,axes=plt.subplots(1,3,figsize=(12,3.5))
for split in ("train","val","iid","gap","composition","family"):
    ns,angles,lengths,spacing,curvature=[],[],[],[],[]
    hard,total=0,0
    radius_none,radius_gap=[],[]
    feature_seconds=0.
    for path in sorted((root/"datasets"/split).glob("*.npz")):
        z=np.load(path)
        x,same,target=z["x"],z["same"],z["target"]
        ns.append(len(x)); angles.extend(np.arctan2(x[:,3],x[:,2]))
        lengths.extend(x[:,4]); spacing.extend(x[:,7])
        delta=np.linalg.norm(x[:,None,:2]-x[None,:,:2],axis=-1)
        delta[same]=np.inf
        nearest=delta.argmin(1)
        paired=target>=0
        hard+=np.sum(nearest[paired]!=target[paired]); total+=paired.sum()
        radius=np.linalg.norm(x[:,:2]-x[:,:2].mean(0),axis=-1)/max(np.median(x[:,4]),1e-8)
        radius_none.extend(radius[~paired]); radius_gap.extend(radius[paired])
        fragments=[z[k] for k in z.files if k.startswith("fragment_")]
        t=time.perf_counter()
        for p in fragments: endpoint_features(p)
        feature_seconds+=time.perf_counter()-t
        for p in fragments:
            f=endpoint_features(p,True)
            curvature.extend(f[f[:,6]>0,5])
    def summary(v):
        return {"mean":float(np.mean(v)),"quantiles":np.quantile(v,[0,.1,.5,.9,1]).tolist()}
    results[split]={"scenes":len(ns),"endpoints":summary(ns),"visible_length":summary(lengths),
                    "visible_spacing":summary(spacing),"estimated_visible_curvature":summary(curvature),
                    "hard_negative_nearest_is_wrong_fraction":float(hard/max(total,1)),
                    "orientation_histogram":np.histogram(angles,bins=16,range=(-np.pi,np.pi))[0].tolist(),
                    "radius_none":summary(radius_none),"radius_linked":summary(radius_gap),
                    "visible_endpoint_estimation_ms_per_scene":1000*feature_seconds/len(ns)}
    axes[0].hist(angles,bins=16,range=(-np.pi,np.pi),histtype="step",density=True,label=split)
    axes[1].hist(lengths,bins=25,histtype="step",density=True,label=split)
    axes[2].hist(np.clip(curvature,-15,15),bins=25,histtype="step",density=True,label=split)
axes[0].set(xlabel="Observed outward angle",ylabel="Density")
axes[1].set(xlabel="Visible fragment length")
axes[2].set(xlabel="Estimated curvature (clipped for plot)")
axes[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(root/"figures"/"data_distributions.svg"); plt.close(fig)
(root/"dataset_diagnostics.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
print("hard-negative fractions",{k:round(v["hard_negative_nearest_is_wrong_fraction"],3) for k,v in results.items()})

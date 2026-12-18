import itertools
import numpy as np

from cgt.data import generate
from cgt.decoding import decode,true_edges
from cgt.metrics import scene_counts


def test_matching_exhaustive():
    rng=np.random.default_rng(4)
    for n in range(2,7):
        for _ in range(3):
            w=rng.normal(size=(n,n)); w=(w+w.T)/2
            same=np.eye(n,dtype=bool)
            edges=list(zip(*np.where(np.triu(~same,1))))
            best=0.
            for bits in itertools.product((0,1),repeat=len(edges)):
                selected=[e for e,b in zip(edges,bits) if b]
                nodes=[i for e in selected for i in e]
                if len(nodes)==len(set(nodes)):
                    best=max(best,sum(w[e] for e in selected))
            chosen=decode(w,same)
            np.testing.assert_allclose(sum(w[e] for e in chosen),best,atol=1e-10)


def test_ideal_predictions_none_and_no_forced_cardinality():
    for i in range(10):
        scene=generate(i,"train")
        w=np.full(scene.same.shape,-10.)
        for a,b in true_edges(scene.target): w[a,b]=w[b,a]=10.
        pred=decode(w,scene.same)
        assert pred==true_edges(scene.target)
        row=scene_counts(scene,pred)
        assert row["exact_scene"]==1
        assert row["exact_contours"]==row["n_contours"]
        assert row["cycles"]==0
    assert decode(-np.ones((4,4)),np.eye(4,dtype=bool))==set()


def test_cycle_is_reported_in_open_curve_mode():
    from cgt.data import make_scene
    p=np.c_[np.linspace(0,1,6),np.zeros(6)]
    scene=make_scene([p,p+2,p+4],[0,1,2],[],np.random.default_rng(0),{"base_id":"cycle","index":0})
    inv=np.argsort(scene.meta["endpoint_permutation"])
    pred={tuple(sorted((int(inv[i]),int(inv[j])))) for i,j in [(1,2),(3,4),(5,0)]}
    row=scene_counts(scene,pred)
    assert row["cycles"]==1 and row["fp"]==3 and row["exact_scene"]==0

import numpy as np
import torch

from cgt.data import generate,context_pair,collate,make_scene
from cgt.geometry import sample_arc,arc_table,endpoint_features,pair_features,merge_intervals,normalized_nodes


def test_arc_lines_circles_and_convergence():
    t=np.linspace(0,2*np.pi,8193)
    circle=np.c_[2*np.cos(t),2*np.sin(t)]
    samples=sample_arc(circle,0,arc_table(circle)[-1],201)
    lengths=np.linalg.norm(np.diff(samples,axis=0),axis=1)
    assert lengths.std()/lengths.mean()<1e-5
    coarse=sample_arc(circle[::2],0,arc_table(circle[::2])[-1],201)
    np.testing.assert_allclose(samples,coarse,atol=2e-6)
    f=endpoint_features(circle[:64],True)
    np.testing.assert_allclose(abs(f[:,5]),.5,rtol=.01)
    line=np.c_[np.linspace(0,1,20),np.zeros(20)]
    np.testing.assert_allclose(endpoint_features(line,True)[:,5],0,atol=1e-8)


def test_reversal_and_no_hidden_input():
    p=np.c_[np.linspace(0,.3,20),np.linspace(0,.3,20)**2]
    np.testing.assert_allclose(endpoint_features(p,True),endpoint_features(p[::-1],True)[::-1],atol=1e-9)
    # Hidden geometry and curve IDs can change, while observed features cannot.
    rng=lambda:np.random.default_rng(42)
    a=make_scene([p,p+.5],[0,0],[(1,2)],rng(),{"base_id":"a"},True)
    b=make_scene([p,p+.5],[100,101],[],rng(),{"base_id":"b"},True)
    np.testing.assert_array_equal(a.x,b.x)
    np.testing.assert_array_equal(a.same,b.same)
    ba,bb=collate([a]),collate([b])
    for key in ("x","g","valid","same"):
        torch.testing.assert_close(ba[key],bb[key])


def test_generation_labels_and_permutation():
    for i in range(12):
        s=generate(i,"train")
        t=generate(i,"train")
        np.testing.assert_array_equal(s.x,t.x)
        assert np.isfinite(s.x).all()
        np.testing.assert_allclose(np.linalg.norm(s.x[:,2:4],axis=1),1)
        for j,k in enumerate(s.target):
            if k>=0:
                assert s.target[k]==j and not s.same[j,k]
                assert s.curve_ids[j]==s.curve_ids[k]
        assert s.same.sum(1).max()==2
        assert s.meta["base_id"]!=generate(i,"val").meta["base_id"]


def test_rigid_scale_and_reflection_features():
    s=generate(0,"train")
    base=pair_features(s.x,s.same)
    angle=.71
    rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    x=s.x.copy()
    x[:,:2]=x[:,:2]@rot.T*3+[4,5]
    x[:,2:4]=x[:,2:4]@rot.T
    x[:,4]*=3
    np.testing.assert_allclose(base,pair_features(x,s.same),atol=3e-6)
    x=s.x.copy()
    x[:,[0,2]]*=-1
    ref=pair_features(x,s.same)
    np.testing.assert_allclose(base[...,:4],ref[...,:4],atol=1e-6)
    np.testing.assert_allclose(base[...,4:6],-ref[...,4:6],atol=1e-6)


def test_coincident_and_masks():
    x=np.zeros((4,8)); x[:,4]=1
    g=pair_features(x,np.eye(4,dtype=bool))
    assert np.isfinite(g).all()
    assert merge_intervals([(1,3),(2,4),(5,6)])==[(1,4),(5,6)]


def test_context_information_and_ambiguity():
    a,b=context_pair(3)
    # Same permutation in both variants; identify ABC using original endpoint indices.
    p=np.array(a.meta["endpoint_permutation"])
    take=p<6
    np.testing.assert_array_equal(a.x[take],b.x[take])
    assert not np.array_equal(a.x,b.x)
    assert not np.array_equal(a.target,b.target)
    # Local controls cannot infer D through whole-scene centering/scale.
    np.testing.assert_allclose(normalized_nodes(a.x)[take],normalized_nodes(b.x)[take],atol=1e-6)
    np.testing.assert_allclose(pair_features(a.x,a.same)[take][:,take],
                               pair_features(b.x,b.same)[take][:,take],atol=1e-6)
    a,b=context_pair(3,ambiguous=True)
    np.testing.assert_array_equal(a.x,b.x)
    assert not np.array_equal(a.target,b.target)


def test_exact_shuffle_map():
    p=np.c_[np.linspace(0,1,6),np.zeros(6)]
    s=make_scene([p,p+2,p+4],[0,0,0],[(1,2),(3,4)],np.random.default_rng(9),{})
    inv=np.argsort(s.meta["endpoint_permutation"])
    assert s.target[inv[1]]==inv[2] and s.target[inv[3]]==inv[4]
    assert s.target[inv[0]]==-1 and s.target[inv[5]]==-1


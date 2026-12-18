"""Small endpoint matching pilot. Run with OPENBLAS_NUM_THREADS=1."""
import os
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def scene(seed, hard=False):
    rng = np.random.default_rng(seed)
    obs, links = [], []
    for _ in range(4):
        angle = rng.uniform(-np.pi, np.pi)
        rot = np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
        shift = rng.normal(0, .13, 2)
        amp, phase = rng.uniform(.04,.18), rng.uniform(0,6.28)
        gaps = rng.uniform(*((.16,.22) if hard else (.04,.10)),2)
        a,b = rng.uniform(-.28,-.16), rng.uniform(.16,.28)
        for k,(lo,hi) in enumerate([(-.6,a-gaps[0]/2),(a+gaps[0]/2,b-gaps[1]/2),(b+gaps[1]/2,.6)]):
            x = np.linspace(lo,hi,16)
            y = amp*np.sin(6*x+phase)
            pts = np.stack([x,y],1) @ rot + shift
            pts += rng.normal(0,.004,pts.shape)
            if k:
                links.append((len(obs)-1,len(obs)))
            for q in (pts,pts[::-1]):
                # Outward direction from the observed fragment alone.
                t = q[0]-q[3]
                obs.append([*q[0],*(t/np.linalg.norm(t))])
    perm = rng.permutation(len(obs))
    target = np.zeros((len(obs),len(obs)),bool)
    for i,j in links:
        target[i,j] = target[j,i] = True
    same = perm[:,None]//2 == perm[None,:]//2
    return np.array(obs)[perm],same,target[np.ix_(perm,perm)]

def features(x):
    delta = x[None,:,:2]-x[:,None,:2]
    d = np.linalg.norm(delta,axis=-1)
    align = (delta*x[:,None,2:]).sum(-1)/np.maximum(d,1e-10)
    agree = -x[:,2:] @ x[:,2:].T
    return np.stack([d,align+align.T,abs(align-align.T),agree],-1)

def data(start,n,hard=False):
    rows = []
    for seed in range(start,start+n):
        x,same,y = scene(seed,hard)
        i,j = np.where(np.triu(~same,1))
        assert not (same & y).any() and y.sum()==16
        assert np.allclose(features(x),features(x).transpose(1,0,2))
        rows.append((features(x)[i,j],y[i,j],i,j))
    return tuple(np.stack(col) for col in zip(*rows))

def evaluate(ds,model,thresholds=None,label='MLP',only_net=False):
    f,y,ii,jj = ds
    scores = [-f[:,:,0], -f[:,:,0]-.12*(2-f[:,:,1]),
              model.predict_proba(f.reshape(-1,4))[:,1].reshape(y.shape)]
    out = []
    for m,s in enumerate(scores):
        if only_net and m<2:
            out.append(None)
            continue
        chosen = np.zeros_like(y)
        for row,(i,j,order) in enumerate(zip(ii,jj,np.argsort(-s,axis=1))):
            used = set()
            for k in order:
                if i[k] not in used and j[k] not in used:
                    used.update((i[k],j[k]))
                    chosen[row,k] = True
        def metrics(t):
            pred = chosen & (s>=t)
            return 2*(pred & y).sum()/(pred.sum()+y.sum()), (pred==y).all(1).mean()
        if thresholds is None:
            t = max(np.quantile(s[chosen],np.linspace(0,1,101)),key=lambda t:metrics(t)[0])
        else:
            t = thresholds[m]
        out.append(t)
        # Each true link must outrank all other edges incident to either endpoint.
        best = np.full((len(y),24),-np.inf)
        for ids in (ii,jj):
            np.maximum.at(best,(np.arange(len(y))[:,None],ids),s)
        hit = np.mean(np.concatenate([(s == np.take_along_axis(best,ids,axis=1))[y] for ids in (ii,jj)]))
        print('linked_end_top1 %.4f, kept edges %d'%(hit,(chosen & (s>=t)).sum()))
        print(['distance','tangent',label][m], 'threshold %.8g microF1 %.4f exact_scene %.4f'%(t,*metrics(t)))
    return out

if __name__ == '__main__':
    f,y,*_ = data(0,400)
    model = make_pipeline(StandardScaler(),MLPClassifier((32,16),random_state=int(os.getenv('SEED',42)),
                            max_iter=60,tol=1e-4,batch_size=512))
    model.fit(f.reshape(-1,4),y.ravel())
    print('validation 100')
    ts = evaluate(data(10000,100),model)
    print('IID 200')
    evaluate(data(20000,200),model,ts)
    print('large gaps 200')
    evaluate(data(30000,200,True),model,ts)

from pathlib import Path
import numpy as np
import csv
rows=[]
for seed in [42,43,44]:
    for kind in ['results','neural']:
        name=kind+('' if seed==42 else str(seed))+'.txt'
        for line in Path(name).read_text().splitlines():
            if line.startswith(('validation','split 10000')): split='val'
            if line.startswith(('IID','split 20000')): split='IID'
            if line.startswith(('large','split 30000')): split='large'
            if line.startswith('linked'): top=float(line.split()[1].rstrip(','))
            if 'microF1' in line:
                t=line.split()
                rows.append([seed,split,t[0],top,float(t[4]),float(t[-1])])
assert len(rows)==45
with open('metrics.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['seed','split','model','top1','microF1','exact_scene'])
    w.writerows(rows)
for split in ('IID','large'):
    for model in ('distance','tangent','MLP','Transformer','CGT'):
        m=np.array([r[3:] for r in rows if r[1:3]==[split,model]])
        print(split,model,m.mean(0).round(4),m[:,1])

# Level-removal check for Experiment 4: does removing each file's own average (per parameter)
# change Catch22 / MiniRocket cross-validation TSS? Same folds, sampling, scaling and seeds as the notebook.
import os, sys, time, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from aeon.classification.feature_based import Catch22Classifier
from aeon.classification.convolution_based import MiniRocketClassifier
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'outputs')   # cache is created by SWAN-SF_all_regions_C_vs_M.ipynb
SEED=0
Xs=[];ms=[]
for p in range(1,5):
    d=np.load(f'{OUT}/cache/partition{p}_CM.npz',allow_pickle=True); Xs.append(d['X']); ms.append(pd.DataFrame(d['meta'].tolist(),columns=d['cols'].tolist()))
X=np.concatenate(Xs); meta=pd.concat(ms,ignore_index=True); meta['partition']=meta.partition.astype(int); y=meta.y.astype(int).to_numpy()
def undersample(idx, seed=SEED):
    rng=np.random.default_rng(seed); c,m=idx[y[idx]==0],idx[y[idx]==1]
    return np.sort(np.concatenate([rng.choice(c,size=min(len(c),len(m)),replace=False),m]))
def rescale(A,B):
    mu=np.nanmean(A.astype(np.float64),axis=(0,2),keepdims=True); sd=np.nanstd(A.astype(np.float64),axis=(0,2),keepdims=True)+1e-12
    f=lambda Z: np.nan_to_num((Z.astype(np.float64)-mu)/sd,nan=0.0); return f(A),f(B)
def tss(t,p): return p[t==1].mean()-p[t==0].mean()
def remove_level(Z): return Z - Z.mean(axis=2, keepdims=True)
def znorm(Z): return (Z - Z.mean(axis=2, keepdims=True))/(Z.std(axis=2, keepdims=True)+1e-8)
MODELS={'Catch22 (2k sample)':lambda: Catch22Classifier(random_state=SEED,n_jobs=-1),
        'MiniRocket (2k sample)':lambda: MiniRocketClassifier(random_state=SEED,n_jobs=-1)}
ARGS=sys.argv[1:]
res=[]
logf=open(os.path.join(OUT,'level_check_log.jsonl'),'a')
for name,mk in MODELS.items():
    if ARGS and name.split()[0]!=ARGS[0]: continue
    for v in [1,2,3,4]:
        if len(ARGS)>1 and v!=int(ARGS[1]): continue
        tp=[p for p in [1,2,3,4] if p!=v]
        tr=undersample(np.where(meta.partition.isin(tp))[0])
        rng=np.random.default_rng(SEED)
        tr=np.sort(np.concatenate([rng.choice(tr[y[tr]==c],min(1000,(y[tr]==c).sum()),replace=False) for c in (0,1)]))
        va=np.where(meta.partition==v)[0]
        Xtr,Xva=rescale(X[tr],X[va])
        for cond in ['original','level removed','z-normalized']:
            if len(ARGS)>2 and cond!=ARGS[2].replace('_',' '): continue
            A,B=(Xtr,Xva) if cond=='original' else ((remove_level(Xtr),remove_level(Xva)) if cond=='level removed' else (znorm(Xtr),znorm(Xva)))
            t=time.time(); m=mk().fit(A,y[tr]); pred=m.predict(B)
            r={'model':name,'fold':v,'condition':cond,'TSS':round(tss(y[va],pred),4),
               'recall':round(pred[y[va]==1].mean(),4),'far':round(pred[y[va]==0].mean(),4),'sec':round(time.time()-t)}
            res.append(r); print(json.dumps(r),file=logf,flush=True)
print('DONE',file=logf,flush=True)
if not ARGS:   # full run: save the tables
    df=pd.DataFrame(res); df.drop(columns='sec').to_csv(os.path.join(OUT,'level_check_by_fold.csv'),index=False)
    df.groupby(['model','condition'])[['TSS','recall','far']].mean().round(3).to_csv(os.path.join(OUT,'level_check_summary.csv'))

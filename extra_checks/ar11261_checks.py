import os, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
R=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'outputs')
# ---- Experiment 2: training vs test TSS for logistic regression feature sets (overfitting check)
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
feat=pd.read_csv(f'{R}/AR11261_window_features.csv', parse_dates=['start'])
rank=pd.read_csv(f'{R}/AR11261_feature_ranking.csv',index_col=0)
cm=feat[feat['group'].isin(['C','M'])].sort_values('start').reset_index(drop=True)
cm['y']=(cm['group']=='M').astype(int)
cut=cm['start'].iloc[int(len(cm)*0.6)]
train=cm[cm.start<cut]; test=cm[cm.start>=cut+pd.Timedelta(hours=12)]
order=[f for f in rank.index if f!='hours_since_start']
FEATURES=[c for c in order]
def tss(t,p): t=np.asarray(t);p=np.asarray(p); return p[t==1].mean()-p[t==0].mean()
print('Exp2 train/test sizes',len(train),len(test))
for nm,cols in [('All 120',FEATURES),('Top 3',order[:3]),('Top 5',order[:5])]:
    m=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=5000))
    m.fit(train[cols],train.y)
    print(f'Exp2 {nm}: train TSS {tss(train.y,m.predict(train[cols])):.2f}  test TSS {tss(test.y,m.predict(test[cols])):.2f}')
# ---- Experiment 3: imbalance and level checks
from sklearn.tree import DecisionTreeClassifier
from aeon.classification.convolution_based import MiniRocketClassifier
from aeon.classification.interval_based import DrCIFClassifier
from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier
d=np.load(f'{R}/AR11261_time_series.npz',allow_pickle=True); print('npz keys',d.files)
X=d['X']; y=d['y'].astype(int)
files=pd.read_csv(f'{R}/AR11261_time_series_files.csv',parse_dates=['start'])
order_t=files['start'].argsort().values
cut=files['start'].iloc[int(len(files)*0.6)]
tri=np.where(files['start']<cut)[0]; tei=np.where(files['start']>=cut+pd.Timedelta(hours=12))[0]
Xtr,Xte,ytr,yte=X[tri],X[tei],y[tri],y[tei]
print('Exp3 split',len(tri),len(tei),'C/M train',(ytr==0).sum(),(ytr==1).sum())
mu=Xtr.mean(axis=(0,2),keepdims=True); sd=Xtr.std(axis=(0,2),keepdims=True)
A=(Xtr-mu)/sd; B=(Xte-mu)/sd
rng=np.random.default_rng(0); c_idx,m_idx=np.where(ytr==0)[0],np.where(ytr==1)[0]
keep=np.sort(np.concatenate([rng.choice(c_idx,len(m_idx),replace=False),m_idx]))
def run(name,model,Atr,ytr_,Bte):
    model.fit(Atr,ytr_); p=model.predict(Bte); print(f'Exp3 {name}: recall {p[yte==1].mean():.2f} FAR {p[yte==0].mean():.2f} TSS {tss(yte,p):.2f}')
# reproduce originals
run('MiniRocket original',MiniRocketClassifier(class_weight='balanced',random_state=0),A,ytr,B)
run('DrCIF original',DrCIFClassifier(base_estimator=DecisionTreeClassifier(class_weight='balanced',criterion='entropy'),n_estimators=200,random_state=0),A,ytr,B)
run('kNN original (undersampled)',KNeighborsTimeSeriesClassifier(distance='dtw',n_neighbors=1),A[keep],ytr[keep],B)
# no imbalance treatment
run('DrCIF no class weights',DrCIFClassifier(base_estimator=DecisionTreeClassifier(criterion='entropy'),n_estimators=200,random_state=0),A,ytr,B)
run('kNN all training files (no undersampling)',KNeighborsTimeSeriesClassifier(distance='dtw',n_neighbors=1),A,ytr,B)
# level removed (each file's own average per parameter subtracted)
L=lambda Z: Z-Z.mean(axis=2,keepdims=True)
run('MiniRocket level removed',MiniRocketClassifier(class_weight='balanced',random_state=0),L(A),ytr,L(B))
run('DrCIF level removed',DrCIFClassifier(base_estimator=DecisionTreeClassifier(class_weight='balanced',criterion='entropy'),n_estimators=200,random_state=0),L(A),ytr,L(B))
run('kNN level removed',KNeighborsTimeSeriesClassifier(distance='dtw',n_neighbors=1),L(A)[keep],ytr[keep],L(B))

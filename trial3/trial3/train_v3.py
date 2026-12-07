"""Train V3 with optional reproducible 3-fold CV. CPU only is sufficient."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import train_test_split,StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
from model import NewsClassifier,counts
from preprocess import read_urls
from data_utils import clean,key,save_csv

CONFIGS=[(kind,c) for kind in ['nb_lr','nb_svm'] for c in [.01,.1,1.,10.]]
def fit(tr,y,kind,c):
    p=1+np.asarray(tr[y==1].sum(axis=0)).ravel()
    q=1+np.asarray(tr[y==0].sum(axis=0)).ravel()
    r=np.log((p/p.sum())/(q/q.sum()))
    clf=(LogisticRegression(C=c,solver='liblinear',max_iter=2000,random_state=42) if kind=='nb_lr' else LinearSVC(C=c,dual=True,max_iter=10000,random_state=42))
    clf.fit(tr.multiply(r),y)
    return clf.coef_[0]*r,float(clf.intercept_[0])

def export(path,w,b,texts):
    m=NewsClassifier();m.coef.copy_(torch.from_numpy(w));m.bias.fill_(b)
    torch.save(m.state_dict(),path)
    loaded=NewsClassifier();loaded.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    pred=[]
    for i in range(0,len(texts),32):pred+=loaded.predict(texts[i:i+32])
    expected=['NBC' if s>0 else 'FoxNews' for s in np.asarray(counts(texts)@w).ravel()+b]
    assert pred==expected,'Exported checkpoint predictions differ'
    return pred

def main():
    p=argparse.ArgumentParser();p.add_argument('--csv',required=True);p.add_argument('--output-dir',default='results_v3');p.add_argument('--cross-validate',action='store_true');p.add_argument('--refit-full',action='store_true')
    a=p.parse_args();out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    base=clean(read_urls(a.csv))
    train,val=train_test_split(base,test_size=.2,random_state=42,stratify=[r[2] for r in base])
    assert not ({key(r[1]) for r in train}&{key(r[1]) for r in val})
    save_csv(out/'train.csv',train);save_csv(out/'validation.csv',val)
    texts=[r[1] for r in train];vt=[r[1] for r in val]
    y=np.array([r[2]=='NBC' for r in train],dtype=int);yv=np.array([r[2]=='NBC' for r in val],dtype=int)
    x=counts(texts);v=counts(vt)
    print(f'Train: {len(train)}; validation: {len(val)}; new scraped rows: 0',flush=True)
    kind,c='nb_lr',.1;cv=[]
    if a.cross_validate:
        folds=list(StratifiedKFold(3,shuffle=True,random_state=17).split(x,y))
        for k,reg in CONFIGS:
            scores=[]
            for ti,vi in folds:
                w,b=fit(x[ti],y[ti],k,reg)
                scores.append(float(accuracy_score(y[vi],np.asarray(x[vi]@w).ravel()+b>0)))
            row=dict(method=k,C=reg,cv_mean=float(np.mean(scores)),folds=scores);cv.append(row);print(row,flush=True)
        best=max(cv,key=lambda r:r['cv_mean']);kind,c=best['method'],best['C']
    w,b=fit(x,y,kind,c)
    preds=export(out/'model.pt',w,b,vt)
    export(out/'validation_model.pt',w,b,vt)
    acc=float(accuracy_score([r[2] for r in val],preds))
    report=dict(method=kind,C=c,training_rows=len(train),validation_rows=len(val),validation_accuracy=acc,cv_results=cv,refit_full=a.refit_full,note='This validation set has been used in prior experiments; gains need confirmation on independent data. No new data collected.')
    if a.refit_full:
        alltext=[r[1] for r in base];ally=np.array([r[2]=='NBC' for r in base],dtype=int)
        fw,fb=fit(counts(alltext),ally,kind,c);export(out/'model.pt',fw,fb,vt)
        print('model.pt refitted on ALL data. Use validation_model.pt for local validation; model.pt is for submission only.',flush=True)
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    print(f'V3 validation accuracy: {acc:.2%}; method={kind}, C={c}\nSaved {out}/model.pt; export check passed.',flush=True)
if __name__=='__main__':main()

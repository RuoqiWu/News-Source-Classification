"""Tune on training-only folds; preserve validation model and full-data refit separately."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from model import NewsClassifier,counts
from preprocess import prepare_data

def fit(x,y,c,smoothing):
 p=smoothing+np.asarray(x[y==1].sum(axis=0)).ravel();q=smoothing+np.asarray(x[y==0].sum(axis=0)).ravel()
 r=np.log((p/p.sum())/(q/q.sum()))
 clf=LogisticRegression(C=c,solver='liblinear',max_iter=2000,random_state=42).fit(x.multiply(r),y)
 return clf.coef_[0]*r,float(clf.intercept_[0])
def export(path,params,texts):
 w,b=params;m=NewsClassifier();m.coef.copy_(torch.from_numpy(w));m.bias.fill_(b);torch.save(m.state_dict(),path)
 n=NewsClassifier();n.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
 expected=['NBC' if s>0 else 'FoxNews' for s in np.asarray(counts(texts)@w).ravel()+b]
 actual=[]
 for i in range(0,len(texts),32):actual+=n.predict(texts[i:i+32])
 assert actual==expected

def main():
 p=argparse.ArgumentParser();p.add_argument('--train-csv',required=True);p.add_argument('--validation-csv',required=True);p.add_argument('--output-dir',default='results_next');a=p.parse_args()
 out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
 texts,labels=prepare_data(a.train_csv);vt,vl=prepare_data(a.validation_csv)
 assert not(set(texts)&set(vt)), 'Train/validation overlap'
 assert set(labels)==set(vl)=={'FoxNews','NBC'}
 y=np.array([v=='NBC' for v in labels],int);yv=np.array([v=='NBC' for v in vl],int);x=counts(texts);v=counts(vt)
 folds=list(StratifiedKFold(3,shuffle=True,random_state=17).split(x,y));results=[]
 # Baseline first, so ties prefer fewer changes.
 configs=[(.1,1.)]+[(c,s) for s in [.1,1.,10.] for c in [.03,.1,.3] if (c,s)!=(.1,1.)]
 for c,s in configs:
  acc=[]
  for ti,vi in folds:
   w,b=fit(x[ti],y[ti],c,s);acc.append(float(accuracy_score(y[vi],np.asarray(x[vi]@w).ravel()+b>0)))
  row=dict(C=c,smoothing=s,cv_accuracy=float(np.mean(acc)));results.append(row);print(row,flush=True)
 best=max(results,key=lambda r:r['cv_accuracy']);baseline=fit(x,y,.1,1.);candidate=fit(x,y,best['C'],best['smoothing'])
 def score(params):w,b=params;return float(accuracy_score(yv,np.asarray(v@w).ravel()+b>0))
 ba,ca=score(baseline),score(candidate)
 print(f'Current augmented model: {ba:.2%}; CV-selected candidate: {ca:.2%}',flush=True)
 # Report both; no claim that reused validation is an independent final test.
 chosen=best if ca>ba else dict(C=.1,smoothing=1.)
 params=candidate if ca>ba else baseline
 export(out/'validation_model.pt',params,vt)
 fullx=counts(texts+vt);fully=np.concatenate([y,yv]);full=fit(fullx,fully,chosen['C'],chosen['smoothing'])
 export(out/'model.pt',full,vt)
 (out/'metrics.json').write_text(json.dumps(dict(cv=results,cv_selected=best,baseline_validation=ba,candidate_validation=ca,chosen=chosen,train_rows=len(texts),validation_rows=len(vt),full_training_rows=len(texts)+len(vt),note='model.pt uses ALL train+validation data. Do not evaluate it on old validation as held-out. validation_model.pt excludes validation. Model selection reused old validation. Leaderboard improvement unknown.'),indent=2))
 print(f'Saved full-data submission model.pt ({len(texts)+len(vt)} rows). Use validation_model.pt only for held-out evaluation.',flush=True)
if __name__=='__main__':main()

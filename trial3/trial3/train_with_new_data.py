"""Fixed original validation, fixed V3 model, compare adding scraped training rows."""
import argparse,json,hashlib,csv
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import accuracy_score
from preprocess import read_urls
from data_utils import clean,key,save_csv
from model import counts
from train_v3 import fit,export

def main():
 p=argparse.ArgumentParser();p.add_argument('--csv',required=True);p.add_argument('--extra-csv',required=True);p.add_argument('--output-dir',default='results_added');a=p.parse_args()
 out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
 base=clean(read_urls(a.csv));train,val=train_test_split(base,test_size=.2,random_state=42,stratify=[r[2] for r in base])
 existing={key(r[1]) for r in base};extra=[r for r in clean(read_urls(a.extra_csv)) if key(r[1]) not in existing]
 # Conservative lexical near-duplicate screen against all base rows.
 before=len(extra)
 if extra:
  vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=1,max_features=150000)
  bx=vec.fit_transform([r[1] for r in base]);ex=vec.transform([r[1] for r in extra])
  dist,_=NearestNeighbors(n_neighbors=1,metric='cosine',algorithm='brute').fit(bx).kneighbors(ex)
  extra=[r for r,d in zip(extra,dist[:,0]) if d>.1]
 groups={s:[r for r in extra if r[2]==s] for s in ['FoxNews','NBC']};n=min(map(len,groups.values()))
 if n==0:raise ValueError('Need new usable links from BOTH sources. Inspect collection_log.json; no new model created.')
 rng=np.random.RandomState(42);extra=[]
 for group in groups.values():
  ix=rng.permutation(len(group))[:n];extra.extend(group[i] for i in ix)
 print(f'Extra rows kept: {len(extra)} ({n} per source); near-duplicate exclusions: {before-sum(map(len,groups.values()))}',flush=True)
 save_csv(out/'validation.csv',val);save_csv(out/'extra_used.csv',extra);save_csv(out/'train.csv',train+extra)
 vt=[r[1] for r in val];yv=np.array([r[2]=='NBC' for r in val],dtype=int);v=counts(vt);results=[]
 for name,rows in [('original',train),('augmented',train+extra)]:
  y=np.array([r[2]=='NBC' for r in rows],dtype=int);w,b=fit(counts([r[1] for r in rows]),y,'nb_lr',.1)
  pred=export(out/(name+'_model.pt'),w,b,vt)
  acc=float(accuracy_score([r[2] for r in val],pred));results.append(dict(experiment=name,train_rows=len(rows),validation_accuracy=acc));print(f'{name}: {acc:.2%}',flush=True)
 # Only choose between these two on validation; preserve both for reproducibility.
 best=max(results,key=lambda r:r['validation_accuracy'])
 (out/'model.pt').write_bytes((out/(best['experiment']+'_model.pt')).read_bytes())
 (out/'metrics.json').write_text(json.dumps(dict(experiments=results,selected=best['experiment'],extra_rows=len(extra),validation_fingerprint=hashlib.sha256('\n'.join(vt).encode()).hexdigest(),note='Previously reused validation set; selecting a model here is not unbiased final testing. Lexical near-duplicate filtering is heuristic, not a guarantee.'),indent=2))
 with open(out/'comparison.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
 print(f'Saved selected {best["experiment"]} checkpoint as {out}/model.pt',flush=True)
if __name__=='__main__':main()

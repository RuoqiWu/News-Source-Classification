import sys, json, csv, hashlib, importlib.util, time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import accuracy_score
ROOT=Path.cwd(); OUT=ROOT/'tmp/report-audit'; OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'trial3/trial3'))
from preprocess import read_urls, prepare_data, parse_url
from data_utils import clean,key
from model import NewsClassifier,counts
from train_v3 import fit as fit3
spec=importlib.util.spec_from_file_location('tuned_training',ROOT/'trial4/trial4/train_next.py'); tuned=importlib.util.module_from_spec(spec);spec.loader.exec_module(tuned)
torch.set_num_threads(3)
report={'environment':{'numpy':np.__version__,'torch':torch.__version__},'failures':[]}
def save(): (OUT/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
def check(name,condition):
 report.setdefault('checks',{})[name]=bool(condition)
 if not condition: report['failures'].append(name)
def stats(rows):return {'rows':len(rows),'classes':dict(Counter(r[2] for r in rows))}
base_raw=read_urls(ROOT/'trial3/trial3/url_train.csv');base=clean(base_raw)
original_train,val=train_test_split(base,test_size=.2,random_state=42,stratify=[r[2] for r in base])
collected=read_urls(ROOT/'trial3/trial3/collected/url_new.csv')
existing={key(r[1]) for r in base}; extra=[r for r in clean(collected) if key(r[1]) not in existing]
before=len(extra)
vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=1,max_features=150000)
bx=vec.fit_transform([r[1] for r in base]);ex=vec.transform([r[1] for r in extra])
dist,_=NearestNeighbors(n_neighbors=1,metric='cosine',algorithm='brute').fit(bx).kneighbors(ex)
extra=[r for r,d in zip(extra,dist[:,0]) if d>.1]
after_screen=len(extra); groups={s:[r for r in extra if r[2]==s] for s in ['FoxNews','NBC']}; n=min(map(len,groups.values()));rng=np.random.RandomState(42);extra=[]
for group in groups.values():extra.extend(group[i] for i in rng.permutation(len(group))[:n])
train=original_train+extra;full=clean([r[0] for r in base+extra])
report['data']={'raw_course_rows':len(base_raw),'clean_course':stats(base),'collected':stats(clean(collected)),'new_before_similarity_screen':before,'after_similarity_screen':after_screen,'extra_used':stats(extra),'train_original':stats(original_train),'train_augmented':stats(train),'validation':stats(val),'full_refit':stats(full)}
for filename,rows in [('train.csv',train),('validation.csv',val),('extra_used.csv',extra)]:check('recreated_'+filename,read_urls(ROOT/'trial3/trial3/results_added'/filename)==[r[0] for r in rows])
check('no_train_validation_exact_overlap',not ({key(r[1]) for r in train}&{key(r[1]) for r in val}))
vt=[r[1] for r in val];vl=[r[2] for r in val];labels=np.array([r[2]=='NBC' for r in train],int)
fp=hashlib.sha256('\n'.join(vt).encode()).hexdigest(); saved3=json.loads((ROOT/'trial3/trial3/results_added/metrics.json').read_text());saved4=json.loads((ROOT/'trial4/trial4/results_next/metrics.json').read_text())
check('validation_fingerprint',fp==saved3['validation_fingerprint']);report['validation_fingerprint']=fp
print('DATA',json.dumps(report['data']),flush=True);save()
report['checkpoint_validation']=[];allpred={}
for name,path,expected in [('original','trial3/trial3/results_added/original_model.pt',755),('augmented','trial3/trial3/results_added/augmented_model.pt',756),('tuned','trial4/trial4/results_next/validation_model.pt',765)]:
 m=NewsClassifier();m.load_state_dict(torch.load(ROOT/path,map_location='cpu',weights_only=True),strict=True)
 pred=m.predict(vt);correct=sum(a==b for a,b in zip(pred,vl)); acc=correct/len(vl);allpred[name]=pred
 row={'model':name,'correct':correct,'n':len(vl),'accuracy':acc,'checkpoint_sha256':hashlib.sha256((ROOT/path).read_bytes()).hexdigest()};report['checkpoint_validation'].append(row);check('saved_'+name+'_accuracy',correct==expected);print('CHECKPOINT',json.dumps(row),flush=True)
with (OUT/'validation_predictions.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.writer(f);w.writerow(['url','truth','original','augmented','tuned']);w.writerows([r[0],r[2],allpred['original'][i],allpred['augmented'][i],allpred['tuned'][i]] for i,r in enumerate(val))
save()
x=counts([r[1] for r in train]);v=counts(vt)
report['refit_validation']=[]
for name,rows in [('original',original_train),('augmented',train)]:
 xx=counts([r[1] for r in rows]);yy=np.array([r[2]=='NBC' for r in rows],int);w,b=fit3(xx,yy,'nb_lr',.1);pred=['NBC' if s>0 else 'FoxNews' for s in np.asarray(v@w).ravel()+b]
 check('retrained_'+name+'_predictions_equal_saved',pred==allpred[name]);report['refit_validation'].append({'model':name,'correct':sum(a==b for a,b in zip(pred,vl))})
print('REFIT',json.dumps(report['refit_validation']),flush=True);save()
report['cv']=[];folds=list(StratifiedKFold(3,shuffle=True,random_state=17).split(x,labels))
for saved in saved4['cv']:
 acc=[]
 for ti,vi in folds:
  w,b=tuned.fit(x[ti],labels[ti],saved['C'],saved['smoothing']);acc.append(float(accuracy_score(labels[vi],np.asarray(x[vi]@w).ravel()+b>0)))
 mean=float(np.mean(acc)); row={'C':saved['C'],'smoothing':saved['smoothing'],'folds':acc,'recomputed_mean':mean,'recorded_mean':saved['cv_accuracy'],'difference':mean-saved['cv_accuracy']};report['cv'].append(row);check('cv_'+str(saved['C'])+'_'+str(saved['smoothing']),abs(mean-saved['cv_accuracy'])<1e-12);print('CV',json.dumps(row),flush=True);save()
w,b=tuned.fit(x,labels,.1,10.);pred=['NBC' if s>0 else 'FoxNews' for s in np.asarray(v@w).ravel()+b];check('retrained_tuned_predictions_equal_saved',pred==allpred['tuned']);save()
spec=importlib.util.spec_from_file_location('bert_audit',ROOT/'news_bert_full/news_bert_full/model.py');bert=importlib.util.module_from_spec(spec);spec.loader.exec_module(bert)
bm=bert.get_model();bm.load_state_dict(torch.load(ROOT/'model.pt',map_location='cpu',weights_only=True),strict=True);bm.eval();start=time.perf_counter();bp=[]
for i in range(0,len(vt),32):bp+=bm.predict(vt[i:i+32])
elapsed=time.perf_counter()-start; recorded=json.loads((ROOT/'news_bert_full/news_bert_full/checks.json').read_text());bh=hashlib.sha256((ROOT/'model.pt').read_bytes()).hexdigest();check('bert_checkpoint_hash',bh==recorded['sha256']['model.pt']);check('bert_prediction_contract',len(bp)==len(vt) and set(bp)<= {'FoxNews','NBC'})
report['bert']={'parameters':sum(p.numel() for p in bm.parameters()),'checkpoint_sha256':bh,'examples':len(bp),'new_cpu_timing_seconds':elapsed,'note':'Compatibility/timing only; these examples were in full-refit training. No held-out BERT accuracy calculated. Training history and leaderboard not independently reproduced.'}
report['training_log']=json.loads((ROOT/'news_bert_full/news_bert_full/training.json').read_text())
print('BERT',json.dumps(report['bert']),flush=True);save();print('FAILURES',report['failures'],flush=True)

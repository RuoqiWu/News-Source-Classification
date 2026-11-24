import sys,re,numpy as np,pandas as pd,torch,importlib.util
U='/mnt/user-data/uploads/Final'
def load(dr,mp,name):
    s=importlib.util.spec_from_file_location(name,dr+'/model.py'); mod=importlib.util.module_from_spec(s); s.loader.exec_module(mod)
    o=mod.get_model() if hasattr(mod,'get_model') else mod.NewsClassifier(); sd=torch.load(mp,map_location='cpu'); t=o.state_dict()
    o.load_state_dict({k:v for k,v in sd.items() if k in t and t[k].shape==v.shape},strict=False); o.eval(); return o
B=U+'/News Source Classification/Proj B Template/tested baseline'
models={'baseline':load(B,B+'/model.pt','b'),'v3':load(U+'/news_submission_v3',U+'/news_submission_v3/model.pt','v3'),
        'v7':load('sub','sub/model_v7.pt','v7'),'v8':load('sub','m8_eval.pt','v8'),'v8slug':load('sub','m8_slug.pt','v8s')}
e=pd.read_csv('holdout_pub.csv'); y=e.label.values
print('nbc with id:',e[e.label==1].path.str.contains(r'(rcna|ncna|-n)\d+$').mean())
def fmt(p,k):
    segs=[g for g in p.split('/') if g]; last=segs[-1]; noid=re.sub(r'-(rcna|ncna|n)\d+$','',last)
    return {'full':p,'noID':'/'+'/'.join(segs[:-1]+[noid]),'slug':'/'+noid}[k]
for k in ['full','noID','slug']:
    X=[fmt(p,k) for p in e.path]; row=[]
    for n,m in models.items():
        Xi=X if n!='baseline' else [x.rstrip('/').split('/')[-1].replace('-',' ') for x in X]
        p=np.concatenate([np.array(m.predict(Xi[i:i+32])) for i in range(0,len(Xi),32)])
        acc=(p==y).mean() if n!='baseline' else max((p==y).mean(),1-(p==y).mean())
        row.append(f'{n}={acc:.3f}(nbc%={p.mean():.2f})')
    print(k,' '.join(row))

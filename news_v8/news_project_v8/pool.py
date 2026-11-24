import pandas as pd,re,numpy as np
d=pd.read_csv('/mnt/user-data/uploads/Final/cis5190_public_urls.tsv',sep='\t',header=None,names=['lab','src','path'],quoting=3,dtype=str).dropna()
d['path']=d.path.str.lower().str.split('?').str[0].str.replace(r'\.print$','',regex=True).str.rstrip('/')
d=d[(d.path.str.count('/')>=1)&(d.path.str.len()>3)&~d.path.str.contains('&quot|/video/|/category/|/tag/|/person/')]
d['label']=(d.lab=='N').astype(int); d=d.drop_duplicates('path')
v7=pd.read_csv('sub/train_links_v7.csv'); known=set(v7.path)
new=d[~d.path.isin(known)]
print('pool',len(d),'new vs v7',len(new),new.label.value_counts().to_dict())
H=pd.concat([new[new.label==k].sample(3000,random_state=1) for k in (0,1)])
H[['path','label','src']].to_csv('holdout_pub.csv',index=False)
rest=new[~new.path.isin(set(H.path))]; rest[['path','label']].to_csv('pub_rest.csv',index=False)
print('holdout src',H.src.value_counts().head(6).to_dict())

import sys,json,time,random
from pathlib import Path
import numpy as np,torch
from torch import nn
from sklearn.model_selection import train_test_split
from model import NewsClassifier

from preprocess import read_urls
from data_utils import clean
random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.set_num_threads(3)
base=clean(read_urls('output/news_expanded_release/data/url_train.csv'));train=clean([r[0] for r in base]+read_urls('output/news_expanded_release/data/previous_extra.csv'))
texts=[r[1] for r in train];y=torch.tensor([r[2]=='NBC' for r in train],dtype=torch.long);print('Full training rows:',len(train),flush=True)
m=NewsClassifier();b=Path('output/news_research_dec6/small_assets/vocab.txt').read_bytes();m.vocab_bytes[:len(b)]=torch.tensor(list(b),dtype=torch.uint8);m.vocab_size_bytes.fill_(len(b))
d=torch.load('output/news_research_dec6/small_assets/pytorch_model.bin',map_location='cpu',weights_only=True);d={k:v for k,v in d.items() if k in m.state_dict()};res=m.load_state_dict(d,strict=False);assert set(res.missing_keys)=={'classifier.weight','classifier.bias','vocab_bytes','vocab_size_bytes'},res
x=m.encode(texts);opt=torch.optim.AdamW(m.parameters(),lr=3e-5,weight_decay=.01);criterion=nn.CrossEntropyLoss();best=0;history=[];out=Path('output/news_bert_full');out.mkdir(exist_ok=True)
for ep in range(1,4):
 start=time.perf_counter();m.train();total=0;correct=0
 for ix in torch.randperm(len(y)).split(32):
  logits=m(x[ix]);loss=criterion(logits,y[ix]);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();total+=loss.item()*len(ix);correct+=(logits.argmax(-1)==y[ix]).sum().item()
 row=dict(epoch=ep,train_loss=total/len(y),train_accuracy=correct/len(y),seconds=time.perf_counter()-start);history.append(row);print(row,flush=True)
 (out/'training.json').write_text(json.dumps(dict(rows=len(train),epochs=3,lr=3e-5,seed=42,history=history,note='Full-data refit. Old validation rows are training data; no held-out accuracy claimed.'),indent=2))
m.eval();torch.save(m.state_dict(),out/'model.pt')
n=NewsClassifier();n.load_state_dict(torch.load(out/'model.pt',map_location='cpu',weights_only=True),strict=True);n.eval()
assert n.predict(texts[:32])==m.predict(texts[:32])
print('Saved full-data checkpoint; strict reload and prediction parity passed.',flush=True)

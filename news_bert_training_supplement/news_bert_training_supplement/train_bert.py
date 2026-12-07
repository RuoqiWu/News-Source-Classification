import sys,json,time,random
from pathlib import Path
import numpy as np,torch
from torch import nn
from model import NewsClassifier

from preprocess import read_urls
from data_utils import clean
import argparse

def main():
 root=Path(__file__).resolve().parent
 p=argparse.ArgumentParser(description='Full-data BERT-small fine-tuning; reproduces the 84.70% submission training procedure.')
 p.add_argument('--csv',type=Path,default=root/'data/url_train.csv')
 p.add_argument('--extra-csv',type=Path,default=root/'data/extra_used.csv')
 p.add_argument('--assets',type=Path,default=root/'assets')
 p.add_argument('--output-dir',type=Path,default=root/'results_retrained')
 p.add_argument('--epochs',type=int,default=3)
 p.add_argument('--lr',type=float,default=3e-5)
 p.add_argument('--seed',type=int,default=42)
 p.add_argument('--threads',type=int,default=3)
 p.add_argument('--check-only',action='store_true')
 a=p.parse_args()
 if a.epochs<1 or a.threads<1 or a.lr<=0:p.error('epochs, threads and lr must be positive')
 if not (a.assets/'pytorch_model.bin').exists():p.error('Run python download_pretrained.py first, or provide --assets PATH')
 if not a.check_only and (a.output_dir/'model.pt').exists():p.error('Output model.pt already exists; choose another --output-dir to preserve it')
 random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.set_num_threads(a.threads)
 base=clean(read_urls(a.csv));train=clean([r[0] for r in base]+read_urls(a.extra_csv))
 texts=[r[1] for r in train];y=torch.tensor([r[2]=='NBC' for r in train],dtype=torch.long);print('Full training rows:',len(train),flush=True)
 m=NewsClassifier();b=(a.assets/'vocab.txt').read_bytes();m.vocab_bytes[:len(b)]=torch.tensor(list(b),dtype=torch.uint8);m.vocab_size_bytes.fill_(len(b))
 d=torch.load(a.assets/'pytorch_model.bin',map_location='cpu',weights_only=True);d={k:v for k,v in d.items() if k in m.state_dict()};res=m.load_state_dict(d,strict=False);assert set(res.missing_keys)=={'classifier.weight','classifier.bias','vocab_bytes','vocab_size_bytes'},res
 x=m.encode(texts)
 if a.check_only:
  m.eval()
  with torch.no_grad(): assert m(x[:2]).shape==(2,2)
  print('Data, pretrained weights, model dimensions and forward pass checked. No training performed.');return
 opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=.01);criterion=nn.CrossEntropyLoss();best=0;history=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
 for ep in range(1,a.epochs+1):
  start=time.perf_counter();m.train();total=0;correct=0
  for ix in torch.randperm(len(y)).split(32):
   logits=m(x[ix]);loss=criterion(logits,y[ix]);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();total+=loss.item()*len(ix);correct+=(logits.argmax(-1)==y[ix]).sum().item()
  row=dict(epoch=ep,train_loss=total/len(y),train_accuracy=correct/len(y),seconds=time.perf_counter()-start);history.append(row);print(row,flush=True)
  (out/'training.json').write_text(json.dumps(dict(rows=len(train),epochs=a.epochs,lr=a.lr,seed=a.seed,history=history,note='Full-data refit. Old validation rows are training data; no held-out accuracy claimed.'),indent=2))
 m.eval();torch.save(m.state_dict(),out/'model.pt')
 n=NewsClassifier();n.load_state_dict(torch.load(out/'model.pt',map_location='cpu',weights_only=True),strict=True);n.eval()
 assert n.predict(texts[:32])==m.predict(texts[:32])
 print('Saved full-data checkpoint; strict reload and prediction parity passed.',flush=True)

if __name__=="__main__": main()

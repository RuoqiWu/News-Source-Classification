"""Compact BERT text classifier. Pure PyTorch inference; WordPiece vocabulary
is embedded in a tensor buffer. Pretraining source: prajjwal1/bert-small (MIT).
"""
import math,unicodedata
import torch
from torch import nn
import torch.nn.functional as F
H=512
class Embeddings(nn.Module):
 def __init__(self):
  super().__init__();self.word_embeddings=nn.Embedding(30522,H,padding_idx=0);self.position_embeddings=nn.Embedding(512,H);self.token_type_embeddings=nn.Embedding(2,H);self.LayerNorm=nn.LayerNorm(H,eps=1e-12);self.dropout=nn.Dropout(.1)
 def forward(self,ids):
  pos=torch.arange(ids.shape[1],device=ids.device)[None,:]
  return self.dropout(self.LayerNorm(self.word_embeddings(ids)+self.position_embeddings(pos)+self.token_type_embeddings(torch.zeros_like(ids))))
class SelfAttention(nn.Module):
 def __init__(self):
  super().__init__();self.query=nn.Linear(H,H);self.key=nn.Linear(H,H);self.value=nn.Linear(H,H);self.dropout=nn.Dropout(.1)
 def forward(self,x,mask):
  def reshape(t):return t.reshape(t.shape[0],t.shape[1],8,64).transpose(1,2)
  q,k,v=reshape(self.query(x)),reshape(self.key(x)),reshape(self.value(x))
  scores=(q@k.transpose(-1,-2))/8.;scores=scores.masked_fill(~mask[:,None,None,:],-10000.)
  return (self.dropout(scores.softmax(-1))@v).transpose(1,2).contiguous().reshape(x.shape)
class Output(nn.Module):
 def __init__(self,dim):
  super().__init__();self.dense=nn.Linear(dim,H);self.LayerNorm=nn.LayerNorm(H,eps=1e-12);self.dropout=nn.Dropout(.1)
 def forward(self,x,residual):return self.LayerNorm(self.dropout(self.dense(x))+residual)
class Attention(nn.Module):
 def __init__(self):
  super().__init__();self.self=SelfAttention();self.output=Output(H)
 def forward(self,x,mask):return self.output(self.self(x,mask),x)
class Intermediate(nn.Module):
 def __init__(self):super().__init__();self.dense=nn.Linear(H,2048)
 def forward(self,x):return F.gelu(self.dense(x))
class Layer(nn.Module):
 def __init__(self):super().__init__();self.attention=Attention();self.intermediate=Intermediate();self.output=Output(2048)
 def forward(self,x,mask):
  x=self.attention(x,mask);return self.output(self.intermediate(x),x)
class Encoder(nn.Module):
 def __init__(self):super().__init__();self.layer=nn.ModuleList([Layer() for _ in range(4)])
 def forward(self,x,mask):
  for layer in self.layer:x=layer(x,mask)
  return x
class Pooler(nn.Module):
 def __init__(self):super().__init__();self.dense=nn.Linear(H,H)
 def forward(self,x):return torch.tanh(self.dense(x[:,0]))
class Bert(nn.Module):
 def __init__(self):super().__init__();self.embeddings=Embeddings();self.encoder=Encoder();self.pooler=Pooler()
 def forward(self,ids):return self.pooler(self.encoder(self.embeddings(ids),ids!=0))
class NewsClassifier(nn.Module):
 def __init__(self):
  super().__init__();self.bert=Bert();self.dropout=nn.Dropout(.1);self.classifier=nn.Linear(H,2)
  self.register_buffer('vocab_bytes',torch.zeros(240000,dtype=torch.uint8));self.register_buffer('vocab_size_bytes',torch.zeros(1,dtype=torch.long));self._vocab=None
 def vocab(self):
  if self._vocab is None:
   n=int(self.vocab_size_bytes.item())
   if n==0:raise RuntimeError('Load the matching model.pt before prediction')
   self._vocab={w:i for i,w in enumerate(bytes(self.vocab_bytes[:n].cpu().tolist()).decode().splitlines())}
  return self._vocab
 def tokenize(self,text):
  vocab=self.vocab();clean=[]
  for c in str(text).lower():
   if c in '\t\r\n' or c.isspace():clean.append(' ')
   elif unicodedata.category(c).startswith('C'):continue
   elif unicodedata.category(c).startswith('P') or (33<=ord(c)<=47 or 58<=ord(c)<=64 or 91<=ord(c)<=96 or 123<=ord(c)<=126):clean.extend([' ',c,' '])
   else:clean.append(c)
  s=''.join(c for c in unicodedata.normalize('NFD',''.join(clean)) if unicodedata.category(c)!='Mn')
  pieces=[]
  for word in s.split():
   if len(word)>100:pieces.append(100);continue
   start=0;sub=[]
   while start<len(word):
    end=len(word);found=None
    while end>start:
     part=word[start:end];part=('##'+part) if start else part
     if part in vocab:found=vocab[part];break
     end-=1
    if found is None:sub=[100];break
    sub.append(found);start=end
   pieces.extend(sub)
  return [101]+pieces[:62]+[102]
 def encode(self,texts):
  rows=[self.tokenize(t) for t in texts];n=max(map(len,rows),default=2)
  return torch.tensor([r+[0]*(n-len(r)) for r in rows],dtype=torch.long)
 def forward(self,ids):return self.classifier(self.dropout(self.bert(ids)))
 @torch.no_grad()
 def predict(self,texts):
  texts=list(texts)
  if not texts:return []
  self.eval();ids=self.encode(texts).to(next(self.parameters()).device)
  return ['NBC' if n else 'FoxNews' for n in self(ids).argmax(-1).cpu().tolist()]
def get_model():return NewsClassifier()

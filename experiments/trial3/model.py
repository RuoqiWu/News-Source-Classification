"""Binary word/character features with NB-weighted logistic regression.
The fitted NB ratios are folded into the exported linear coefficients.
"""
import numpy as np
import torch
from torch import nn
from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer
N=2**19

def counts(texts):
    texts=list(texts)
    common=dict(n_features=N,alternate_sign=False,norm=None,binary=True,dtype=np.float64)
    word=HashingVectorizer(ngram_range=(1,3),**common).transform(texts)
    char=HashingVectorizer(analyzer='char_wb',ngram_range=(2,5),**common).transform(texts)
    return hstack([word,char],format='csr')

class NewsClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('coef',torch.zeros(2*N,dtype=torch.float64))
        self.register_buffer('bias',torch.zeros(1,dtype=torch.float64))
    @torch.no_grad()
    def predict(self,texts):
        texts=list(texts)
        if not texts:return []
        scores=np.asarray(counts(texts)@self.coef.cpu().numpy()).ravel()+self.bias.item()
        return ['NBC' if s>0 else 'FoxNews' for s in scores]

def get_model():return NewsClassifier()

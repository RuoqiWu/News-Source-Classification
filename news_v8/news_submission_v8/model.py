"""CIS 5190 Project B - Fox News vs NBC News link classifier.

Two linear text models (TF-IDF LR and NB-weighted LR) over hashed word/char
n-grams of the link slug plus section tokens, averaged, plus an NBC article-ID
rule. All learned parameters are tensors in model.pt (fixed shapes).
Output: 0 = FoxNews, 1 = NBC.
"""
import os
import re
from typing import Iterable, List

import numpy as np
import torch
from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize
from torch import nn

W_DIM, C_DIM, S_DIM = 2 ** 20, 2 ** 20, 2 ** 12
N_FEATURES = W_DIM + C_DIM + S_DIM

# NBC article IDs such as -rcna123456, -ncna1234567, -n123456 (Fox links never carry them)
ID_RE = re.compile(r"(?:[-_](?:rcna|ncna|ncrd|rcrd|ncpn|flna|wbna|n|na)\d{4,}[a-z0-9]*|^(?:rcna|ncna)\d{4,})$")

_W = HashingVectorizer(analyzer="word", ngram_range=(1, 2), n_features=W_DIM, alternate_sign=False,
                       norm=None, token_pattern=r"(?u)\b\w+\b")
_C = HashingVectorizer(analyzer="char_wb", ngram_range=(2, 5), n_features=C_DIM, alternate_sign=False, norm=None)
_S = HashingVectorizer(analyzer="word", ngram_range=(1, 1), n_features=S_DIM, alternate_sign=False,
                       norm=None, token_pattern=r"\S+")


def split_link(x):
    """-> (section list, slug without article id, has_nbc_id)"""
    s = str(x if x is not None else "").strip().lower()
    s = re.sub(r"^(?:https?:)?//[^/]+", "", s)
    s = re.sub(r"^(?:www\.)?(?:foxnews|nbcnews)\.com", "", s)
    s = s.split("?")[0].split("#")[0]
    s = re.sub(r"\.(?:print|html?|amp)$", "", s)
    segs = [g for g in s.split("/") if g.strip()]
    if not segs:
        return [], "", False
    last = segs[-1]
    has_id = bool(ID_RE.search(last))
    slug = ID_RE.sub("", last)
    if slug.isdigit():
        slug = ""
    return segs[:-1], slug, has_id


def to_text(values, use_sections=True):
    words, sects, ids = [], [], []
    for v in values:
        sec, slug, has_id = split_link(v)
        w = re.sub(r"[^a-z0-9]+", " ", slug).strip()
        words.append(re.sub(r"\d+", "0", w))
        sects.append(" ".join("S_" + re.sub(r"[^a-z0-9]+", "_", g) for g in sec) if use_sections else "")
        ids.append(has_id)
    return words, sects, np.array(ids, dtype=bool)


def count_matrix(words, sects):
    return hstack([_W.transform(words), _C.transform(words), _S.transform(sects)], format="csr")


def weighted(m, scale):
    m = m.copy().astype(np.float64)
    m.data = 1.0 + np.log(m.data)
    return normalize(m.multiply(scale).tocsr())


class Model(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        for k in ("a", "b"):
            self.register_buffer(f"scale_{k}", torch.zeros(N_FEATURES, dtype=torch.float32))
            self.register_buffer(f"coef_{k}", torch.zeros(N_FEATURES, dtype=torch.float32))
        # [bias_a, bias_b, std_a, std_b, id_bonus]
        self.register_buffer("meta", torch.tensor([0.0, 0.0, 1.0, 1.0, 20.0], dtype=torch.float64))

    def _ensure_loaded(self):
        if float(self.coef_a.abs().sum()) == 0.0:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pt")
            if os.path.exists(path):
                sd = torch.load(path, map_location="cpu")
                if isinstance(sd, dict) and "state_dict" in sd:
                    sd = sd["state_dict"]
                self.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False)

    def decision_function(self, batch: Iterable) -> np.ndarray:
        self._ensure_loaded()
        values = list(batch)
        if not values:
            return np.zeros(0)
        words, sects, has_id = to_text(values)
        m = count_matrix(words, sects)
        meta = self.meta.double().numpy()
        total = np.zeros(len(values))
        for i, k in enumerate(("a", "b")):
            scale = getattr(self, f"scale_{k}").double().numpy()
            coef = getattr(self, f"coef_{k}").double().numpy()
            s = weighted(m, scale) @ coef + meta[i]
            total += np.asarray(s).ravel() / meta[2 + i]
        return total + meta[4] * has_id

    @torch.no_grad()
    def predict(self, batch) -> List[int]:
        return (self.decision_function(batch) > 0).astype(int).tolist()

    def forward(self, batch):
        s = torch.tensor(self.decision_function(batch), dtype=torch.float32)
        return torch.stack([-s, s], dim=-1)


NewsClassifier = Model


def get_model():
    return Model()

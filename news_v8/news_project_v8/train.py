"""Train the submission model.

usage: python train.py            (uses train_links.csv)
   or: python train.py --data train_links.csv [--data more.csv ...] --out model.pt
Each CSV needs a 'url' column with full links (label read from the website name),
or columns 'path' + 'label' (0 = Fox, 1 = NBC).
"""
import argparse
import numpy as np
import pandas as pd
import torch
from urllib.parse import urlsplit
from sklearn.linear_model import LogisticRegression

from model import Model, to_text, count_matrix, weighted, N_FEATURES


def load(paths):
    frames = []
    for p in paths:
        d = pd.read_csv(p)
        if "path" in d.columns and "label" in d.columns:
            frames.append(d[["path", "label"]])
            continue
        rows = []
        for u in d["url"].astype(str):
            host = (urlsplit(u).hostname or "").lower()
            lab = 0 if "foxnews" in host else 1 if "nbcnews" in host else None
            if lab is not None:
                rows.append((urlsplit(u).path.lower().rstrip("/"), lab))
        frames.append(pd.DataFrame(rows, columns=["path", "label"]))
    d = pd.concat(frames).dropna()
    d["path"] = d.path.astype(str).str.lower().str.rstrip("/")
    d = d[d.path.str.len() > 1].drop_duplicates("path")
    return d


def fit(d, C_tfidf=20.0, C_nb=10.0):
    paths = list(d.path)
    y = d.label.astype(int).values
    # augmentation: every link with and without its section path
    w1, s1, _ = to_text(paths, True)
    w2, s2, _ = to_text(paths, False)
    M = count_matrix(w1 + w2, s1 + s2)
    y = np.concatenate([y, y])
    sw = np.where(y == 1, len(y) / (2 * (y == 1).sum()), len(y) / (2 * (y == 0).sum()))
    B = (M > 0).astype(np.float64)
    df = np.asarray(B.sum(0)).ravel()
    idf = np.log((1 + M.shape[0]) / (1 + df)) + 1
    p = np.asarray(B[y == 1].multiply(sw[y == 1][:, None]).sum(0)).ravel() + 1
    q = np.asarray(B[y == 0].multiply(sw[y == 0][:, None]).sum(0)).ravel() + 1
    nb = np.abs(np.log((p / p.sum()) / (q / q.sum())))
    model = Model()
    meta = [0.0, 0.0, 1.0, 1.0, 20.0]
    for i, (k, scale, C) in enumerate([("a", idf, C_tfidf), ("b", nb, C_nb)]):
        X = weighted(M, scale)
        clf = LogisticRegression(C=C, max_iter=5000, solver="liblinear").fit(X, y, sample_weight=sw)
        getattr(model, f"scale_{k}").copy_(torch.tensor(scale, dtype=torch.float32))
        getattr(model, f"coef_{k}").copy_(torch.tensor(clf.coef_.ravel(), dtype=torch.float32))
        meta[i] = float(clf.intercept_[0])
        meta[2 + i] = float(np.std(clf.decision_function(X)))
        print(f"model {k}: train acc {clf.score(X, y):.4f}")
    model.meta.copy_(torch.tensor(meta, dtype=torch.float64))
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="append", default=None)
    ap.add_argument("--out", default="model.pt")
    a = ap.parse_args()
    a.data = a.data or ["train_links.csv"]  # default when run with no arguments
    d = load(a.data)
    print("training rows:", len(d), d.label.value_counts().to_dict())
    m = fit(d)
    torch.save(m.state_dict(), a.out)
    print("saved", a.out)

"""Memory-lean trainer (same model format as train.py) for very large link sets.
usage: python train_big.py --data a.csv --data b.csv --out model.pt [--C 8 4]"""
import argparse, gc, time
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from model import Model, to_text, count_matrix
from train import load

def tfw(M, scale):
    X = M.copy(); X.data = (1.0 + np.log(X.data)).astype(np.float64)
    X = X.multiply(scale.astype(np.float64)).tocsr()
    return normalize(X, copy=False)

def fit(d, C_a=8.0, C_b=4.0, log=print):
    paths = list(d.path); y0 = d.label.astype(int).values
    # augmentation without doubling memory: half the links keep their section path, half are slug-only
    rng = np.random.RandomState(0); keep = rng.rand(len(paths)) < 0.5
    w1, s1, _ = to_text(paths, True)
    s1 = [s if k else "" for s, k in zip(s1, keep)]
    M = count_matrix(w1, s1).astype(np.float32); del w1, s1; gc.collect()
    y = y0; n = len(y)
    sw = np.where(y == 1, n / (2 * (y == 1).sum()), n / (2 * (y == 0).sum()))
    rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(M.indptr))
    nf = M.shape[1]
    df = np.bincount(M.indices, minlength=nf).astype(np.float64)
    idf = np.log((1 + n) / (1 + df)) + 1
    wr = sw[rows]; isn = (y[rows] == 1)
    p = np.bincount(M.indices[isn], weights=wr[isn], minlength=nf) + 1
    q = np.bincount(M.indices[~isn], weights=wr[~isn], minlength=nf) + 1
    del rows, wr, isn; gc.collect()
    nb = np.abs(np.log((p / p.sum()) / (q / q.sum())))
    model = Model(); meta = [0.0, 0.0, 1.0, 1.0, 20.0]
    for i, (k, scale, C) in enumerate([("a", idf, C_a), ("b", nb, C_b)]):
        t = time.time(); X = tfw(M, scale)
        clf = LogisticRegression(C=C, max_iter=3000, solver="liblinear", tol=1e-3).fit(X, y, sample_weight=sw)
        getattr(model, f"scale_{k}").copy_(torch.tensor(scale, dtype=torch.float32))
        getattr(model, f"coef_{k}").copy_(torch.tensor(clf.coef_.ravel(), dtype=torch.float32))
        meta[i] = float(clf.intercept_[0]); meta[2 + i] = float(np.std(clf.decision_function(X)))
        log(f"model {k}: C={C} train acc {clf.score(X, y):.4f} ({time.time()-t:.0f}s)")
        del X, clf; gc.collect()
    model.meta.copy_(torch.tensor(meta, dtype=torch.float64))
    return model

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", action="append", default=None)
    ap.add_argument("--out", default="model.pt"); ap.add_argument("--C", nargs=2, type=float, default=[8.0, 4.0])
    a = ap.parse_args(); a.data = a.data or ["train_links.csv"]
    d = load(a.data); print("training rows:", len(d), d.label.value_counts().to_dict(), flush=True)
    m = fit(d, *a.C, log=lambda s: print(s, flush=True)); torch.save(m.state_dict(), a.out); print("saved", a.out)

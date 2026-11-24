# v8 — Fox vs NBC link classifier

Upload the 3 files in news_submission_v8 (model.py, preprocess.py, model.pt).

## Leaderboard history (url_val16k)
| version | accuracy |
|---|---:|
| baseline | 0.755 |
| v6 | 0.778 |
| v7 | 0.7915 |
| v8 | (pending) |

## What changed vs v7
- Training data 162k -> 430k links (266,997 Fox / 163,351 NBC): added the public CIS5190 student
  collections from Hugging Face (cis5190_public_urls.tsv, 21 datasets, links spanning ~10 years).
- v7's main error: older Fox wire-style articles (e.g. /us/cellcom-posts-4q-profit) predicted NBC.
- Memory-lean trainer train_big.py: each link is used once, 50% with its section path, 50% slug-only.

## Held-out test (6,000 links from the public pool, 3,000 per class, excluded from training)
| input | baseline | v3 | v7 | v8 |
|---|---:|---:|---:|---:|
| full path | 0.503 | 0.981 | 0.926 | 0.997 |
| path, no NBC ID | 0.504 | 0.794 | 0.893 | 0.995 |
| slug only, no ID | 0.504 | 0.511 | 0.636 | 0.801 |
(final v8 is retrained with this holdout included)

## Retrain (needs ~5 GB RAM, ~5 min)
python train_big.py            # reads train_links.csv -> model.pt

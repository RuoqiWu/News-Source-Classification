Next candidate after 81.875% leaderboard checkpoint. Preserve the old checkpoint.

Fixed V3 features and preprocessing; NB smoothing increased from 1 to 10.
C remains 0.1. Parameters selected via 3-fold CV inside 4,378 training rows.
Nine candidates: C in .03,.1,.3; smoothing in .1,1,10.
Current validation: 80.94%; selected candidate: 81.91%, same 934 rows.
This validation set has been reused; independent leaderboard performance unknown.

FILES:
results_next/validation_model.pt: trained on 4,378 rows, excludes validation.
results_next/model.pt: FINAL REFIT on all 5,312 rows (4,670 original + 642 scraped).
Do NOT report old-validation accuracy of model.pt as held-out performance.
Submit matching model.py + preprocess.py + results_next/model.pt.
Both checkpoints were reloaded and their predictions matched their fitted models.
The teacher evaluator checked validation_model.pt separately.

Reproduce from this directory (adjust paths to your saved results_added folder):
conda activate news519
python train_next.py --train-csv /Users/yinyuchen/Desktop/news_collect_train/results_added/train.csv --validation-csv /Users/yinyuchen/Desktop/news_collect_train/results_added/validation.csv --output-dir results_next

No new scraping in this experiment. Original scraped data remains required for
reporting; keep its collection records. More training data/refit may help but
no improvement over 81.875% on leaderboard is guaranteed.

# BERT-small training

Training code and data for the final `news_bert_full` submission (84.70% on the course leaderboard). This is the BERT-small model alone, not a BERT + NB–LR combination.

## Files

| File | Purpose |
|---|---|
| `train_bert.py` | Full training script, a portable version of the script used for the submission |
| `data_utils.py` | Cleaning: deduplicate by headline and drop conflicting labels |
| `model.py`, `preprocess.py` | Identical to the 84.70% submission (and to the repository root) |
| `data/url_train.csv` | Original course CSV (4,800 links) |
| `data/extra_used.csv` | The 642 links we collected and added to training |
| `download_pretrained.py` | Downloads the public BERT-small weights and vocabulary and verifies their SHA-256 |
| `training.json` | Training log of the final full-data run |
| `checks.json` | Compatibility and timing check of the final checkpoint |
| `bert_epoch_evidence.zip` | Earlier development run used to choose 3 epochs (epoch history and validation logits) |
| `manifest.json` | SHA-256 of the files in this folder |

## How to run

```bash
pip install -r requirements.txt
python download_pretrained.py      # about 116 MB, saved to assets/
python train_bert.py --check-only  # checks data and setup without training
python train_bert.py               # trains and writes results_retrained/model.pt and training.json
```

The script never overwrites an existing `model.pt`; use `--output-dir` to choose a new folder (e.g. `--output-dir results_retrained_2`). If you already have the pretrained files, pass `--assets PATH` to skip the download.

## Training settings

Same as the original run: CPU, 3 threads, seed 42, BERT-small, AdamW, learning rate 3e-5, weight decay 0.01, batch size 32, gradient clipping 1.0, 3 epochs.

Data: 4,670 original rows after cleaning plus 642 collected rows, 5,312 in total. The original data is cleaned first, then merged with the collected rows and cleaned again, in the same order as the original script.

This is a full-data refit with no held-out validation set. The printed `train_accuracy` is training accuracy only and is not a validation or leaderboard score.

## Reproducibility

The 84.70% score belongs to the checkpoint already submitted to the leaderboard, available from the [GitHub release v1.0](https://github.com/RuoqiWu/News-Source-Classification/releases/download/v1.0/model.pt) (SHA-256 `77fbe0df2dd908f9c944d773785e8a3988f6dfefb77f095ed03a3d5042a3e25f`). Retraining on another system, PyTorch version or run may give slightly different weights and scores.

Original environment: Python 3.11.13, PyTorch 2.2.2, NumPy 1.26.4.

## Source

Pretrained weights: [prajjwal1/bert-small](https://huggingface.co/prajjwal1/bert-small) (MIT licence). Training, cleaning and the pure-PyTorch model implementation are our own.

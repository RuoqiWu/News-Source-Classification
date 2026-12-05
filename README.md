# News Source Classification (Fox News vs. NBC News from a link)

CIS 4190/5190 Applied Machine Learning, Fall 2026, Final Project, Track B

- **Code:** https://github.com/RuoqiWu/News-Source-Classification.git
- **Dataset (Hugging Face):** `TODO: add link after uploading news_v8/news_project_v8/train_links.csv`
- **Final leaderboard model:** `news_v8/news_submission_v8/` (`model.py`, `preprocess.py`, `model.pt`)
- **Leaderboard result (url_val16k, 8,000 links):** **0.812** accuracy vs. baseline 0.755
- **Group ID:** 486511, alias `ctrl+z`

---

## 0. Team and individual contributions

> TODO (required by Section 1.5): replace with each member's real contribution.

| Member | Contributions |
|---|---|
| `Name 1` | e.g. data collection (sitemaps, RSS, public datasets), cleaning and de-duplication |
| `Name 2` | e.g. model design (hashed n-gram features, two-view logistic regression), training code |
| `Name 3` | e.g. evaluation protocol, leaderboard experiments, error analysis, report and video |

---

## 1. Problem

Given only the text of a news link, predict whether the article was published by **Fox News (0)** or **NBC News (1)**. On the hidden test set the website name is removed. A course staff clarification on Ed specified the exact test format: only the final headline part of the link is kept (`/some-headline`). The section path (e.g. `/politics/`) is removed, and so is every word that contains a digit. That also removes NBC's numeric article ids such as `-rcna123456`.

So, at test time, the model sees **only the words of the headline slug**. This fact turned out to be the single most important design constraint (Section 5).

The final model must run on CPU within 7 minutes and use only `numpy`, `pandas`, `torch`, `scikit-learn`.

---

## 2. Data collection and curation

### 2.1 Sources

We started from the course file `url_train.csv` (4,800 links) and grew the training set in stages. Each stage was submitted to the leaderboard, so its effect could be measured (Section 4).

| Stage | Source | Links added | Period |
|---|---|---:|---|
| course | `url_train.csv` | 4,800 | 2024-2025 |
| v4-v6 | Fox News and NBC News publisher **sitemaps** + RSS feeds (collected by us) | ~39,000 | 2026 |
| v6-v7 | Link files in a public course repository from a previous term ([Anthoneeee/ember-text-notes](https://github.com/Anthoneeee/ember-text-notes)), mostly Fox | ~58,000 | 2024-2025 |
| v7 | NBC links from the public hourly news crawl [notnews/top_news](https://github.com/notnews/top_news) (`nbc_urls.json`) | ~66,000 | 2022-2026 |
| v8 | Public Hugging Face datasets published by 21 previous CIS 5190 teams (list in Section 9) | ~262,000 | ~2015-2026 |

Labels come from the website name of each full link (`foxnews.com` -> 0, `nbcnews.com` -> 1). No manual labelling was needed.

### 2.2 Cleaning

All cleaning is done in the training scripts, never inside `prepare_data` (which must return one input per test row).

1. Keep only links whose host is `foxnews.com` or `nbcnews.com`; strip the scheme and host, lower-case, drop the query string, a trailing `/` and `.print`.
2. Drop non-article pages: `/video/`, `/category/`, `/tag/`, `/person/`, HTML-escaped fragments (`&quot`), and paths with fewer than one `/`.
3. **De-duplicate by path** across all sources. The same article often appears in several public datasets.
4. To match the test input, the model itself strips the section path and NBC article ids (Section 3.1).

### 2.3 Final dataset

| | Fox News | NBC News | Total |
|---|---:|---:|---:|
| Final training set (v8) | 266,997 | 163,351 | **430,348** |

Classes are imbalanced (62% Fox), so training uses class-balanced sample weights. Contribution of the larger public sources after de-duplication: Cateen 146,843; Stevenbeing 99,012; mfeinst 53,710; cxl0810 13,087; katieseas 12,901; lingranzz 10,039; ASethi04 9,137; Maxwell938 8,923; olivia-hu 6,000; and smaller ones (Section 9).

### 2.4 Splits for internal evaluation

A random split was not enough, because different sources share the same period and topics. We used four held-out sets:

| Held-out set | Size | What it measures |
|---|---:|---|
| Temporal: 2026 sitemaps after Sep 15 (trained on Jan-Jul) | 10,356 | generalisation to newer news |
| Older era: the previous term's starter file `url_only_data.csv` | 3,627 | generalisation to older news |
| Public pool: random links from the 21 public datasets, 3,000 per class | 6,000 | broad, ~10-year coverage |
| **Source hold-out:** two whole collections (mfeinst, katieseas) excluded from training | 8,000 | an unseen collector, closest to a "new test set" |

Every held-out set was evaluated in three input formats: **full path**, **path without NBC id**, and **slug only** (the actual leaderboard format).

---

## 3. Model design

### 3.1 Final model (v8)

```
link -> prepare_data: strip website name (one output per CSV row)
     -> split_link: section tokens | slug words (id removed, digits -> 0) | has NBC id?
     -> hashed features: word 1-2-grams (2^20) + char_wb 2-5-grams (2^20) + section tokens (2^12)
     -> two logistic regressions on the same features:
          a) TF-IDF weighting, C = 8
          b) Naive-Bayes log-count-ratio weighting (NB-LR), C = 4
     -> score = z(a) + z(b)  (+20 if an NBC article id is present)
     -> NBC if score > 0 else Fox
```

Design choices:

- **Hashing instead of a vocabulary.** All parameters are fixed-size tensors (`scale_a/b`, `coef_a/b`, `meta`), so `model.pt` is a plain state dict that loads with any `load_state_dict` routine. No vocabulary file or pickle is needed.
- **Character n-grams inside words** let unseen words share evidence with known ones (`trump`/`trumps`, `-ing` forms), which matters for news whose names and topics keep changing.
- **Two views of the same features.** TF-IDF-LR is a strong general text baseline. NB-LR (Wang and Manning, 2012) up-weights features that are strongly class-specific. Their standardised average was consistently a little better than either alone.
- **Section dropout.** During training, 50% of links keep their section path and 50% are reduced to the slug. This makes one model work with or without sections, and it halves memory compared with duplicating every link.
- **Article-id rule.** In all our data, NBC ids (`-rcna...`, `-ncna...`, `-n123456`) never appeared in a Fox link (0 false positives on more than 27,000 Fox links). The test set removes these ids, so the rule is only a safeguard.
- **Speed.** 0.5 ms per link on the leaderboard CPU (4.1 s for 8,000 links).

### 3.2 Iteration history

| Version | Main change | Leaderboard |
|---|---|---:|
| baseline | course small neural network on slug words | 0.755 |
| v3 | path model (sections + ids) trained on course data + RSS | 0.574 |
| v6 | slug words + sections, two-view LR, 56k links, section augmentation | 0.778 |
| v7 | 162k links (older NBC and Fox), C 20/10 | 0.7915 |
| **v8** | **430k links (public pool), 50% section dropout, C 8/4** | **0.812** |
| v9 | v8 data, slug only, + style tokens + CNN on spaCy word vectors | 0.777 |
| v10 | v8 + "if a batch contains ids, links without ids are Fox" | 0.772 |
| v11 | v8 + prior shift of the threshold towards Fox | 0.754 |

![Leaderboard accuracy by model version](figures/leaderboard_accuracy.png)

*Figure 1. Leaderboard accuracy of each submitted version; dashed line: course baseline (0.755). The figure is generated by `figures/make_figure.py`.*

---

## 4. Evaluation

**Metric.** Accuracy, as on the leaderboard. We also report per-class recall (Fox, NBC, NBC Select shopping articles) when diagnosing errors.

**Protocol.** Every candidate was run through the course evaluator `eval_project_b.py`, which mirrors the backend: it hides the website name, calls `prepare_data`, instantiates the model, loads `model.pt` and runs batched `predict`. It was then scored on the held-out sets of Section 2.4 in all three input formats. A version was submitted only if it passed the evaluator and was not worse than the previous best on the slug-only format.

**Selected local results** (all held-out links excluded from training):

| Held-out set | baseline | v3 | v6 / v7 recipe | v8 | v9 |
|---|---:|---:|---:|---:|---:|
| Temporal 2026, slug only | 0.689 | | 0.868 | | |
| Older era, full path | 0.576 | 0.997 | 0.969 | | |
| Older era, slug only | 0.577 | **0.574** | 0.846 | | |
| Public pool, full path | 0.503 | 0.981 | 0.926 | 0.997 | 0.899 |
| Public pool, slug only | 0.504 | 0.511 | 0.636 | 0.801 | 0.861 |
| Source hold-out, test format | | | | 0.792 | 0.835 |

**Ablations on slug-only input** (150k training links, public-pool held-out set):

| Variant | Accuracy |
|---|---:|
| word 1-2 + char 2-5 (base) | 0.789 |
| + style tokens (word count, length, stop-word count, avg word length) | **0.827** |
| char 1-6 instead of 2-5 | ~0.789 (no gain) |
| word 1-3 instead of 1-2 | ~0.789 (no gain) |
| C = 2 or C = 32 | ~0.789 (no gain) |
| LR + style, stacked with gradient boosting on length features | 0.835 |
| LR + CNN ensemble (v9 design) | 0.861 |

**Error analysis.** The most confident correct predictions reveal house conventions rather than topics. NBC: recurring desk and show names (`...-politics-desk`, `watch-dateline-episode-...`) and split apostrophes that leave stray tokens (`happy-s-matters`, `ll-stop`). Fox: `dem`/`dems` for Democrat, round-up tags (`more-top-headlines`) and betting pieces (`odds-predictions`). Most errors are neutral, wire-style headlines with no such cue (e.g. the Fox link `/trump-urges-americans-hang-tough-tariffs-plan-markets-tumble`, predicted NBC). Run `python demo.py` to reproduce these examples.

**Final choice.** We submit **v8**. It has the best leaderboard score (0.812), it beats the baseline by 5.7 points, and it is the simplest model to explain. The v9 design is better on every local slug-only set but worse on the leaderboard (Section 5.3), so we did not select it.

---

## 5. Exploratory component: why does a 99%-accurate model score 57% on the leaderboard?

*(Direction: **Analysis**, plus **Datasets**.)*

**Question.** Our early path model (v3) scored 0.95-0.99 on every random held-out split, but 0.574 on the leaderboard, well below the 0.755 baseline. What did it actually learn, and what does that tell us about building and validating text classifiers under distribution shift?

### 5.1 Finding 1: shortcut features

Links carry two near-perfect shortcuts that have nothing to do with how the outlets write:

- **NBC article ids** (`-rcna123456`): present on 98% of NBC links, never on Fox links. The id rule alone gives ~0.98 on full links.
- **Section paths**: `/select/shopping/` is almost exclusively NBC in the course data (94% of its NBC links are NBC Select); `/us/` and `/media/` are Fox.

The test set removes both. When we fed v3 the older-era held-out set in the *test format* (slug only), its accuracy dropped from 0.997 to **0.574**, matching its leaderboard score to three decimals, and it labelled almost every link as Fox. In short, v3 had learned "NBC = has an id or a shopping section", not anything about headline wording. **Evaluating in the deployment input format reproduces the leaderboard; evaluating on the raw link does not.**

### 5.2 Finding 2: more data is not the same as better data

Adding data helped slowly: v6 to v7 to v8 added 274k links for +3.4 points on the leaderboard. In a controlled experiment, 5-fold cross-validation on `url_train.csv` in test format, adding outside links *hurt* the course distribution:

| Training data | CV accuracy on url_train |
|---|---:|
| url_train only | 0.992 |
| + one previous team's collection of the same kind | 0.992 |
| + 60k mixed outside links, weight 0.1 | 0.977 |
| + 60k mixed outside links, weight 1.0 | 0.954 |

Conversely, a model trained only on course data scored 0.55-0.61 on general news. The two outlets' vocabulary depends on *when* and *which part of the site* links are sampled from (election-year names, NBC Select shopping, wire stories). A model can easily learn "who was in the news that year" instead of stable differences in wording. Only 0.8% of headlines in one held-out collection also appeared in any other collection, so the gains come from generalisation, not memorisation.

### 5.3 Finding 3: local validation can still mislead

Our style tokens (Fox slugs average 10.3 words vs. 8.4 for NBC, and keep stop words such as *to, in, of, the* about four times as often), together with a CNN over pretrained word vectors (v9), improved every local slug-only set by 3-6 points. Yet v9 scored 0.777 on the leaderboard, below v8's 0.812. Two thresholding experiments based on guesses about the test set (v10: trust ids; v11: assume a Fox-heavy prior) also lowered the score. Our interpretation: the hidden set differs from all our held-out sets in period or sampling. Features that capture *house style* (length, stop words) are sensitive to how slugs were generated in a given period, and threshold tweaks only work if the guessed prior is right. **Lesson:** each change should be tested in isolation, and assumptions about an unseen test set should be stated and verified, not tuned against the leaderboard.

### 5.4 Dataset contribution

We release the curated, de-duplicated **430,348-link Fox/NBC dataset** (Section 2), combining our own sitemap and RSS collection with 23 public sources and covering about ten years. To our knowledge it is the largest cleaned link-level dataset for this task. Link: `TODO (Hugging Face)`.

---

## 6. Limitations

- The model sees only slug words; many headlines are genuinely ambiguous (e.g. `senate-passes-spending-bill`). Training accuracy is ~0.96 and held-out slug-only accuracy ~0.80, so the ceiling of a bag-of-n-grams model on this input is limited.
- Our held-out sets do not fully represent the hidden test distribution (Section 5.3).
- A large part of the data comes from other teams' public collections. We cleaned and de-duplicated it, but we cannot verify how each collection was sampled.

---

## 7. Reproducing the results

```bash
cd news_v8/news_project_v8
python train_big.py                      # reads train_links.csv -> model.pt (~5 min, ~5 GB RAM)
python "../../Proj B Template/eval_project_b.py" --model model.py --preprocess preprocess.py \
       --weights model.pt --csv "../../Proj B Template/url_train.csv"
```

Quick demo of predictions (0 = Fox, 1 = NBC):

```python
import torch
from model import Model
m = Model(); m.load_state_dict(torch.load("model.pt", map_location="cpu"))
print(m.predict(["/trump-slams-democrats-over-border-bill", "/best-air-fryers"]))
```

## 8. Repository layout

```
news_v8/news_submission_v8/   final leaderboard files: model.py, preprocess.py, model.pt
news_v8/news_project_v8/      training code (train_big.py, train.py), data (train_links.csv), eval scripts
figures/                      leaderboard figure + script
demo.py                       prediction demo used in the video
REPORT_5page.md               condensed 5-page report text (for the course template)
VIDEO_SCRIPT.md               script for the video demo
Proj B Template/              course template, evaluator and baseline (not ours)
```

## 9. Data sources and acknowledgements

- Course starter data `url_train.csv` and baseline model.
- Fox News and NBC News sitemaps and RSS feeds (collected by us, 2026).
- [Anthoneeee/ember-text-notes](https://github.com/Anthoneeee/ember-text-notes) (previous term's project repository).
- [notnews/top_news](https://github.com/notnews/top_news) (`nbc_urls.json`).
- Public Hugging Face datasets by previous CIS 5190 teams: Cateen/CIS_5190_Dataset_45, Stevenbeing/CIS5190-Final-Project, mfeinst/cis5190finalproject, cxl0810/5190_Project_NewsHeadline, katieseas/cis5190_news_headlines, lingranzz/group48-cis5190-final-project-dataset, ASethi04/cis5190-fox-nbc-headlines, Maxwell938/CIS5190Project, olivia-hu/CIS-5190-dataset, ChristinaShan/Group_27_CIS5190, PudgySquirrel/cis5190-news-headlines, ElanGoldman/NewsHeadlines, Kairoszhe/5190-news-source, Ak1ta7/Fox_and_NBC_News_Headlines, DanielW0527/cis5190_team52_news_collected_data, jessicajyzy/news-source-headlines-foxnews-nbc, HenryXII/News-Source, dbuck182/CIS5190Group47, lu-m-dev/news-source-classification-dataset, Anthoneeee/cis5190-project-b-news-headlines, henryho123456/CIS5190_FInal_Project_Dataset.
- Wang, S. and Manning, C. (2012). *Baselines and Bigrams: Simple, Good Sentiment and Topic Classification.* ACL. (NB-LR weighting)

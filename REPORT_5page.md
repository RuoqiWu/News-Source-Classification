# News Source Classification from Article Links

**CIS 4190/5190 Final Project, Track B** · Group ID 486511 (`ctrl+z`) · Members: `TODO`
Code: https://github.com/RuoqiWu/News-Source-Classification · Dataset: `TODO (Hugging Face link)`
Final leaderboard accuracy: **0.812** (baseline 0.755)

---

## 1. Introduction

We classify whether a news article comes from **Fox News** or **NBC News** using only its link. On the hidden test set the website name, the section path and every word containing a digit are removed, so the model sees only the headline slug (e.g. `/some-headline`). The final model must run on CPU within 7 minutes using `numpy`, `pandas`, `torch` and `scikit-learn`. Our final model is a hashed word/character n-gram ensemble of two logistic regressions trained on 430k curated links. It reaches 0.812 on the leaderboard. Our exploratory analysis explains why models that score 99% locally can fall to 57% on the hidden set.

## 2. Data Collection

**Sources.** Starting from the course file `url_train.csv` (4,800 links), we grew the training set in stages and measured each stage on the leaderboard:
(i) Fox News and NBC News **sitemaps and RSS feeds** that we collected ourselves (~39k links, 2026);
(ii) link files from a previous term's public repository (~58k, mostly Fox, 2024-25);
(iii) NBC links from the public hourly crawl *notnews/top_news* (~66k, 2022-26);
(iv) public Hugging Face datasets released by 21 previous CIS 5190 teams (~262k, about 2015-2026).
Labels come from the website name of each full link, so no manual labelling was needed.

**Cleaning** (done in the training scripts, never in `prepare_data`): keep only `foxnews.com`/`nbcnews.com` links; strip the scheme and host, lower-case, drop query strings and `.print`; remove non-article pages (`/video/`, `/category/`, `/tag/`, `/person/`); **de-duplicate by path across all sources**.

**Final dataset:** 430,348 links (266,997 Fox / 163,351 NBC). Because of the 62/38 imbalance, we train with class-balanced weights.

**Splits.** A random split was overly optimistic, because sources share periods and topics. We therefore used four held-out sets: a **temporal** split (2026 sitemaps after Sep 15, 10,356 links); an **older-era** set (the previous term's starter file, 3,627); a balanced **public-pool** sample (6,000); and a **source hold-out**, where two entire collections are excluded from training (8,000). Every set is scored in three input formats: full path, path without NBC id, and **slug only** (the test format).

## 3. Model Design

**Final model (v8).** `prepare_data` returns one domain-free link per CSV row. The model:
1. splits a link into section tokens, the slug words (NBC id removed, digits mapped to 0) and an "has NBC id" flag;
2. hashes the slug into word 1-2-grams (2^20 dims) and within-word character 2-5-grams (2^20), plus section tokens (2^12);
3. scores with two logistic regressions on the same features: **TF-IDF-LR** (C = 8) and **NB-LR**, i.e. Naive-Bayes log-count-ratio weighting (Wang and Manning, 2012) (C = 4);
4. outputs NBC if the sum of the two standardised scores (+20 if an NBC id is present) is positive.

**Why this design.** *Hashing* stores every parameter as a fixed-size tensor, so `model.pt` is a plain state dict with no vocabulary file. *Character n-grams* let unseen names and word forms share evidence with known ones. *Two weightings* of the same features were consistently better than either alone. *Section dropout* (50% of training links keep their section, 50% are slug-only) makes one model work with or without sections and halves memory. Inference costs 0.5 ms per link (4.1 s for 8,000 links).

**Iterations.** Table 1 lists the submitted versions; Figure 1 plots them against the baseline.

| Ver. | Main change | Leaderboard |
|---|---|---:|
| baseline | course small neural network on slug words | 0.755 |
| v3 | path model (sections + ids), course data + RSS | 0.574 |
| v6 | slug + sections, two-view LR, 56k links | 0.778 |
| v7 | 162k links (older NBC and Fox), C 20/10 | 0.792 |
| **v8** | **430k links, 50% section dropout, C 8/4** | **0.812** |
| v9 | slug-only + style tokens + CNN on spaCy vectors | 0.777 |
| v10 | v8 + "batch has ids -> id-less links are Fox" | 0.772 |
| v11 | v8 + threshold shifted towards Fox | 0.754 |

*Table 1. Submitted versions.*

![](figures/leaderboard_accuracy.png)
*Figure 1. Leaderboard accuracy by version; dashed line: baseline (0.755).*

## 4. Evaluation

**Metric and protocol.** We use accuracy (the leaderboard metric), plus per-class recall when diagnosing errors. Each candidate first passes the course evaluator `eval_project_b.py`, which mirrors the backend (hides the website name, calls `prepare_data`, loads `model.pt`, runs batched `predict`). It is then scored on the four held-out sets in all three formats. We submitted a version only if it was not worse than the previous best in the slug-only format.

| Held-out set | baseline | v3 | v7 recipe | v8 | v9 |
|---|---:|---:|---:|---:|---:|
| Older era, full path | 0.576 | 0.997 | 0.969 | | |
| Older era, slug only | 0.577 | 0.574 | 0.846 | | |
| Public pool, full path | 0.503 | 0.981 | 0.926 | 0.997 | 0.899 |
| Public pool, slug only | 0.504 | 0.511 | 0.636 | 0.801 | 0.861 |

*Table 2. Local accuracy (held-out links never seen in training).*

**Ablations** (slug only, 150k training links): word 1-2 + char 2-5 gives 0.789. Adding style tokens (word count, length, stop-word count) gives **0.827**. Widening to char 1-6 or word 1-3, or changing C, gives no gain. Ensembling LR with a CNN gives 0.861.

**Error analysis.** The most confident correct predictions reveal house conventions rather than topics. NBC: recurring desk and show names (`...-politics-desk`, `watch-dateline-episode-...`) and split apostrophes that leave stray tokens (`happy-s-matters`, `ll-stop`). Fox: `dem`/`dems` for Democrat, round-up tags (`more-top-headlines`) and betting pieces (`odds-predictions`). Most errors are neutral, wire-style headlines with no such cue (e.g. Fox `/trump-urges-americans-hang-tough-tariffs-plan-markets-tumble`, predicted NBC).

**Model selection.** We submit **v8**: it has the highest leaderboard score, is 5.7 points above the baseline, and is the simplest model. v9 is better locally but worse on the leaderboard (Section 5.3), so we did not select it.

## 5. Exploratory Component: Shortcuts and Distribution Shift (Analysis + Dataset)

**Question.** Our path model v3 scored 0.95-0.99 on random splits but **0.574** on the leaderboard, below the baseline. What did it learn?

**Finding 1: shortcut features.** Links carry two near-perfect shortcuts: NBC article ids (`-rcna123456`; on 98% of NBC links, never on 27k+ Fox links) and sections (`/select/shopping/` is 94% of NBC links in the course data). The test set removes both. Scoring v3 on the older-era set **in the test format** dropped it from 0.997 to **0.574**, matching its leaderboard score to three decimals, and it labelled almost every link as Fox. Evaluating in the deployment input format reproduces the leaderboard; evaluating on raw links does not.

**Finding 2: more data is not better data.** In 5-fold cross-validation on `url_train` (test format), training on url_train alone gives 0.992. Adding 60k mixed outside links lowers it to 0.977 (weight 0.1) and **0.954** (weight 1). Conversely, a course-data-only model scores just 0.55-0.61 on general news. Vocabulary depends on *when* and *where on the site* links are sampled (election-year names, NBC Select shopping, wire stories). Only 0.8% of headlines in a held-out collection appear in any other collection, so gains come from generalisation rather than memorisation.

**Finding 3: local validation can mislead.** Fox slugs average 10.3 words vs. 8.4 for NBC and keep stop words (*to, in, of, the*) about four times as often. Style tokens and a CNN (v9) improved every local slug-only set by 3-6 points, yet v9 scored 0.777 vs. 0.812 for v8. Two threshold experiments built on guesses about the test set (v10, v11) also lowered the score. The hidden set evidently differs from all our held-out sets in period or sampling. Lesson: change one thing at a time and treat assumptions about an unseen test set as hypotheses, not tuning targets.

**Dataset contribution.** We release the curated, de-duplicated 430,348-link Fox/NBC dataset, combining our sitemap/RSS collection with 23 attributed public sources and spanning about ten years.

## 6. Limitations and Conclusion

With slug words only, many headlines are ambiguous; a bag-of-n-grams model reaches about 0.96 training and 0.80 held-out slug-only accuracy. Our held-out sets do not fully represent the hidden test distribution, and much of the data comes from other teams' collections whose sampling we cannot verify. Still, a simple, fast, fully tensorised linear ensemble trained on carefully de-duplicated, format-matched data beats the baseline. Our analysis shows that the input format at evaluation time matters more than model complexity.

## 7. Team Contributions

`TODO: Name 1: ...; Name 2: ...; Name 3: ...`

## References

Wang, S. and Manning, C. D. (2012). Baselines and Bigrams: Simple, Good Sentiment and Topic Classification. *ACL*.
Data: course `url_train.csv`; Fox/NBC sitemaps and RSS; github.com/Anthoneeee/ember-text-notes; github.com/notnews/top_news; 21 Hugging Face datasets from previous CIS 5190 teams (full list in the repository README).

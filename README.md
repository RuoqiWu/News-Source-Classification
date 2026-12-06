# News Source Classification: Fox News vs. NBC News from an Article Link

CIS 4190/5190 Applied Machine Learning, Fall 2026, Final Project, Track B (News Source Classification)

| | |
|---|---|
| **Team** | `TODO: names` (Group ID 486511, leaderboard alias `ctrl+z`) |
| **Code** | https://github.com/RuoqiWu/News-Source-Classification.git |
| **Dataset** | `TODO: Hugging Face dataset link` |
| **Final model** | `model.py`, `preprocess.py`, `model.pt` in the repository root (= `trial4/trial4/results_next/`) |
| **Leaderboard** | previous checkpoint of the same pipeline **0.81875**; final submission `TODO`; course baseline 0.755 |

---

## 1. Problem

The task is to decide whether a news article was published by **Fox News** or **NBC News**, given only its link. On the hidden test set, the website name, the section path and every word containing a digit are removed. The model therefore sees only the headline slug, e.g. `/trump-urges-americans-hang-tough-tariffs-plan-markets-tumble`. NBC's numeric article ids (`-rcna123456`) are gone, and so is the shopping section `/select/`. Both would otherwise make the task trivial. The model must run on CPU within 7 minutes using `numpy`, `pandas`, `torch` and `scikit-learn`, and is scored by accuracy.

Our final model is a **Naive-Bayes-weighted logistic regression (NB-LR) over hashed binary word and character n-grams**. It is trained on 5,312 cleaned links (the course data plus 642 links we scraped) and runs in 0.06 ms per link. Along the way we built a second, much larger pipeline (430k links from 23 public sources). Comparing the two is the core of our exploratory analysis (Section 5): **the small, in-distribution model beats the large one on the leaderboard, even though the large one is far better on broad external data.**

---

## 2. Data collection

### 2.1 Sources

| Source | Links | Use |
|---|---:|---|
| Course file `url_train.csv` | 4,800 | final model |
| Links we scraped from Fox News and NBC News (`TODO: describe sections/pages, date range and scraper`) | 642 after cleaning | final model |
| Fox/NBC sitemaps + RSS (our collection, 2026) and 23 public link collections from previous CIS 5190 teams and open crawls (Section 9) | 430,348 after cleaning | large-data experiments (Section 5) |

Labels come from the website name of each full link (`foxnews.com` -> FoxNews, `nbcnews.com` -> NBC), so no manual labelling is needed.

### 2.2 Cleaning (`preprocess.py`, `data_utils.py`)

1. **Same transformation as the test set.** `parse_url` keeps only the last path segment, URL-decodes it, strips `.html/.shtml/.php`, splits on `-`/`_`, **drops every word containing a digit**, and lower-cases. Training inputs therefore look exactly like test inputs; the hostname is used only to create the label, never as input.
2. **De-duplication.** Two links with the same letters-only key are the same headline; we keep one.
3. **Label conflicts.** If the same key appears with both labels, all its rows are removed (they cannot be learned from the slug).
4. **Empty slugs** (e.g. links that were only an id) are dropped.

`prepare_data` itself never drops or reorders rows: it returns exactly one input per CSV row, as the contract requires. Cleaning happens only when building the training set.

### 2.3 Final dataset and splits

| Split | Rows | Purpose |
|---|---:|---|
| Training | 4,378 | fitting and 3-fold cross-validation for hyper-parameters |
| Validation | 934 | comparing the current configuration with the CV-selected one |
| **Final refit (train + validation)** | **5,312** (4,670 original + 642 scraped) | `model.pt` submitted to the leaderboard |

The code asserts that training and validation share no slug (`assert not (set(texts) & set(vt))`).

---

## 3. Model design

### 3.1 Final model

```
link --parse_url--> "trump urges americans hang tough tariffs plan markets tumble"
     --features---> binary hashed word 1-3-grams (2^19)  +  binary hashed char_wb 2-5-grams (2^19)
     --NB-LR------> score = x · w + b,  with  w = r ⊙ β   (r: NB log-count ratio, β: LR coefficients)
     --output-----> "NBC" if score > 0 else "FoxNews"
```

**Training (`train_next.py`).** With binary features `x` and Laplace smoothing α:

- p = α + Σ x over NBC links, q = α + Σ x over Fox links;
- r = log( (p/‖p‖₁) / (q/‖q‖₁) );
- a logistic regression (liblinear, inverse regularisation C) is fitted on `x ⊙ r`;
- the exported weight is `w = β ⊙ r`, so inference is a single sparse dot product.

**Final hyper-parameters:** C = 0.1, α = 10.

### 3.2 Design rationale

- **NB-LR (NBSVM-style, Wang and Manning 2012)** is one of the strongest classical models for short text. The NB ratio tells the classifier which n-grams are class-specific; the logistic regression corrects for correlated features. Headline slugs are only 5-15 words long, which is exactly where this model shines.
- **Binary features** suit short texts, where repeating a word carries little extra signal.
- **Word 1-3-grams** capture fixed phrases (`more top headlines`, `politics desk`); **character 2-5-grams inside word boundaries** share evidence between word forms and unseen names.
- **Hashing** avoids storing a vocabulary. The model is two tensor buffers (`coef`: 1,048,576 weights, `bias`), so `model.pt` (8.4 MB) is a plain state dict that loads with any `load_state_dict` routine.
- **Folding r into w** makes inference a single linear score: 16,000 links take about 1 second on CPU (0.06 ms/link).
- **String outputs** (`"NBC"`/`"FoxNews"`) match the label strings expected by the backend.

### 3.3 Iterations

We followed two branches and kept the one that the leaderboard confirmed.

| Submission | Data | Model | Leaderboard |
|---|---|---|---:|
| course baseline | url_train | small neural network on slug words | 0.755 |
| path model | url_train + RSS | n-gram LR using sections and NBC ids | 0.574 |
| large-data v6 | 56k links | hashed word/char LR (TF-IDF + NB views) + sections | 0.778 |
| large-data v7 | 162k links | same, more older NBC/Fox | 0.7915 |
| large-data v8 | 430k links | same, 50% section dropout | 0.812 |
| large-data v9-v11 | 430k links | + style tokens/CNN (v9), id-batch rule (v10), threshold shift (v11) | 0.777 / 0.772 / 0.754 |
| **NB-LR, α = 1** | 5,312 course + scraped | binary word 1-3 + char 2-5, NB-LR, C = 0.1 | **0.81875** |
| **NB-LR, α = 10 (final, trial 4)** | 5,312 course + scraped | same, CV-selected smoothing | `TODO` |

![Leaderboard accuracy](figures/leaderboard_accuracy.png)

*Figure 1. Leaderboard accuracy of each submitted model, in submission order. Dashed line: course baseline (0.755).*

---

## 4. Evaluation

### 4.1 Protocol

1. **Metric:** accuracy, the leaderboard metric. We also look at per-class recall when diagnosing errors.
2. **Hyper-parameter selection by 3-fold stratified CV on the 4,378 training rows only.** We searched nine configurations, C ∈ {0.03, 0.1, 0.3} × α ∈ {0.1, 1, 10}. The previous configuration (C = 0.1, α = 1) is listed first, so ties favour fewer changes.
3. **Validation comparison.** The previous and the CV-selected configuration are both refitted on the training rows and compared on the 934 validation rows. The candidate replaces the previous model only if it is better.
4. **Final refit** on all 5,312 rows with the chosen configuration (`model.pt`). A separate `validation_model.pt` (training rows only) is kept for honest held-out evaluation.
5. **Export check.** Each checkpoint is reloaded through the `NewsClassifier` class, and its batched predictions must match the fitted model exactly. The course evaluator `eval_project_b.py` (which mirrors the backend) runs end to end.

### 4.2 Results

| C \ α | 0.1 | 1 | 10 |
|---|---:|---:|---:|
| 0.03 | 0.7762 | 0.7885 | 0.7862 |
| **0.1** | 0.7762 | 0.7894 (previous) | **0.7917 (selected)** |
| 0.3 | 0.7730 | 0.7878 | 0.7899 |

*Table 1. 3-fold CV accuracy on the training rows.*

![CV search](figures/cv_search.png)

*Figure 2. CV accuracy vs. C for each smoothing value.*

Stronger NB smoothing (α = 10) helps most. With short texts, many n-grams occur only once or twice, so their raw NB ratios are extreme; smoothing shrinks them towards 0. On the validation rows the selected model reaches **81.91%**, vs. 80.94% for the previous configuration (+0.97 points on 934 rows).

**Caveat.** This validation set was also used to choose between earlier versions, so 81.91% is somewhat optimistic. The leaderboard is the only independent test.

### 4.3 Error analysis

The model's most confident correct predictions rely on house conventions rather than topics.

| Link (test format) | Truth | Prediction |
|---|---|---|
| `speaker mike johnson next big test politics desk` | NBC | NBC |
| `watch dateline episode hunt gilgo beach killer now` | NBC | NBC |
| `travis kelce says long taylor swift are happy s matters` | NBC | NBC |
| `federal charges filed against dem lawmaker more top headlines` | Fox | Fox |
| `liv golf dallas odds predictions favorites picks from field` | Fox | Fox |
| `trump urges americans hang tough tariffs plan markets tumble` | Fox | **NBC** |

- **NBC cues:** recurring desk and show names (*politics desk*, *Dateline*), and apostrophes split into stray tokens (*happy-s-matters*).
- **Fox cues:** *dem* for Democrat, round-up tags (*more top headlines*), betting pieces (*odds predictions*).
- **Typical errors:** neutral, wire-style headlines with no such cue. The slug alone cannot tell them apart.

---

## 5. Exploratory component: more data or the right data? (Analysis + Dataset)

**Question.** A natural way to improve a 4.8k-link classifier is to add far more links. We collected and cleaned **430,348** Fox/NBC links: our own sitemap/RSS collection plus 23 public collections covering about ten years. Does this help on the hidden test set, and what does it teach us about validating under distribution shift?

### 5.1 Finding 1: shortcut features make local accuracy meaningless

Our first path model reached 0.95-0.99 on random splits but only **0.574** on the leaderboard. It had learned two shortcuts:

- **NBC article ids:** on 98% of NBC links, never on any of our 27,000+ Fox links.
- **Sections:** `/select/shopping/` is 94% of NBC links in `url_train`.

The test set removes both. Re-scored in the *test format*, the same model dropped from 0.997 to **0.574** on an older held-out set, which matches its leaderboard score, and it labelled almost every link as Fox. Lesson: **validate in the exact deployment input format**. This is why our final `parse_url` applies the test transformation to the training data too.

### 5.2 Finding 2: 80× more data did not beat the right data

| | Large-data model (v8 recipe, 430k links) | Final NB-LR (5,312 links) |
|---|---:|---:|
| Public-pool held-out set (6,000 links, ~10 years, test format) | **0.798** | 0.539 |
| One unseen collector, excluded from training (test format) | **0.792** | 0.722 |
| **Leaderboard** | 0.812 | **0.819** |

The large model is far better on broad external data, yet the small model wins on the leaderboard. A controlled experiment points the same way: in 5-fold CV on `url_train` (test format), adding 60k mixed outside links *lowered* accuracy from 0.992 to 0.977 (weight 0.1) and 0.954 (weight 1).

Our interpretation is that the hidden test set resembles the course data in period and sampling. Outside data teaches the model "who was in the news that year" and NBC-site conventions that do not occur in the test distribution. In this task, **distribution match matters more than data volume**. Only 0.8% of headlines in a held-out collection appeared in any other collection, so the large model's external gains come from generalisation, not memorisation.

### 5.3 Finding 3: local improvements need an independent check

On the large-data branch, style features (Fox slugs average 10.3 words vs. 8.4 for NBC and keep stop words about four times as often) plus a CNN on pretrained word vectors improved every local held-out set by 3-6 points. Yet they **lowered** the leaderboard score (0.812 to 0.777). Two threshold changes based on guesses about the test set also hurt (0.772, 0.754).

For the final model we therefore changed only one hyper-parameter, selected it by CV on training rows only, and kept a separate validation-only checkpoint. We report the validation gain as optimistic because the validation set was reused.

### 5.4 Dataset contribution

We release the cleaned training data on Hugging Face (`TODO: link`):

- the **5,312-link** set behind the final model (course + scraped);
- the **430,348-link** multi-source Fox/NBC set (266,997 Fox / 163,351 NBC), de-duplicated by path, with every source attributed (Section 9).

---

## 6. Limitations

- From the slug alone many headlines are ambiguous (CV accuracy ≈ 0.79); neutral, wire-style headlines are the main error source.
- The validation set was reused for model selection, so the 81.91% validation accuracy is optimistic.
- The final model is tuned to the course distribution. Section 5.2 shows it generalises poorly to other periods (0.54-0.72 on broad external data), so it should not be deployed outside that distribution without retraining.

---

## 7. Reproducing the results

```bash
# final model (from trial4/trial4)
python train_next.py --train-csv <results_added>/train.csv \
                     --validation-csv <results_added>/validation.csv \
                     --output-dir results_next
#   -> results_next/model.pt (refit on all 5,312 rows), validation_model.pt, metrics.json

# check it the way the leaderboard runs it
python "Proj B Template/eval_project_b.py" --model model.py --preprocess preprocess.py \
       --weights model.pt --csv "Proj B Template/url_train.csv"
```

`TODO: add results_added/train.csv and validation.csv (or the Hugging Face dataset) to the repository so the command above runs as-is.`

Quick prediction demo:

```python
import torch
from model import get_model
from preprocess import parse_url
m = get_model(); m.load_state_dict(torch.load("model.pt", map_location="cpu"))
print(m.predict(["speaker mike johnson next big test politics desk",
                 "federal charges filed against dem lawmaker more top headlines"]))
# ['NBC', 'FoxNews']
```

## 8. Repository layout

```
model.py, preprocess.py, model.pt   final leaderboard submission (NB-LR, trial 4)
trial4/trial4/                      training code (train_next.py, data_utils.py), metrics.json, checkpoints
news_v8/                            large-data branch (430k links): code, data, v8 submission
figures/                            report figures + make_figures.py
Proj B Template/                    course template, evaluator and baseline (not ours)
```

## 9. Team contributions

`TODO (required): one line per member, e.g. data scraping and cleaning / NB-LR model and tuning / large-data experiments and analysis / report and video.`

## 10. Data sources and references

- Course starter data `url_train.csv` and baseline model.
- Our own scraped Fox/NBC links (642) and Fox/NBC sitemaps and RSS feeds (2026).
- Public collections used in the large-data branch: [Anthoneeee/ember-text-notes](https://github.com/Anthoneeee/ember-text-notes); [notnews/top_news](https://github.com/notnews/top_news); Hugging Face datasets by previous CIS 5190 teams: Cateen/CIS_5190_Dataset_45, Stevenbeing/CIS5190-Final-Project, mfeinst/cis5190finalproject, cxl0810/5190_Project_NewsHeadline, katieseas/cis5190_news_headlines, lingranzz/group48-cis5190-final-project-dataset, ASethi04/cis5190-fox-nbc-headlines, Maxwell938/CIS5190Project, olivia-hu/CIS-5190-dataset, ChristinaShan/Group_27_CIS5190, PudgySquirrel/cis5190-news-headlines, ElanGoldman/NewsHeadlines, Kairoszhe/5190-news-source, Ak1ta7/Fox_and_NBC_News_Headlines, DanielW0527/cis5190_team52_news_collected_data, jessicajyzy/news-source-headlines-foxnews-nbc, HenryXII/News-Source, dbuck182/CIS5190Group47, lu-m-dev/news-source-classification-dataset, Anthoneeee/cis5190-project-b-news-headlines, henryho123456/CIS5190_FInal_Project_Dataset.
- Wang, S. and Manning, C. D. (2012). *Baselines and Bigrams: Simple, Good Sentiment and Topic Classification.* ACL.

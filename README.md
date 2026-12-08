# Improving News Source Classification: From N-gram Models to Pre-trained Transformers

CIS 4190/5190: Applied Machine Learning — Fall 2026

**Project B: News Source Classification**

**Team Members:** Yinyu Chen, Ruoqi Wu, Jiayi Tao

## 1. Introduction

We study a binary text-classification task: given only the link of a news article, predict whether it was published by *Fox News* or  *NBC News* . The hidden test links contain only the final headline part (e.g. `/some-headline`): the website name and the section are removed, along with any word containing a digit. The model therefore sees just a handful of headline words, typically 5–15, with no access to the article text, its section, or NBC's numeric article IDs, which would otherwise make the task trivial. To match this setting, we apply the same transformation to every training link: we keep the final slug, split it on hyphens, lowercase it, and drop words containing digits. The domain is used only to create the label, never as a model input.

We explore three approaches beyond the course's neural baseline: Naive Bayes–weighted logistic regression (NB–LR) with additional collected data, a tuned NB–LR model, and a fine-tuned pretrained BERT-small classifier. We also examine whether collecting additional headlines improves a fixed model and whether tuning the Naive Bayes smoothing parameter helps. The final BERT-small submission achieves **84.70%** hidden-leaderboard accuracy, compared with the **75.50%** baseline . We distinguish leaderboard comparisons from controlled local experiments to avoid attributing improvements to changes that were not isolated.

## 2. Core Components

### 2.1 Data Collection and Preprocessing

**Initial data.** The course provides 4,800 article URLs, whose domains identify the training labels. Our headline-only pipeline decodes the final URL slug, separates hyphenated terms, lowercases text, and removes tokens containing digits. We derive labels from the domain, but neither the domain nor the news section becomes a model feature. We deduplicate using normalized headline keys and exclude conflicting labels, leaving **4,670** original examples (2,355 Fox News and 2,315 NBC News).

**Additional collection.** We collected additional publisher links to test whether more training data improves a fixed NB–LR classifier while keeping the validation set unchanged. We built a bounded crawler of publisher listing pages and public sitemaps. It consults `robots.txt`, applies request delays, and records source pages and timestamps; it collects URLs rather than article bodies. The December 5 log contains **824 candidate URLs** (500 Fox News, 324 NBC News). After cleaning and removing exact normalized-headline matches with the original data, we screened new links against all cleaned original headlines using character 3–5-gram TF–IDF cosine distance, retaining only links whose nearest original headline had distance greater than 0.1. We then sampled equal numbers from both publishers with random seed 42, leaving **642 additional links**, split evenly across publishers (321 each). This lexical screening reduces near-duplicates but does not guarantee that all semantically similar articles are excluded. Trial 3, Trial 4, and BERT-small (`news_bert_full`) all reuse this same set of 642 links; the later versions do not collect separate batches of new data. The final pooled dataset contains **5,312 examples**: 2,676 Fox News and 2,636 NBC News. We retain the collection log and URL provenance as part of the reproducibility record. Topic and section distributions differ across publishers, so the models may capture topical associations in addition to writing patterns.

**Train/validation protocol.** For the NB–LR experiments, a stratified 80/20 split (random seed 42) of the 4,670 cleaned original examples produces 3,736 training and 934 validation examples. We add the 642 collected examples to training only, for 4,378 training examples while keeping validation fixed. Hyperparameters are evaluated with three stratified folds within those 4,378 examples (shuffled with random seed 17). Once a configuration is selected, the submitted tuned NB–LR and final BERT-small models are refit using all 5,312 examples. These full-data models therefore have no separate local held-out validation split.

### 2.2 Model Design and Iteration

**NB–LR (Augmented; Trial 3).** We chose NB–LR as a lexical baseline: word and character features capture recurring phrases and spelling patterns, providing a fixed model for testing data augmentation and smoothing. We use binary hashed word 1–3-grams and within-word character 2–5-grams as sparse text features. A class-conditional Naive Bayes log-count ratio reweights the feature matrix before fitting L2-regularized logistic regression [3]. With smoothing α=1 and regularization strength C=0.1, we compare training with and without the additional 642 links. The submitted Trial 3 model is trained on **4,378 examples** (3,736 original training examples plus the same 642 collected links), with 934 original examples held out for validation, and reaches **81.875%** hidden-leaderboard accuracy.

**NB–LR (Tuned; Trial 4).** Holding the feature construction fixed, we evaluate C ∈ {0.03,0.1,0.3} and α ∈ {0.1,1,10} using three-fold stratified cross-validation. The best mean CV configuration has C=0.1 and α=10. For the controlled local comparison, the feature construction, C=0.1, training partition, and validation partition remain fixed while the selected smoothing changes from α=1 to α=10. The submitted Trial 4 model is then refit on **all 5,312 examples**, including the original 934 validation examples and the same 642 collected links, and scores **82.80%** on the leaderboard. Its 0.925-percentage-point leaderboard gain over Trial 3 combines the parameter change with full-data refitting and cannot be attributed to smoothing alone.

**Fine-tuned BERT-small (Final Model).** We chose BERT-small to investigate whether pretrained contextual representations improve on the sparse lexical model. This comparison changes multiple modeling factors, so any gain cannot be attributed to pretraining or context alone. We use the pretrained `prajjwal1/bert-small` model [1, 2]. It has four Transformer encoder layers, hidden size 512, eight attention heads per layer, WordPiece tokenization, and a two-class classification head. Training uses AdamW with learning rate 3 × 10⁻⁵, weight decay 0.01, batch size 32, random seed 42, and gradient clipping at 1.0. BERT-small is an independent model, not a continuation of NB–LR weights.

Before full-data refitting, we trained BERT-small on 4,378 examples and evaluated checkpoints on the fixed 934-example development set. Epoch 3 achieved 86.40% development accuracy, compared with 83.19% at epoch 4. We selected the epoch-3 checkpoint, which achieved 84.625% on the leaderboard. We then restarted from the same pretrained weights and trained for three epochs on all 5,312 examples, including the same 642 collected links. This final `news_bert_full` submission achieved **84.70%** on the leaderboard. Because the development set informed model selection, its accuracy is not an unbiased final test estimate. The full-data model includes the former development examples in training and therefore has no independent local validation score.

For deployment, our `model.py` implements the BERT-small encoder—including embeddings, self-attention, feed-forward layers and the pooler—and its WordPiece tokenizer in plain PyTorch. It stores the 30,522-token vocabulary inside `model.pt` as a byte buffer, allowing inference without the `transformers` library, internet access or a separate vocabulary file. The model has approximately 28.8 million parameters and a checkpoint size of approximately 115 MB. A local compatibility check processed 934 examples in 2.106 seconds, approximately 2.255 milliseconds per example. These are local timing measurements; inference speed depends on hardware and execution settings.

### 2.3 Evaluation Protocol and Results

Accuracy is the fraction of headlines assigned the correct publisher. We use it to match the course leaderboard metric; our nearly balanced classes also make overall accuracy interpretable. Accuracy alone does not reveal class-specific errors. Local validation is used to compare controlled NB–LR settings; the leaderboard evaluates submitted models against a hidden test set. For Trial 3, we selected the augmented model over the original-data model based on accuracy on the fixed 934-example validation set. For Trial 4, three-fold CV within the 4,378 training examples selected a candidate configuration; we then compared it with the α=1, C=0.1 baseline on the same validation set and retained it only because its validation accuracy was higher. We preserved a validation-only checkpoint and refit the selected configuration on all 5,312 examples for submission. Thus validation also influenced model selection and is not an unbiased final test. Among the reported leaderboard submissions, BERT-small was chosen as the final model because it achieved the highest accuracy. Figure 1 presents selected representative model submissions, including the required course baseline, rather than every submission in the history. It is a record of submissions, *not* a single-variable ablation: the versions differ in training data, architecture, and/or optimization.

![Hidden-leaderboard accuracy for Baseline, Trial 3, Trial 4, and BERT-small.](figures/report_leaderboard_accuracy.png)

*Figure 1. Hidden-leaderboard accuracy for the course baseline, NB–LR (Augmented; Trial 3), NB–LR (Tuned; Trial 4), and fine-tuned BERT-small. The four points show selected versions rather than the full submission history. Trial 3 uses 4,378 training examples; Trial 4 and BERT-small (`news_bert_full`) each use all 5,312 examples. All three use the same 642 collected links.*

*Table 1. NB–LR experiments evaluated on the same 934-example local validation partition.*

| Model configuration        | Train size | Accuracy | Correct / 934 |
| -------------------------- | ---------: | -------: | ------------: |
| NB–LR (Original; α = 1)  |      3,736 |  80.835% |           755 |
| NB–LR (Augmented; α = 1) |      4,378 |  80.942% |           756 |
| NB–LR (Tuned; α = 10)    |      4,378 |  81.906% |           765 |

*Note. All three configurations use C = 0.1 and the same validation examples; only the indicated training data or smoothing setting differs.*

**Result provenance.** Figure 1 uses the team submission records in `figures/report_leaderboard_scores.csv`; the course-baseline score is retained from those records. Table 1 and Figure 2 use the saved Trial 3 and Trial 4 experiment metrics (`experiments/trial3/results_added/metrics.json` and `experiments/trial4/results_next/metrics.json`). BERT training scores come from `training/training.json`. The line chart compares submissions; the heatmap summarizes cross-validation, not BERT training.

The BERT-small training log reports training accuracies of 76.05%, 85.09%, and 89.46% over the three epochs. These are *training*, not validation, scores. Its 84.70% hidden-leaderboard accuracy exceeds the tuned NB–LR submission by 1.90 percentage points; this comparison alone does not isolate the contribution of contextual representations from pretraining and other modeling differences.

## 3. Exploratory Components

Our exploratory focus is Analysis: we test data augmentation and hyperparameter sensitivity with controlled local experiments, then compare the submitted models. These experiments assess established methods rather than claim a new algorithm or state-of-the-art superiority.

### 3.1 Analysis I: Effect of Additional Collected Data

Our hypothesis is that additional, deduplicated examples improve generalization by expanding headline coverage. We test whether adding scraped headlines improves an otherwise fixed NB–LR classifier. The original and augmented configurations use identical hashed features, C=0.1, α=1, and the same 934-example validation set. Table 1 shows a rise from 80.835% (755/934) to 80.942% (756/934): **0.107 percentage points**, or a net increase of one correctly classified example. Thus the added links produce only a marginal observed gain. The experiment fulfills the project's collection objective, but one reused split cannot establish that the gain is substantial or stable. Potential effects of redundant headlines and differing topic distributions remain hypotheses rather than demonstrated causes.

### 3.2 Analysis II: Hyperparameter Sensitivity

We investigate whether stronger smoothing helps with sparse lexical features by reducing the influence of rare feature counts. Using the augmented training partition, we evaluate nine combinations of Naive Bayes smoothing α and logistic-regression regularization C under three-fold stratified cross-validation. The original (C,α)=(0.1,1) obtains 78.940% mean CV accuracy; the selected (0.1,10) obtains 79.169%. The complete hyperparameter search results are shown in Figure 2. Their accuracies on the same fixed validation partition are 80.942% and 81.906%, respectively—a net increase of nine correct predictions for the selected setting. This supports the selected smoothing value *within our experimental setup*, not a universal claim that larger smoothing performs better. Because this validation partition was also used during previous experiments and for checking the selected candidate, its result can be optimistic due to repeated model selection.

![Three-fold cross-validation accuracy across nine combinations of C and smoothing.](figures/report_cv_grid.png)

*Figure 2. Three-fold cross-validation accuracy across nine combinations of logistic regression regularization strength C and Naive Bayes smoothing parameter α. The best configuration is C = 0.1 and α = 10, achieving 79.169% mean accuracy.*

### 3.3 Model Comparison and Limitations

Sparse NB–LR is computationally simple and does not need a pretrained encoder, whereas BERT-small offers pretrained contextual representations and gives our strongest observed leaderboard result. Still, accuracy alone does not demonstrate *why* BERT succeeds: publisher-specific topics, writing style, and time-dependent coverage may all contribute. As qualitative examples (also shown in our video demo), we ran BERT-small on three real links from another team's public collection that are not in our training data. It correctly labels `watch dateline episode hunt gilgo beach killer now` as NBC (a programme name) and `trump urges americans hang tough tariffs plan markets tumble` as Fox (which our NB–LR model misclassifies), but labels the NBC headline `service members killed border crash california based us marines` as Fox: neutral, wire-style headlines without publication-specific cues remain hard. Three examples are illustrations, not an accuracy estimate. Further analyses could use time-separated testing and examine errors by topic or headline length, but we do not claim to have conducted those experiments. Our supported findings are a small augmentation effect, a larger local improvement from smoothing selection, and the superior hidden-test performance of the final BERT-small submission.

## 4. Team Contributions

**Name:** Yinyu Chen  **Contribution:** Led data collection, model development, and optimization.

**Name:** Ruoqi Wu  **Contribution:** Explored alternative models, organized datasets, and prepared presentation materials.

**Name:** Jiayi Tao  **Contribution:** Analyzed experimental results, drafted the report, and coordinated final documentation.

**Reproducibility and submission.** Group ID: 486511.

Hugging Face dataset: [TeresaTao/cis5190-news-source-data](https://huggingface.co/datasets/TeresaTao/cis5190-news-source-data).

Project code (including training, preprocessing, evaluation, and reported experiments): [GitHub repository](https://github.com/RuoqiWu/News-Source-Classification).

Final BERT-small checkpoint (`model.pt`, 115 MB, leaderboard 84.70%): [GitHub release v1.0](https://github.com/RuoqiWu/News-Source-Classification/releases/download/v1.0/model.pt). Place it in the repository root next to `model.py` and `preprocess.py`.

## References

1. J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL-HLT, 2019. [Paper](https://arxiv.org/abs/1810.04805).
2. I. Turc et al. *Well-Read Students Learn Better: On the Importance of Pre-training Compact Models.* 2019. Pretrained model: [prajjwal1/bert-small](https://huggingface.co/prajjwal1/bert-small).
3. S. Wang and C. D. Manning. *Baselines and Bigrams: Simple, Good Sentiment and Topic Classification.* ACL, 2012.

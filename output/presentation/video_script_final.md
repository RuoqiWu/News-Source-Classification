# Video Script: News Source Classification (Group 486511)

Target length: about 7.5 minutes (limit 10:00). Speaking pace: about 130 words per minute.
Presenter 1 = slides 1–4, Presenter 2 = slides 5–8, Presenter 3 = slides 9–12 (including the demo).
Each presenter says their name on camera when they start. Lines in [brackets] are actions, not speech.

| Part | Slides | Speaker | Time |
|---|---|---|---|
| Problem and data | 1–4 | Presenter 1 | 0:00–2:10 |
| Models and evaluation | 5–8 | Presenter 2 | 2:10–4:40 |
| Results and exploratory analysis | 9–11 | Presenter 3 | 4:40–6:50 |
| Prediction demo (screenshot) | 12 | Presenter 3 | 6:50–7:40 |

---

## Presenter 1: Problem and data (about 2 min 10 s)

### Slide 1: Title (0:00–0:15)
Hi, we are Group 486511. I'm [name], and with me are [name] and [name]. Our project is News Source Classification: predicting whether a news article comes from Fox News or NBC News.

### Slide 2: Task (0:15–0:50)
The input is very small. Our model only receives the headline words from the end of an article's link. For example, from a Fox link, the model just sees "trump urges americans hang tough tariffs plan markets tumble".

The website name and the news section are removed, and so are words containing digits, like NBC's article IDs. These would make the task trivial. The model never sees the article itself. So it has to recognise each outlet from a handful of words.

### Slide 3: Data (0:50–1:35)
We started from the 4,800 links provided by the course. We cleaned them by removing duplicate headlines and headlines that appeared with both labels, which leaves 4,670 examples.

We also wrote our own crawler. It respects each site's robots.txt, waits between requests, and logs every page it visits. It collected 824 candidate links. We removed any link whose headline was nearly identical to one we already had, and then sampled the same number from both outlets: 642 new links, 321 from each.

In total, we have 5,312 examples, almost perfectly balanced.

### Slide 4: Splits (1:35–2:10)
For our experiments, we split the original data 80/20, giving 3,736 training and 934 validation examples. The new links go into training only, so the validation set stays the same, and comparisons with and without the new data are fair.

For our final submissions, we retrain on all 5,312 examples. That model has no separate local test score, so for the final model we rely on the leaderboard. Now [Presenter 2] will explain our models.

---

## Presenter 2: Models and evaluation (about 2 min 30 s)

### Slide 5: NB–LR (2:10–2:55)
I'm [name]. Our first model is NB–LR: Naive Bayes–weighted logistic regression. It works in three steps.

First, we turn each headline into features: word combinations of one to three words, and character pieces of two to five letters inside each word. Second, Naive Bayes weighting measures how strongly each feature leans towards Fox or NBC. Third, a logistic regression makes the final decision.

It is fast and transparent, which makes it a good tool for controlled experiments.

### Slide 6: Tuning (2:55–3:30)
NB–LR has two main settings: the regularisation strength C and the smoothing α, which controls how much we trust rare features. We tested nine combinations with three-fold cross-validation on the training data only.

The best setting is C = 0.1 and α = 10, with 79.2% mean cross-validation accuracy. Stronger smoothing helps because, in short headlines, many features appear only once or twice.

### Slide 7: BERT-small (3:30–4:10)
Our final model is BERT-small, a compact Transformer pretrained on general English text. It has four layers and about 29 million parameters. We fine-tuned it on our 5,312 examples for three epochs.

Unlike NB–LR, BERT already knows what English words mean and how they combine, so it can handle names and phrasings it never saw during training.

The course environment doesn't include the Hugging Face library, so we rewrote BERT and its tokenizer in plain PyTorch. The submission needs no extra files.

### Slide 8: Evaluation (4:10–4:40)
We use accuracy, the leaderboard metric. Each evaluation answers a different question. Cross-validation chooses NB–LR settings. The fixed validation set compares local experiments; since we also used it for selection, it is somewhat optimistic. The leaderboard is the only independent test.

We chose BERT-small because it has our highest leaderboard score. [Presenter 3] will now show the results.

---

## Presenter 3: Results, exploratory analysis and demo (about 3 min)

### Slide 9: Exploratory analysis (4:40–5:30)
I'm [name]. Our exploratory question was: does more data help more than better settings?

All three rows use exactly the same 934 validation examples. Adding our 642 new links improved accuracy from 80.8% to 80.9%. That is just one more correct prediction. Changing the smoothing from 1 to 10 raised it to 81.9%, which is nine more correct predictions.

So, for this model, careful tuning mattered more than our extra data.

### Slide 10: Leaderboard (5:30–6:15)
On the leaderboard, the course baseline scores 75.5%. Our NB–LR models reach 81.9% and 82.8%, and BERT-small reaches 84.7%, which is 9.2 points above the baseline.

One caveat: Trial 4 changed its settings and also used more training data, so this chart shows our progress, not the effect of a single change.

### Slide 11: Conclusions (6:15–6:50)
Our conclusions are that extra data gave only a small gain, tuning gave a larger one, and the pretrained BERT model gave our best result.

We also note our limits. We reused the validation set for selection, and topic or time period may partly explain what the model learns, beyond each outlet's writing style. Next, we would test on newer articles and study which kinds of headlines cause errors.

---

## Presenter 3: Prediction demo (about 50 s)

### Slide 12: screenshot of the terminal run (6:50–7:40)
[Show the screenshot of `demo_predictions.py` running in the PyCharm terminal.]

Finally, here is our model making predictions. We ran our saved BERT-small model on three real links from another team's public collection. None of them were in our training data.

The first is an NBC link about a Dateline episode. Dateline is an NBC show, so the model correctly predicts NBC. The second is a Fox politics link about tariffs. Our NB–LR model got this one wrong, but BERT-small correctly predicts Fox News. The third is an NBC news headline about a border crash. The model predicts Fox, which is wrong. Its wording is neutral, with no programme name or typical phrasing, so it illustrates a misclassification, although three examples are too few to show a general error pattern.

Three examples are not an accuracy test. Our accuracy evidence is the leaderboard score of 84.7%. Thank you for watching!

---

### Checklist before recording
- [ ] Fill in the team members on slide 1, and replace every [name] above.
- [ ] Slide 12 shows the terminal screenshot of `demo_predictions.py`. Crop it to the terminal output, without the interrupted first command or the file tree.
- [ ] Every presenter appears on camera and speaks.
- [ ] Final video is under 10:00.
- [ ] Upload the video file itself to Gradescope (not a link).

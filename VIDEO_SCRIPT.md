# Video Demo Script (target 9 minutes, limit 10)

Requirements (Section 1.7): every member presents; cover the problem, data collection and cleaning, the final model and its leaderboard result, and the exploratory component; **show the model predicting on a few example links**. Upload the video file itself to Gradescope (not a link).

Roles: **A** = problem + data, **B** = model + results + live demo, **C** = exploratory analysis + conclusion.

---

## Part 1 (A, ~2:30): Problem and data

**[Slide: title, team names, Group ID 486511]**
"Hi, we are team ctrl+z. Our project is News Source Classification: given only a news link, predict whether the article is from Fox News or NBC News."

**[Slide: example link -> test format]**
"On the hidden test set the website name and the section are removed, and so is any word containing a digit. So the model only sees something like `/trump-slams-democrats-over-border-bill`. That turned out to be the key constraint of the whole project."

**[Slide: data sources table]**
"We started from the 4,800 course links and grew the data in stages. First we collected our own links from the Fox and NBC sitemaps and RSS feeds, about 39 thousand. Then we added public link collections: a previous term's repository, an open NBC news crawl, and datasets that 21 earlier CIS 5190 teams released on Hugging Face. We credit all of them in our report."

**[Slide: cleaning steps + final counts]**
"Cleaning: we keep only Fox and NBC article links, strip the domain, remove video and category pages, and de-duplicate by path across all sources, because the same article shows up in many datasets. The final dataset has 430,348 links: about 267 thousand Fox and 163 thousand NBC. We train with class-balanced weights and release the dataset on Hugging Face."

---

## Part 2 (B, ~3:00): Model, results and demo

**[Slide: pipeline diagram]**
"Our final model, version 8, is deliberately simple and fast. We split each link into section, slug words and an NBC-id flag. The slug is hashed into word 1-2-grams and character 2-5-grams. Two logistic regressions score the same features, one with TF-IDF weighting and one with Naive-Bayes weighting, and we add their standardised scores. Hashing means every parameter is a fixed-size tensor, so `model.pt` is a plain state dict, and inference takes about half a millisecond per link."

**[Slide: Figure 1, leaderboard chart]**
"Here are our leaderboard results. The baseline is 0.755. Our early path model, v3, got only 0.574; Part 3 explains why. Adding more and older data took us from 0.778 to 0.792 to our final **0.812**. Later variants scored higher locally but lower on the leaderboard, so we kept v8."

**[Screen recording: PyCharm terminal]**
"Let's run it. First, the course evaluator, which mirrors the leaderboard backend:"
```
python "Proj B Template/eval_project_b.py" --model news_v8/news_submission_v8/model.py --preprocess news_v8/news_submission_v8/preprocess.py --weights news_v8/news_submission_v8/model.pt --csv "Proj B Template/url_train.csv"
```
"Now some real links in the test format, with their true source (`python demo.py`):"
```
predicted NBC News | true NBC News | correct | /speaker-mike-johnson-next-big-test-politics-desk
predicted NBC News | true NBC News | correct | /watch-dateline-episode-hunt-gilgo-beach-killer-now
predicted NBC News | true NBC News | correct | /travis-kelce-says-long-taylor-swift-are-happy-s-matters
predicted Fox News | true Fox News | correct | /federal-charges-filed-against-dem-lawmaker-more-top-headlines
predicted Fox News | true Fox News | correct | /liv-golf-dallas-odds-predictions-favorites-picks-from-field
predicted Fox News | true Fox News | correct | /meghan-markle-defends-herself-against-accusations-shes-not-relatable
predicted NBC News | true Fox News | WRONG   | /trump-urges-americans-hang-tough-tariffs-plan-markets-tumble
```
"The model picked up real house conventions. NBC uses recurring desk and show names such as *politics desk* and *Dateline*, and its slugs split apostrophes, leaving stray tokens like *s* in *happy-s-matters*. Fox writes *dem* for Democrat and tags round-ups with *more top headlines* or betting pieces with *odds predictions*. The last one is a mistake: a neutral, wire-style headline with no house signal, which is exactly the kind of link that is hard from the slug alone."
*(Run the script before recording and adjust the narration to the actual predictions.)*

---

## Part 3 (C, ~3:00): Exploratory analysis

**[Slide: "99% locally, 57% on the leaderboard"]**
"Our exploratory question: why did a model with 99% local accuracy score 57% on the leaderboard?"

**[Slide: shortcut features]**
"Finding one: shortcuts. NBC links end in an article id like `rcna123456`; Fox links never do. And NBC's shopping section `/select/` makes up 94% of NBC links in the course data. A model can be nearly perfect by learning just those two things. But the test set removes both. When we re-scored v3 in the test format, it dropped from 0.997 to 0.574, exactly its leaderboard score, and it called almost everything Fox."

**[Slide: CV table 0.992 -> 0.954]**
"Finding two: more data is not automatically better data. On the course data, adding outside links from other years lowered cross-validated accuracy from 0.992 to 0.954. The model starts learning who was in the news that year instead of how each outlet writes."

**[Slide: v9 / v10 / v11]**
"Finding three: local validation can mislead. Fox headlines are longer and use more stop words. Adding those style features and a neural network improved every local test by 3 to 6 points, but lowered the leaderboard score. Two threshold experiments based on guesses about the test set also failed. Our lesson: change one thing at a time, and treat assumptions about an unseen test set as hypotheses."

---

## Part 4 (C or all, ~0:30): Conclusion

"To sum up: a fast, fully tensorised linear ensemble trained on 430 thousand de-duplicated, format-matched links reaches 0.812, above the 0.755 baseline. Our main insight is that matching the deployment input format matters more than model complexity. Thank you!"

---

### Recording checklist
- [ ] Each member speaks at least one part
- [ ] Live prediction demo is shown
- [ ] Leaderboard chart (Figure 1) is shown
- [ ] Total length is under 10:00
- [ ] Upload the video file directly to Gradescope

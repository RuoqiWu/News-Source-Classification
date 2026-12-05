"""Video demo: run the final v8 model on a few links in the leaderboard format.
usage (from the repository root): python demo.py
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.join(HERE, "news_v8", "news_submission_v8")
sys.path.insert(0, SUB)
from model import Model  # noqa: E402

model = Model()
model.load_state_dict(torch.load(os.path.join(SUB, "model.pt"), map_location="cpu"))

# real links in the leaderboard format (website, section and digit words removed), with true source
examples = [
    ("/speaker-mike-johnson-next-big-test-politics-desk", "NBC News"),
    ("/watch-dateline-episode-hunt-gilgo-beach-killer-now", "NBC News"),
    ("/travis-kelce-says-long-taylor-swift-are-happy-s-matters", "NBC News"),
    ("/federal-charges-filed-against-dem-lawmaker-more-top-headlines", "Fox News"),
    ("/liv-golf-dallas-odds-predictions-favorites-picks-from-field", "Fox News"),
    ("/meghan-markle-defends-herself-against-accusations-shes-not-relatable", "Fox News"),
    ("/trump-urges-americans-hang-tough-tariffs-plan-markets-tumble", "Fox News"),
]
links = [link for link, _ in examples]
for (link, truth), pred in zip(examples, model.predict(links)):
    guess = "NBC News" if pred == 1 else "Fox News"
    mark = "correct" if guess == truth else "WRONG"
    print(f"predicted {guess:9s} | true {truth:9s} | {mark:7s} | {link}")

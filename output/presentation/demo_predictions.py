"""Run the BERT-small checkpoint on three real links in the leaderboard format.
The links come from another team's public CIS 5190 collection and are not in our
training data; the true publisher comes from each link's domain.
"""
from pathlib import Path
import importlib.util
import json
import torch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('demo_bert', ROOT/'news_bert_full/news_bert_full/model.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
torch.set_num_threads(3)
model = module.get_model()
model.load_state_dict(torch.load(ROOT/'model.pt', map_location='cpu', weights_only=True), strict=True)
model.eval()
examples = [  # (headline words as the model sees them, true publisher, original link)
    ('watch dateline episode hunt gilgo beach killer now', 'NBC',
     'nbcnews.com/dateline/in-the-news/watch-dateline-episode-hunt-gilgo-beach-killer-now-rcna125295'),
    ('trump urges americans hang tough tariffs plan markets tumble', 'FoxNews',
     'foxnews.com/politics/trump-urges-americans-hang-tough-tariffs-plan-markets-tumble'),
    ('service members killed border crash california based us marines', 'NBC',
     'nbcnews.com/news/us-news/service-members-killed-border-crash-california-based-us-marines-rcna202077'),
]
texts = [e[0] for e in examples]
predictions = model.predict(texts)
print('BERT-small prediction demo (real links, not in our training data)')
rows = []
for i, ((text, truth, link), pred) in enumerate(zip(examples, predictions), 1):
    mark = 'correct' if pred == truth else 'WRONG'
    print(f'\nPresenter {i}\nOriginal link: {link}\nInput:        {text}\nPrediction:   {pred}   (true: {truth}, {mark})')
    rows.append([text, pred, truth])
print('\nThree examples illustrate behaviour; they are not an accuracy test.')
(Path(__file__).parent/'demo_outputs.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')

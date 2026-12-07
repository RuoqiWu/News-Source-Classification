"""Run three demonstration inputs with the project's existing BERT checkpoint.
These illustrative inputs have no verified ground-truth publisher labels.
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
texts = [
    'senate leaders discuss a new spending agreement',
    'families prepare for severe winter weather',
    'scientists report findings from a new health study',
]
predictions = model.predict(texts)
print('BERT-small prediction demo (illustrative inputs, no ground-truth labels)')
for i, (text, pred) in enumerate(zip(texts, predictions), 1):
    print(f'\nPresenter {i}\nInput: {text}\nPrediction: {pred}')
print('\nThis demonstration checks inference behavior, not accuracy.')
(Path(__file__).parent/'demo_outputs.json').write_text(json.dumps(list(zip(texts,predictions)), indent=2), encoding='utf-8')

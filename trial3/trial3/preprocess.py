"""Preserve EVERY CSV row and never expose the hostname as input text."""
import csv
import re
from urllib.parse import urlparse, unquote

def parse_url(url):
    p = urlparse(str(url).strip())
    host = (p.hostname or '').lower()
    label = ''
    for domain, name in [('foxnews.com', 'FoxNews'), ('nbcnews.com', 'NBC')]:
        if host == domain or host.endswith('.' + domain):
            label = name
    segments = [s for s in p.path.split('/') if s]
    tail = unquote(segments[-1]) if segments else ''
    tail = re.sub(r'\.(html?|shtml|php)$', '', tail, flags=re.I)
    words = [w for w in re.split(r'[-_]+', tail) if w and not re.search(r'\d', w)]
    return ' '.join(' '.join(words).lower().split()), label

def read_urls(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or 'url' not in reader.fieldnames:
            raise ValueError('CSV must have a column named url')
        return [r.get('url') or '' for r in reader]

def prepare_data(csv_path):
    pairs = [parse_url(u) for u in read_urls(csv_path)]
    return [p[0] for p in pairs], [p[1] for p in pairs]

import csv
from preprocess import parse_url


def key(text):
    import re
    return ' '.join(re.findall(r'[a-z]+', text.lower()))

def clean(urls):
    rows, conflicts = {}, set()
    for u in urls:
        text, label = parse_url(u)
        k = key(text)
        if not k or not label:
            continue
        if k in rows and rows[k][2] != label:
            conflicts.add(k)
        else:
            rows.setdefault(k, (u, text, label))
    return [v for k,v in sorted(rows.items()) if k not in conflicts]

def save_csv(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['url']); w.writerows([[r[0]] for r in rows])

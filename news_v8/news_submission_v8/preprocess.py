"""Return exactly one domain-free link string per CSV row (same order)."""
import csv
from typing import List, Tuple
from urllib.parse import urlsplit


def _strip(url: str) -> Tuple[str, str]:
    text = str(url or "").strip()
    parsed = urlsplit(text if "://" in text or text.startswith("//") else text)
    host = (parsed.hostname or "").lower()
    label = "FoxNews" if "foxnews" in host else ("NBC" if "nbcnews" in host else "")
    path = parsed.path if parsed.netloc else text
    if parsed.netloc and parsed.query:
        path += "?" + parsed.query
    return path, label


def prepare_data(csv_path: str) -> Tuple[List[str], List[str]]:
    X, y = [], []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    if rows and rows[0] and rows[0][0].strip().lower() in {"url", "link", "urls"}:
        header = [h.strip().lower() for h in rows[0]]
        col = header.index(next(h for h in header if h in {"url", "link", "urls"}))
        rows = rows[1:]
    else:
        col = 0
    for row in rows:
        if not row:  # blank line (pandas would skip it too)
            continue
        value = row[col] if len(row) > col else ""
        path, label = _strip(value)
        X.append(path)
        y.append(label)
    return X, y

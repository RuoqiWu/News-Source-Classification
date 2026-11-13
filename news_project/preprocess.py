"""One domain-free input per CSV row; no labels are needed at inference."""
import csv
import html
from urllib.parse import unquote, urlsplit


def process_url(value):
    text = html.unescape(str(value or "")).strip()

    if "://" in text or text.startswith("//"):
        parsed = urlsplit(text)
    elif text.lower().startswith((
        "www.foxnews.com/",
        "www.nbcnews.com/",
        "foxnews.com/",
        "nbcnews.com/",
    )):
        parsed = urlsplit("https://" + text)
    else:
        parsed = urlsplit(text)

    host = (parsed.hostname or "").lower()

    if host == "foxnews.com" or host.endswith(".foxnews.com"):
        label = "FoxNews"
    elif host == "nbcnews.com" or host.endswith(".nbcnews.com"):
        label = "NBC"
    else:
        label = ""

    # The classifier receives only the path, never the publisher domain.
    path = unquote(parsed.path).strip().lower() or "/"

    return path, label


def prepare_data(csv_path):
    X, y = [], []

    with open(
        csv_path,
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        reader = csv.DictReader(stream)

        if "url" not in (reader.fieldnames or []):
            raise ValueError(
                "CSV must contain a 'url' column"
            )

        for row in reader:
            path, label = process_url(row.get("url", ""))
            X.append(path)
            y.append(label)

    return X, y
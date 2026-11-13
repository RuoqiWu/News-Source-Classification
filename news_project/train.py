"""Train v2 using only url_train.csv next to this script."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

from model import Model, counts, slug_text
from preprocess import prepare_data


ROOT = Path(__file__).resolve().parent
LABELS = {"FoxNews": 0, "NBC": 1}


def read_data(path):
    paths, labels = prepare_data(str(path))

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        urls = [
            row["url"]
            for row in csv.DictReader(stream)
        ]

    if len(paths) != len(urls):
        raise ValueError(
            "Preprocessing changed the number of rows"
        )

    rows = []
    seen = {}

    for url, path, label in zip(urls, paths, labels):
        key = slug_text(path)

        if label not in LABELS or not key:
            continue

        target = LABELS[label]

        if key in seen:
            if seen[key] != target:
                raise ValueError(
                    "Conflicting publisher labels for slug: "
                    + key
                )
            continue

        seen[key] = target
        rows.append((url, path, target))

    y = np.array(
        [row[2] for row in rows],
        dtype=np.int64,
    )

    if any(
        np.count_nonzero(y == label) < 5
        for label in (0, 1)
    ):
        raise ValueError(
            "Need at least five unique labeled URLs per publisher"
        )

    print(
        f"Input rows: {len(urls)}; "
        f"usable unique rows: {len(rows)}",
        flush=True,
    )

    return rows


def save_csv(path, rows):
    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["url"])
        writer.writerows([
            [row[0]]
            for row in rows
        ])


def training_weights(paths, y):
    weights = np.ones(len(y), dtype=float)

    select = np.array([
        path.startswith("/select/")
        for path in paths
    ])

    shopping = (y == 1) & select
    other = (y == 1) & ~select

    if shopping.sum() >= 20 and other.sum() >= 20:
        total = shopping.sum() + other.sum()

        weights[shopping] *= (
            total / (2 * shopping.sum())
        )
        weights[other] *= (
            total / (2 * other.sum())
        )

    for label in (0, 1):
        idx = y == label

        weights[idx] *= (
            len(y) / (2 * weights[idx].sum())
        )

    return weights


def fit_model(rows):
    paths = [row[1] for row in rows]

    y = np.array(
        [row[2] for row in rows],
        dtype=np.int64,
    )

    weights = training_weights(paths, y)
    model = Model()

    for view in ("path", "slug"):
        print(
            f"Training {view} classifier...",
            flush=True,
        )

        raw = counts(paths, view)

        transformer = TfidfTransformer(
            sublinear_tf=True
        )
        tfidf = transformer.fit_transform(raw)

        positive = (
            np.asarray(
                raw[y == 1]
                .multiply(weights[y == 1, None])
                .sum(axis=0)
            ).ravel()
            + 1.0
        )

        negative = (
            np.asarray(
                raw[y == 0]
                .multiply(weights[y == 0, None])
                .sum(axis=0)
            ).ravel()
            + 1.0
        )

        ratio = np.log(
            (positive / positive.sum())
            / (negative / negative.sum())
        )

        classifier = LogisticRegression(
            C=4.0,
            solver="liblinear",
            max_iter=500,
            random_state=42,
        )

        classifier.fit(
            tfidf.multiply(ratio).tocsr(),
            y,
            sample_weight=weights,
        )

        with torch.no_grad():
            getattr(model, view + "_idf").copy_(
                torch.from_numpy(
                    transformer.idf_
                )
            )

            getattr(model, view + "_weight").copy_(
                torch.from_numpy(
                    classifier.coef_.ravel() * ratio
                )
            )

            getattr(model, view + "_bias").copy_(
                torch.from_numpy(
                    classifier.intercept_
                )
            )

    model.trained.fill_(1)

    return model.eval()


def evaluate(model, rows):
    paths = [row[1] for row in rows]

    y = np.array(
        [row[2] for row in rows],
        dtype=np.int64,
    )

    predictions = np.array(
        model.predict(paths)
    )

    report = {
        "num_examples": len(rows),
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "confusion_matrix_fox_nbc": confusion_matrix(
            y,
            predictions,
            labels=[0, 1],
        ).tolist(),
    }

    groups = {
        "Fox": y == 0,
        "NBC_select": (
            (y == 1)
            & np.array([
                path.startswith("/select/")
                for path in paths
            ])
        ),
        "NBC_nonselect": (
            (y == 1)
            & np.array([
                not path.startswith("/select/")
                for path in paths
            ])
        ),
    }

    for name, idx in groups.items():
        report[name] = {
            "n": int(idx.sum()),
            "accuracy": (
                float(
                    (predictions[idx] == y[idx]).mean()
                )
                if idx.any()
                else None
            ),
        }

    return report


def main():
    torch.set_num_threads(2)

    source = ROOT / "url_train.csv"

    if not source.is_file():
        raise FileNotFoundError(
            "Place url_train.csv next to train.py: "
            f"{source}"
        )

    rows = read_data(source)

    fit_rows, val_rows = train_test_split(
        rows,
        test_size=0.2,
        random_state=42,
        stratify=[
            row[2]
            for row in rows
        ],
    )

    save_csv(ROOT / "url_fit.csv", fit_rows)
    save_csv(ROOT / "url_val.csv", val_rows)

    print(
        f"Training: {len(fit_rows)}; "
        f"validation: {len(val_rows)}",
        flush=True,
    )

    # Train and evaluate without using validation examples.
    holdout_model = fit_model(fit_rows)

    report = evaluate(
        holdout_model,
        val_rows,
    )

    report["training_rows"] = len(fit_rows)
    report["holdout_checkpoint"] = "model_holdout.pt"

    torch.save(
        holdout_model.state_dict(),
        ROOT / "model_holdout.pt",
    )

    print(
        "Held-out validation results:",
        flush=True,
    )
    print(
        json.dumps(report, indent=2),
        flush=True,
    )

    del holdout_model

    # Refit on all usable data for the final submission.
    print(
        "Refitting on all usable URLs for submission...",
        flush=True,
    )

    final_model = fit_model(rows)

    torch.save(
        final_model.state_dict(),
        ROOT / "model.pt",
    )

    report["final_training_rows"] = len(rows)
    report["submission_checkpoint"] = "model.pt"

    (ROOT / "report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(
        f"Saved submission weights: {ROOT / 'model.pt'}",
        flush=True,
    )
    print(
        "For local validation, use "
        "model_holdout.pt with url_val.csv.",
        flush=True,
    )
    print(
        "Submit model.py, preprocess.py, and model.pt.",
        flush=True,
    )


if __name__ == "__main__":
    main()
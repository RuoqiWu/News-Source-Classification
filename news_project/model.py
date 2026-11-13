"""Learned word/character logistic ensemble, exported as tensor-only weights.

No network, training CSV, vocabulary file, or publisher-specific rules at inference.
LABELS: 0 = FoxNews, 1 = NBC.
"""
import re
from typing import Iterable

import numpy as np
import torch
from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize
from torch import nn

CHAR_DIM = 2 ** 18
WORD_DIM = 2 ** 17
N_FEATURES = CHAR_DIM + WORD_DIM
FORMAT_VERSION = 2


def normalize_path(value):
    text = str(value or "").split("?", 1)[0].split("#", 1)[0].lower().strip()

    # Retain article-number formats instead of specific numeric ranges.
    return re.sub(r"\d+", "0", text) or "/"


def slug_text(value):
    slug = normalize_path(value).rstrip("/").rsplit("/", 1)[-1]
    slug = re.sub(r"(?:[-_])?(?:rcna|ncna|ncrd|rcrd|n)\d+$", "", slug)
    return re.sub(r"[^a-z]+", " ", slug).strip()


def counts(values, view):
    texts = [
        normalize_path(v) if view == "path" else slug_text(v)
        for v in values
    ]

    char = HashingVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        n_features=CHAR_DIM,
        alternate_sign=False,
        norm=None,
        lowercase=False,
        dtype=np.float64,
    )

    word = HashingVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        n_features=WORD_DIM,
        alternate_sign=False,
        token_pattern=r"(?u)\b\w+\b",
        norm=None,
        lowercase=False,
        dtype=np.float64,
    )

    word_text = [
        re.sub(r"[^a-z0-9]+", " ", text)
        for text in texts
    ]

    if view == "path":
        for i, text in enumerate(texts):
            last = text.rstrip("/").rsplit("/", 1)[-1]
            words = len(re.findall(r"[a-z]+", last))

            # Generic URL-shape features learned from labeled examples.
            shape = [
                f"zzdepth{min(text.count('/'), 6)}",
                f"zzwords{min(words, 12)}",
                f"zzlength{min(len(last) // 10, 12)}",
                f"zzdigits{int(bool(re.search(r'[a-z]0', last)))}",
                f"zznumericend{int(bool(re.search(r'[-_/]0$', text)))}",
            ]

            word_text[i] += " " + " ".join(shape * 4)

    return hstack(
        [
            char.transform(texts),
            word.transform(word_text),
        ],
        format="csr",
    )


def features(values, view, idf):
    matrix = counts(values, view)
    matrix.data = 1.0 + np.log(matrix.data)

    return normalize(
        matrix.multiply(idf).tocsr(),
        norm="l2",
        copy=False,
    )


class Model(nn.Module):
    def __init__(self):
        super().__init__()

        for view in ("path", "slug"):
            self.register_buffer(
                view + "_idf",
                torch.ones(N_FEATURES, dtype=torch.float64),
            )
            self.register_buffer(
                view + "_weight",
                torch.zeros(N_FEATURES, dtype=torch.float64),
            )
            self.register_buffer(
                view + "_bias",
                torch.zeros(1, dtype=torch.float64),
            )

        self.register_buffer(
            "format_version",
            torch.tensor(FORMAT_VERSION),
        )
        self.register_buffer("trained", torch.tensor(0))
        self.register_buffer(
            "path_mix",
            torch.tensor(0.85, dtype=torch.float64),
        )

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        # Reject incomplete or incompatible checkpoints explicitly.
        required = set(self.state_dict())
        missing = required.difference(state_dict)

        if missing:
            raise RuntimeError(
                "Incompatible v2 checkpoint; missing: "
                + ", ".join(sorted(missing))
            )

        if int(state_dict["format_version"].item()) != FORMAT_VERSION:
            raise RuntimeError(
                "Checkpoint version does not match model.py"
            )

        return super().load_state_dict(
            state_dict,
            strict=strict,
            **kwargs,
        )

    def decision_function(self, batch: Iterable):
        values = list(batch)

        if not bool(self.trained.item()):
            raise RuntimeError(
                "Load the matching v2 model.pt before prediction"
            )

        if not values:
            return np.empty(0)

        scores = {}

        for view in ("path", "slug"):
            idf = getattr(
                self, view + "_idf"
            ).detach().cpu().numpy()

            weight = getattr(
                self, view + "_weight"
            ).detach().cpu().numpy()

            bias = float(
                getattr(self, view + "_bias").item()
            )

            scores[view] = (
                np.asarray(
                    features(values, view, idf) @ weight
                ).ravel()
                + bias
            )

        mix = np.array([
            float(self.path_mix.item())
            if str(value).startswith("/")
            else 0.0
            for value in values
        ])

        return (
            mix * scores["path"]
            + (1.0 - mix) * scores["slug"]
        )

    @torch.no_grad()
    def predict(self, batch):
        return (
            self.decision_function(batch) > 0
        ).astype(int).tolist()


def get_model():
    return Model()
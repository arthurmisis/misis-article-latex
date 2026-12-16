"""Run python experiment.py path/to/Annotations.zip to reproduce the paper."""
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap
from sklearn.pipeline import make_pipeline


def normalize(question):
    return " ".join(re.findall(r"\w+", question.lower()))


def main(path):
    with zipfile.ZipFile(path) as archive:
        train, val = [pd.DataFrame(json.loads(archive.read(part + ".json")))
                      for part in ("train", "val")]
    assert not set(train.image) & set(val.image)
    y = val.answerable.to_numpy()
    freq = train.groupby(train.question.map(normalize)).answerable.mean()
    lookup = val.question.map(normalize).map(freq)
    known = lookup.notna().to_numpy()
    scores = {"constant": np.full(len(y), train.answerable.mean()),
              "frequency": lookup.fillna(train.answerable.mean()).to_numpy()}
    for n in (1, 2):
        model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, n), min_df=2, sublinear_tf=True),
            LogisticRegression(C=1, solver="liblinear", max_iter=1000, random_state=42))
        model.fit(train.question, train.answerable)
        scores[n] = model.predict_proba(val.question)[:, 1]
        print("vocabulary", len(model[0].vocabulary_))
    for mask in (np.ones(len(y), dtype=bool), known, ~known):
        print(mask.sum(), {k: round(float(ap(y[mask], v[mask])), 5)
                           for k, v in scores.items()})
    s = scores[2]
    print("negative AP", ap(1-y, 1-s))
    for t in (.5, .7, .8, .9, .95):
        accept = s >= t
        print(t, accept.sum(), (accept & (y == 0)).sum(), (~accept & (y == 1)).sum())
    groups = val.assign(score=s).groupby("question").agg(
        n1=("answerable", "sum"), total=("answerable", "size"), score=("score", "first"))
    groups["n0"] = groups.total - groups.n1
    groups["minimum"] = groups[["n0", "n1"]].min(axis=1)
    mixed = groups[groups.minimum > 0]
    print("mixed, pairs, errors", len(mixed), mixed.total.sum(), mixed.minimum.sum())
    print("errors at 0.5", np.where(mixed.score >= .5, mixed.n0, mixed.n1).sum())
    assert (len(mixed), mixed.minimum.sum()) == (116, 319)
    norm = val.groupby(val.question.map(normalize)).answerable.agg(["sum", "size"])
    minimum = np.minimum(norm["sum"], norm["size"] - norm["sum"])
    print("normalized groups and errors", (minimum > 0).sum(), minimum.sum())
    assert ((minimum > 0).sum(), minimum.sum()) == (124, 361)
    # Aggregate counts only. No question text or identifiers are published.
    dist = groups.groupby(["n0", "n1"]).size().rename("questions").reset_index()
    dist["minimum_errors"] = dist.questions * dist[["n0", "n1"]].min(axis=1)
    dist.to_csv(Path(__file__).with_name("counts.csv"), index=False)
    for base in ("constant", 1):
        rng = np.random.default_rng(42)
        delta = []
        for _ in range(1000):
            ix = rng.integers(len(y), size=len(y))
            delta.append(ap(y[ix], s[ix]) - ap(y[ix], scores[base][ix]))
        print(base, ap(y, s)-ap(y, scores[base]), np.quantile(delta, [.025, .975]))


if __name__ == "__main__":
    main(sys.argv[1])

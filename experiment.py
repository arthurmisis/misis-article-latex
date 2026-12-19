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


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
import control

def figures(y, scores, lookup):
    folder = Path(__file__).resolve().parent
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True})
    fig, ax = plt.subplots(figsize=(3.42, 2.26), layout="constrained")
    for s, style, color, label in [(scores, "-", "#00547a", "Слова и биграммы"),
                                   (lookup, "--", "#b14e20", "Частота в обучении")]:
        p, r, _ = precision_recall_curve(y, s)
        ax.step(r, p, where="post", label=label, color=color, ls=style, lw=1.35)
    ax.axhline(y.mean(), ls=":", lw=1.4, color="#414952", label="Константа")
    ax.set(xlim=(0, 1), ylim=(0, 1.03), xlabel="Полнота", ylabel="Точность")
    ax.grid(axis="y", alpha=.28)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    fig.savefig(folder / "pr.png", dpi=480)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(3.42, 2.23), layout="constrained")
    levels = np.unique(scores)
    fp = np.array([np.sum((scores >= t) & (y == 0)) for t in levels])
    fn = np.array([np.sum((scores < t) & (y == 1)) for t in levels])
    ax.step(levels, fp, where="pre", color="#00547a", lw=1.6, label="Ложный допуск")
    ax.step(levels, fn, where="pre", color="#b14e20", lw=1.6, ls="--", label="Лишний отказ")
    ax.set(xlim=(0, 1), ylim=(0, 3000), xlabel="Порог", ylabel="Число ошибок")
    ax.grid(axis="y", alpha=.28)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.savefig(folder / "errors.png", dpi=480)
    plt.close(fig)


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
    # One token substitution with fixed length, no paraphrase inference.
    def signatures(text):
        tokens = text.split()
        if len(tokens) >= 4:
            for j in range(len(tokens)):
                yield (j, tuple(tokens[:j]+tokens[j+1:]))
    signatures_train = {sig for text in freq.index for sig in signatures(text)}
    near = np.array([any(sig in signatures_train for sig in signatures(text))
                     for text in val.question.map(normalize)]) & ~known
    s = scores[2]
    print("one substitution in new", near.sum())
    rest = ~known & ~near
    print("remaining new n, AP, positive rate", rest.sum(), ap(y[rest], s[rest]), y[rest].mean())
    control.build()
    control.check(model)
    figures(y, s, scores["frequency"])
    assert near.sum() == 480 and rest.sum() == 1474
    for t in (.5, .7, .8, .9, .95):
        accept = s >= t
        print(t, accept.sum(), (accept & (y == 0)).sum(), (~accept & (y == 1)).sum())
    groups = val.assign(score=s).groupby("question").agg(
        n1=("answerable", "sum"), total=("answerable", "size"), score=("score", "first"))
    groups["n0"] = groups.total - groups.n1
    groups["minimum"] = groups[["n0", "n1"]].min(axis=1)
    mixed = groups[groups.minimum > 0]
    print("mixed, pairs, errors", len(mixed), mixed.total.sum(), mixed.minimum.sum())
    for text in ["What is this?", "What does this say?", "What color is this?", "What is the expiration date?"]:
        print(text, mixed.loc[text, ["n1","n0","score"]].to_dict())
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

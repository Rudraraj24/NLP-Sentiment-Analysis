"""Generate ``notebooks/walkthrough.ipynb`` from source defined here.

Keeping the notebook's source in a plain Python file makes it reviewable in
diffs and impossible to drift out of sync by accident. Regenerate with::

    python scripts/build_notebook.py

The generated notebook is intentionally thin: it imports from
``budget_sentiment`` and narrates results rather than defining logic, so the
tested package stays the single source of truth.
"""

from __future__ import annotations

import json
from pathlib import Path

MD = "markdown"
CODE = "code"

CELLS: list[tuple[str, str]] = [
    (
        MD,
        """# Union Budget 2023-24 - Sentiment Analysis

A walkthrough of public sentiment toward India's Union Budget 2023-24, plus a
short look at where the money actually goes.

This notebook is a **thin demo**. Every function it calls lives in the
`budget_sentiment` package under `src/`, which is covered by the test suite --
so the notebook narrates results rather than defining logic. Run
`pip install -e ".[viz]"` first.

**What's here**

1. Load and clean the text
2. Rule-based sentiment (TextBlob) and where it breaks
3. Visual exploration
4. Emotion lexicon breakdown (NRCLex)
5. The supervised baseline: TF-IDF + Logistic Regression
6. Transformer comparison (optional)
7. The official budget allocation data

**A note on the data.** The tweets originally scraped for this project were
lost, so `sample_budget_tweets.csv` is a **synthetic, template-generated**
dataset built to mirror real Budget 2023 discussion themes. Its `label` column
records the template family each row was drawn from, which gives genuine
ground truth -- but *easy* ground truth, since templated text is far more
separable than real tweets. Treat the numbers below as a pipeline check, and
see the README for how to swap in real, human-labelled data.
`MRFS_1_Union_Budget.csv` is the one real, original dataset here.""",
    ),
    (
        CODE,
        """from budget_sentiment.clean import clean_series
from budget_sentiment.data import load_budget, load_tweets, ministry_totals
from budget_sentiment.emotions import emotions_by_sentiment
from budget_sentiment.evaluate import results_to_frame, score_frame
from budget_sentiment.sentiment import TextBlobScorer
from budget_sentiment.train import evaluate_predictions, train_classifier
from budget_sentiment import plots

DATA = "../sample_budget_tweets.csv"
BUDGET = "../MRFS_1_Union_Budget.csv\"""",
    ),
    (MD, "## 1. Load and clean"),
    (
        CODE,
        """tweets = load_tweets(DATA)
tweets["cleaned"] = clean_series(tweets["tweets"])

print(f"{len(tweets)} rows")
print(tweets["label"].value_counts().to_string())
tweets.head()""",
    ),
    (
        MD,
        """`clean_tweet` strips URLs, mentions, hashtags and punctuation, then
lowercases. Punctuation is deleted rather than replaced with a space, so
contractions stay one token (`don't` becomes `dont`, not `don t`).

One limitation worth knowing: Python's `\\w` does not match Unicode combining
marks, so Devanagari loses its vowel signs on this path. Fine for this
English-only corpus, but a real problem for Hindi or code-mixed tweets -- the
transformer path in section 6 handles those correctly.""",
    ),
    (MD, "## 2. Rule-based sentiment, and where it breaks"),
    (
        CODE,
        """tweets = score_frame(tweets, TextBlobScorer(), prefix="textblob")
tweets["sentiment"] = tweets["textblob_label"]

print(tweets["sentiment"].value_counts().to_string())""",
    ),
    (
        MD,
        """Because the dataset carries independent ground truth, we can ask
directly how good that is -- rather than assuming it, as the original version
of this project did.""",
    ),
    (
        CODE,
        """accuracy = (tweets["textblob_label"] == tweets["label"]).mean()
print(f"TextBlob accuracy against ground truth: {accuracy:.1%}\\n")

wrong = tweets[tweets["textblob_label"] != tweets["label"]]
print(f"{len(wrong)} of {len(tweets)} rows misread. A representative failure:\\n")
for _, row in wrong.head(3).iterrows():
    print(f"  truth={row['label']:<9} predicted={row['textblob_label']:<9} "
          f"polarity={row['textblob_score']:+.2f}")
    print(f"  {row['tweets'][:100]}\\n")""",
    ),
    (
        MD,
        """A lexicon sums word polarities and has no way to represent negation
or understatement. "does nothing for the middle class, honestly a letdown"
scores *positive*, because "honestly" is a positive word and nothing in the
method can see the sentence around it. That failure mode is the argument for
section 6.""",
    ),
    (MD, "## 3. Visual exploration"),
    (
        CODE,
        """plots.plot_sentiment_distribution(tweets["sentiment"])
plots.plot_wordclouds(tweets)
plots.plot_top_words(tweets["cleaned"], top_n=15)
plots.plot_top_words(tweets["cleaned"], top_n=10, ngram_range=(2, 2))
plots.plot_length_by_sentiment(tweets)
None""",
    ),
    (MD, "## 4. Emotion breakdown (NRCLex)"),
    (
        MD,
        """Polarity collapses a lot of distinct reactions onto one axis. A
lexicon of Plutchik emotions separates them: two tweets can both be Negative
while one is angry and the other fearful.""",
    ),
    (
        CODE,
        """emotion_means = emotions_by_sentiment(tweets["cleaned"], tweets["sentiment"])
plots.plot_emotion_heatmap(emotion_means)
emotion_means.round(3)""",
    ),
    (MD, "## 5. Supervised baseline: TF-IDF + Logistic Regression"),
    (
        MD,
        """Trained against the **ground-truth** labels, not TextBlob's output.
Training a model to reproduce another model's labels only measures how
imitable that model is.

The vectoriser sits inside the `Pipeline`, so it is fitted on the training fold
only. Fitting it over the whole dataset before splitting -- as the original
notebook did -- leaks test-set vocabulary and IDF statistics into training and
inflates the score.""",
    ),
    (
        CODE,
        """_, baseline, _ = train_classifier(
    tweets["cleaned"].tolist(), tweets["label"].tolist(), test_size=0.2
)
print(baseline.summary())

import pandas as pd

pd.DataFrame(baseline.confusion, index=baseline.labels, columns=baseline.labels)""",
    ),
    (
        MD,
        """Near-perfect, and that is a fact about the *data*, not the model. Every
row came from one of 24 templates, so a bag of words separates the classes
almost trivially. Section 6 runs the same comparison on real tweets, where the
numbers look very different.""",
    ),
    (MD, "## 6. Transformer comparison (optional)"),
    (
        MD,
        """`cardiffnlp/twitter-roberta-base-sentiment-latest` is RoBERTa fine-tuned
on ~124M tweets. It reads word order and negation, so it handles the
understatement that defeats TextBlob.

This needs the optional extra (`pip install -e ".[transformers]"`) and
downloads about 500 MB on first run. The cell skips itself when the extra is
absent, which is how this notebook stays executable in CI.""",
    ),
    (
        CODE,
        """rows = [{"Model": "textblob", "Accuracy": round(accuracy, 3)}]

try:
    from budget_sentiment.sentiment import TransformerScorer

    scored = score_frame(tweets, TransformerScorer(), prefix="roberta")
    transformer_accuracy = (scored["roberta_label"] == scored["label"]).mean()
    rows.append({"Model": "transformer", "Accuracy": round(transformer_accuracy, 3)})

    flipped = scored[
        (scored["textblob_label"] != scored["label"])
        & (scored["roberta_label"] == scored["label"])
    ]
    print(f"Transformer accuracy: {transformer_accuracy:.1%}")
    print(f"Rows the transformer rescues from TextBlob: {len(flipped)}\\n")
    for _, row in flipped.head(3).iterrows():
        print(f"  truth={row['label']:<9} textblob={row['textblob_label']:<9}")
        print(f"  {row['tweets'][:100]}\\n")
except ImportError as exc:
    print(f"Skipping transformer comparison: {exc}")

pd.DataFrame(rows)""",
    ),
    (
        MD,
        """On this synthetic corpus the transformer reaches ~98% against ground
truth versus TextBlob's ~67%. On **real** tweets (TweetEval's human-labelled
test set, via `scripts/fetch_real_dataset.py`) the same three approaches land
at roughly 0.73 / 0.54 / 0.46 macro-F1 -- much harder, and much more honest.
The README carries both tables.""",
    ),
    (MD, "## 7. The official budget allocation data"),
    (
        MD,
        """The one real dataset in this project. Note that the source file
interleaves ministry totals with per-department rows, so `ministry_totals`
selects only the `Total` rows -- summing the raw column would double count.""",
    ),
    (
        CODE,
        """budget = load_budget(BUDGET)
top = ministry_totals(budget, top_n=10)

plots.plot_budget_ministries(top)
top[["Ministry", "Budget Estimates2023-2024-Total"]]""",
    ),
    (
        MD,
        """## Takeaways

- **Lexicon methods are a first pass, not an answer.** TextBlob misreads a
  third of even this templated corpus, and over half of real tweets. Its
  failures are systematic -- negation and understatement -- not random noise.
- **Evaluate against labels the model did not produce.** The original version
  of this project trained a classifier on TextBlob's own output and reported
  the resulting accuracy, which measured nothing.
- **A saturated benchmark is a data problem.** Both supervised approaches score
  ~1.0 here purely because the text is templated. Reporting that number without
  the caveat would be misleading.
- **Emotion lexicons add a dimension polarity cannot.** Anger and fear are both
  "Negative" but imply very different public reactions to a budget.

Next steps are in the README: real domain data, topic modelling to link
emotions to specific budget measures, and fine-tuning rather than
zero-shot inference.""",
    ),
]


def build() -> dict:
    """Assemble the notebook JSON structure.

    Returns:
        A dict conforming to nbformat 4.5.
    """
    cells = []
    for cell_type, source in CELLS:
        lines = source.split("\n")
        cell = {
            "cell_type": cell_type,
            "metadata": {},
            "source": [line + "\n" for line in lines[:-1]] + [lines[-1]],
        }
        if cell_type == CODE:
            cell["execution_count"] = None
            cell["outputs"] = []
        cells.append(cell)

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> int:
    """Write the notebook to ``notebooks/walkthrough.ipynb``.

    Returns:
        A process exit code.
    """
    target = Path(__file__).resolve().parents[1] / "notebooks" / "walkthrough.ipynb"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(build(), indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {target} ({len(CELLS)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

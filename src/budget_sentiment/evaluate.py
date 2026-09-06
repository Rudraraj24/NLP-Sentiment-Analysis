"""Head-to-head comparison of sentiment approaches against ground truth.

The point of this module is to keep the comparison honest. Scoring TextBlob
against labels that TextBlob itself produced would report perfect accuracy and
mean nothing, so every approach here is measured against an independent
``label`` column, and every approach is measured on the *same* held-out rows.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from budget_sentiment.clean import clean_tweet
from budget_sentiment.sentiment import Scorer, get_scorer
from budget_sentiment.train import DEFAULT_SEED, EvaluationResult, evaluate_predictions

__all__ = ["compare_scorers", "results_to_frame", "results_to_markdown", "score_frame"]


def score_frame(
    frame: pd.DataFrame,
    scorer: Scorer,
    *,
    text_column: str = "tweets",
    prefix: str | None = None,
) -> pd.DataFrame:
    """Add a scorer's label and score columns to a copy of ``frame``.

    Args:
        frame: Input frame containing ``text_column``.
        scorer: Any object satisfying the
            :class:`~budget_sentiment.sentiment.Scorer` protocol.
        text_column: Column holding raw text.
        prefix: Prefix for the output columns. Defaults to ``scorer.name``, so
            a TextBlob scorer writes ``textblob_label`` and ``textblob_score``.

    Returns:
        A copy of ``frame`` with two extra columns.

    Raises:
        KeyError: If ``text_column`` is not present.
    """
    if text_column not in frame.columns:
        raise KeyError(f"Frame has no {text_column!r} column; found {frame.columns.tolist()}")

    prefix = prefix or scorer.name
    results = scorer.score(frame[text_column].astype(str).tolist())

    out = frame.copy()
    out[f"{prefix}_label"] = [r.label for r in results]
    out[f"{prefix}_score"] = [r.score for r in results]
    return out


def compare_scorers(
    frame: pd.DataFrame,
    *,
    text_column: str = "tweets",
    label_column: str = "label",
    scorers: Sequence[str] = ("textblob",),
    include_baseline_classifier: bool = True,
    test_size: float = 0.2,
    seed: int = DEFAULT_SEED,
) -> list[EvaluationResult]:
    """Evaluate several sentiment approaches on one common held-out split.

    A single stratified split is drawn first, and every approach is then scored
    on exactly those held-out rows. The supervised baseline trains on the
    complementary training rows; the unsupervised scorers need no training but
    are still evaluated only on the test rows, so all numbers in the returned
    list are directly comparable.

    Args:
        frame: Data containing ``text_column`` and ``label_column``.
        text_column: Column holding raw text.
        label_column: Column holding ground-truth labels.
        scorers: Names of unsupervised scorers to evaluate, resolved through
            :func:`~budget_sentiment.sentiment.get_scorer`.
        include_baseline_classifier: Whether to also train and score the
            TF-IDF + Logistic Regression baseline.
        test_size: Fraction of rows held out.
        seed: Random state for the split.

    Returns:
        One :class:`~budget_sentiment.train.EvaluationResult` per approach,
        sorted by macro-F1 descending.

    Raises:
        KeyError: If ``label_column`` is absent. Without ground truth there is
            nothing meaningful to compare against.
    """
    from sklearn.model_selection import train_test_split

    if label_column not in frame.columns:
        raise KeyError(
            f"compare_scorers needs a ground-truth {label_column!r} column. "
            f"Found {frame.columns.tolist()}. Scoring a model against labels it "
            f"generated itself would be circular."
        )

    texts = frame[text_column].astype(str).tolist()
    labels = frame[label_column].astype(str).tolist()

    train_idx, test_idx = train_test_split(
        range(len(texts)), test_size=test_size, random_state=seed, stratify=labels
    )
    test_texts = [texts[i] for i in test_idx]
    y_test = [labels[i] for i in test_idx]

    results: list[EvaluationResult] = []

    for name in scorers:
        scorer = get_scorer(name)
        predictions = [r.label for r in scorer.score(test_texts)]
        results.append(evaluate_predictions(y_test, predictions, name=name))

    if include_baseline_classifier:
        from budget_sentiment.train import build_pipeline

        pipeline = build_pipeline(seed=seed)
        pipeline.fit(
            [clean_tweet(texts[i]) for i in train_idx],
            [labels[i] for i in train_idx],
        )
        predictions = list(pipeline.predict([clean_tweet(t) for t in test_texts]))
        results.append(evaluate_predictions(y_test, predictions, name="tfidf+logreg"))

    return sorted(results, key=lambda r: r.macro_f1, reverse=True)


def results_to_frame(results: Sequence[EvaluationResult]) -> pd.DataFrame:
    """Flatten evaluation results into a comparison table.

    Args:
        results: Results to tabulate.

    Returns:
        A frame with one row per approach and columns ``Model``, ``Accuracy``,
        ``Macro F1``, then per-class F1 columns, then ``N``.
    """
    rows = []
    for result in results:
        row = {
            "Model": result.name,
            "Accuracy": round(result.accuracy, 3),
            "Macro F1": round(result.macro_f1, 3),
        }
        for label, metrics in result.per_class.items():
            row[f"F1 ({label})"] = round(float(metrics.get("f1-score", 0.0)), 3)
        row["N"] = result.n_samples
        rows.append(row)
    return pd.DataFrame(rows)


def results_to_markdown(results: Sequence[EvaluationResult]) -> str:
    """Render evaluation results as a GitHub-flavoured Markdown table.

    Args:
        results: Results to tabulate.

    Returns:
        The Markdown table, ready to paste into the README.
    """
    frame = results_to_frame(results)
    header = "| " + " | ".join(frame.columns) + " |"
    divider = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in frame.itertuples(index=False)
    ]
    return "\n".join([header, divider, *body])

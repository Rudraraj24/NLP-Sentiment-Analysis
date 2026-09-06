"""The supervised baseline: TF-IDF features into Logistic Regression.

This module deliberately keeps the vectoriser and the classifier inside a
single scikit-learn :class:`~sklearn.pipeline.Pipeline`. Fitting the vectoriser
on the full dataset before splitting -- as the original notebook did -- leaks
test-set vocabulary and IDF statistics into training, which inflates the
reported accuracy. Wrapping both steps means the split happens on raw text and
the vectoriser only ever sees the training fold.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from budget_sentiment.data import SENTIMENT_LABELS

__all__ = [
    "EvaluationResult",
    "build_pipeline",
    "evaluate_predictions",
    "load_model",
    "save_model",
    "train_classifier",
]

DEFAULT_SEED = 42


@dataclass
class EvaluationResult:
    """Metrics for one set of predictions.

    Attributes:
        name: Human-readable name of whatever produced these predictions.
        accuracy: Overall fraction correct.
        macro_f1: Unweighted mean of per-class F1. Preferred over accuracy for
            the headline number here, because the sentiment classes are
            imbalanced and macro-F1 refuses to let a large easy class paper
            over a small hard one.
        labels: Class labels, in report order.
        per_class: Mapping of label to its precision/recall/f1/support dict.
        confusion: Confusion matrix as a nested list, rows = true labels and
            columns = predicted, ordered to match :attr:`labels`.
        n_samples: Number of predictions scored.
    """

    name: str
    accuracy: float
    macro_f1: float
    labels: list[str]
    per_class: dict[str, dict[str, float]] = field(default_factory=dict)
    confusion: list[list[int]] = field(default_factory=list)
    n_samples: int = 0

    def summary(self) -> str:
        """Return a one-line summary suitable for CLI output.

        Returns:
            A string of the form ``"textblob: accuracy=0.812 macro-F1=0.774 (n=203)"``.
        """
        return (
            f"{self.name}: accuracy={self.accuracy:.3f} "
            f"macro-F1={self.macro_f1:.3f} (n={self.n_samples})"
        )


def build_pipeline(
    *,
    max_features: int = 5000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 1,
    max_iter: int = 1000,
    seed: int = DEFAULT_SEED,
) -> Pipeline:
    """Build the TF-IDF + Logistic Regression pipeline.

    Args:
        max_features: Vocabulary cap for the vectoriser.
        ngram_range: N-gram range to extract. Defaults to unigrams and bigrams,
            which picks up negations like "not convinced" that unigrams alone
            would split apart.
        min_df: Minimum document frequency for a term to be kept.
        max_iter: Solver iteration cap for Logistic Regression.
        seed: Random state for the classifier, for reproducibility.

    Returns:
        An unfitted ``Pipeline`` with steps named ``"tfidf"`` and ``"clf"``.
    """
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=ngram_range,
                    min_df=min_df,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=max_iter,
                    random_state=seed,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def evaluate_predictions(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    name: str = "model",
    labels: Sequence[str] | None = None,
) -> EvaluationResult:
    """Score predictions against ground truth.

    Args:
        y_true: True labels.
        y_pred: Predicted labels, same length and order as ``y_true``.
        name: Name to record on the result.
        labels: Label ordering for the report and confusion matrix. Defaults to
            :data:`~budget_sentiment.data.SENTIMENT_LABELS`, filtered to those
            actually present in either input so that absent classes do not
            contribute spurious zero rows.

    Returns:
        The populated :class:`EvaluationResult`.

    Raises:
        ValueError: If the two sequences differ in length or are empty.
    """
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true and y_pred must be the same length, got {len(y_true)} and {len(y_pred)}"
        )
    if not len(y_true):
        raise ValueError("Cannot evaluate an empty set of predictions.")

    if labels is None:
        present = set(y_true) | set(y_pred)
        labels = [label for label in SENTIMENT_LABELS if label in present]

    labels = list(labels)
    report: dict[str, Any] = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )

    return EvaluationResult(
        name=name,
        accuracy=float(accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        labels=labels,
        per_class={label: report[label] for label in labels if label in report},
        confusion=confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        n_samples=len(y_true),
    )


def train_classifier(
    texts: Sequence[str],
    labels: Sequence[str],
    *,
    test_size: float = 0.2,
    seed: int = DEFAULT_SEED,
    name: str = "tfidf+logreg",
    **pipeline_kwargs: Any,
) -> tuple[Pipeline, EvaluationResult, dict[str, list[str]]]:
    """Fit the baseline classifier and evaluate it on a held-out split.

    Args:
        texts: Cleaned training texts.
        labels: Corresponding labels.
        test_size: Fraction held out for evaluation.
        seed: Random state for the split and the classifier.
        name: Name recorded on the returned :class:`EvaluationResult`.
        **pipeline_kwargs: Forwarded to :func:`build_pipeline`.

    Returns:
        A ``(pipeline, result, split)`` tuple. ``pipeline`` is fitted on the
        training fold; ``result`` scores it on the held-out fold; ``split`` maps
        ``"test_texts"``, ``"y_test"`` and ``"y_pred"`` to lists, so callers can
        run their own analysis or compare a second scorer on the *same* rows.

    Raises:
        ValueError: If the inputs differ in length, or if any class has too few
            examples for a stratified split.

    Examples:
        >>> pipe, result, split = train_classifier(texts, labels)  # doctest: +SKIP
        >>> print(result.summary())  # doctest: +SKIP
    """
    if len(texts) != len(labels):
        raise ValueError(
            f"texts and labels must be the same length, got {len(texts)} and {len(labels)}"
        )

    texts = list(texts)
    labels = list(labels)

    _, counts = np.unique(labels, return_counts=True)
    if counts.min() < 2:
        raise ValueError(
            "Every class needs at least 2 examples for a stratified split; "
            f"smallest class has {int(counts.min())}."
        )

    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=seed, stratify=labels
    )

    pipeline = build_pipeline(seed=seed, **pipeline_kwargs)
    pipeline.fit(x_train, y_train)
    y_pred = list(pipeline.predict(x_test))

    result = evaluate_predictions(y_test, y_pred, name=name)
    split = {"test_texts": list(x_test), "y_test": list(y_test), "y_pred": y_pred}
    return pipeline, result, split


def save_model(pipeline: Pipeline, path: str | Path) -> Path:
    """Persist a fitted pipeline to disk with joblib.

    Args:
        pipeline: The fitted pipeline.
        path: Destination path. Parent directories are created if needed.

    Returns:
        The resolved destination path.
    """
    import joblib

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path


def load_model(path: str | Path) -> Pipeline:
    """Load a pipeline previously written by :func:`save_model`.

    Args:
        path: Path to the joblib file.

    Returns:
        The deserialised pipeline.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    import joblib

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No saved model at {path}")
    return joblib.load(path)

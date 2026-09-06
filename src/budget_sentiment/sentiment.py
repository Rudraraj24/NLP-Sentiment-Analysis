"""Pluggable sentiment scorers.

Every scorer implements the same :class:`Scorer` protocol -- ``score(texts)``
returning one :class:`SentimentResult` per input -- so the rule-based and
transformer backends are drop-in substitutes for one another in the CLI, the
evaluation harness and the notebook.

Two backends ship here:

- :class:`TextBlobScorer`: fast, dependency-light, no training. Reproduces the
  original notebook's labelling exactly at default settings.
- :class:`TransformerScorer`: a fine-tuned Twitter RoBERTa model. Far better on
  informal, hashtag-heavy text, at the cost of a large optional dependency.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from budget_sentiment.clean import clean_tweet, preprocess_for_transformer

__all__ = [
    "NEGATIVE",
    "NEUTRAL",
    "POSITIVE",
    "Scorer",
    "SentimentResult",
    "TextBlobScorer",
    "TransformerScorer",
    "get_scorer",
]

POSITIVE = "Positive"
NEUTRAL = "Neutral"
NEGATIVE = "Negative"

DEFAULT_TRANSFORMER_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
"""Default HuggingFace checkpoint for :class:`TransformerScorer`."""


@dataclass(frozen=True)
class SentimentResult:
    """A single scored text.

    Attributes:
        label: One of ``"Positive"``, ``"Neutral"`` or ``"Negative"``.
        score: The backend's continuous signal. For :class:`TextBlobScorer`
            this is TextBlob polarity in ``[-1, 1]``. For
            :class:`TransformerScorer` it is the softmax confidence of the
            winning class in ``[0, 1]``. The two are **not** comparable across
            backends -- compare labels, not scores.
    """

    label: str
    score: float


@runtime_checkable
class Scorer(Protocol):
    """The interface every sentiment backend implements."""

    name: str

    def score(self, texts: Sequence[str]) -> list[SentimentResult]:
        """Score a batch of raw texts.

        Args:
            texts: Raw, uncleaned texts. Each scorer applies whatever
                preprocessing its own model expects.

        Returns:
            One :class:`SentimentResult` per input, in the same order.
        """
        ...


class TextBlobScorer:
    """Rule-based sentiment via TextBlob's polarity lexicon.

    Args:
        threshold: Absolute polarity below which a text is called Neutral. The
            default of ``0.0`` means "only exactly-zero polarity is Neutral",
            which reproduces the original notebook. Raising it to around
            ``0.05`` gives a more honest Neutral band, since TextBlob assigns
            tiny non-zero polarity to plenty of purely factual sentences.
        clean: Whether to run :func:`~budget_sentiment.clean.clean_tweet` on
            each text first.

    Attributes:
        name: Always ``"textblob"``.
    """

    name = "textblob"

    def __init__(self, *, threshold: float = 0.0, clean: bool = True) -> None:
        if threshold < 0:
            raise ValueError(f"threshold must be non-negative, got {threshold}")
        self.threshold = threshold
        self.clean = clean

    def score(self, texts: Sequence[str]) -> list[SentimentResult]:
        """Score texts by TextBlob polarity. See :meth:`Scorer.score`."""
        from textblob import TextBlob

        results: list[SentimentResult] = []
        for text in texts:
            prepared = clean_tweet(text) if self.clean else str(text)
            polarity = float(TextBlob(prepared).sentiment.polarity)
            if polarity > self.threshold:
                label = POSITIVE
            elif polarity < -self.threshold:
                label = NEGATIVE
            else:
                label = NEUTRAL
            results.append(SentimentResult(label=label, score=polarity))
        return results


class TransformerScorer:
    """Sentiment via a fine-tuned Twitter RoBERTa classifier.

    Requires the optional ``transformers`` extra::

        pip install -e ".[transformers]"

    The model is downloaded from the HuggingFace Hub on first use (roughly
    500 MB) and cached locally thereafter. Loading is deferred until the first
    :meth:`score` call, so constructing this object stays cheap and safe to do
    at import time even without the extra installed.

    Args:
        model_name: HuggingFace checkpoint to load.
        batch_size: Number of texts per forward pass.
        device: Torch device string such as ``"cpu"`` or ``"cuda"``. Defaults
            to CUDA when it is available, otherwise CPU.

    Attributes:
        name: Always ``"transformer"``.
    """

    name = "transformer"

    def __init__(
        self,
        model_name: str = DEFAULT_TRANSFORMER_MODEL,
        *,
        batch_size: int = 32,
        device: str | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self._model = None
        self._tokenizer = None
        self._torch = None
        self._label_map: dict[int, str] = {}

    def _load(self) -> None:
        """Load the tokenizer and model on first use, and resolve label order.

        Raises:
            ImportError: If the optional ``transformers`` extra is missing.
        """
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - only hit without the extra
            raise ImportError(
                "TransformerScorer needs the optional 'transformers' extra. "
                'Install it with:  pip install -e ".[transformers]"'
            ) from exc

        self._torch = torch
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.to(self.device)
        self._model.eval()

        # Checkpoints differ: the '-latest' models name their classes
        # negative/neutral/positive, while the original ones emit LABEL_0..2 in
        # that same order. Handle both rather than assuming either.
        canonical = {
            "negative": NEGATIVE,
            "neutral": NEUTRAL,
            "positive": POSITIVE,
            "label_0": NEGATIVE,
            "label_1": NEUTRAL,
            "label_2": POSITIVE,
        }
        self._label_map = {
            index: canonical.get(str(raw).lower().strip(), NEUTRAL)
            for index, raw in self._model.config.id2label.items()
        }

    def score(self, texts: Sequence[str]) -> list[SentimentResult]:
        """Score texts with the transformer. See :meth:`Scorer.score`."""
        self._load()
        torch = self._torch

        prepared = [preprocess_for_transformer(t) for t in texts]
        results: list[SentimentResult] = []

        for start in range(0, len(prepared), self.batch_size):
            batch = prepared[start : start + self.batch_size]
            encoded = self._tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            ).to(self.device)

            with torch.no_grad():
                logits = self._model(**encoded).logits

            probabilities = torch.softmax(logits, dim=-1)
            confidences, predictions = probabilities.max(dim=-1)

            for prediction, confidence in zip(
                predictions.tolist(), confidences.tolist(), strict=True
            ):
                results.append(
                    SentimentResult(
                        label=self._label_map.get(prediction, NEUTRAL),
                        score=float(confidence),
                    )
                )

        return results


def get_scorer(name: str, **kwargs: object) -> Scorer:
    """Construct a scorer by name.

    Args:
        name: ``"textblob"`` or ``"transformer"``.
        **kwargs: Forwarded to the selected scorer's constructor.

    Returns:
        The constructed scorer.

    Raises:
        ValueError: If ``name`` is not a known backend.

    Examples:
        >>> get_scorer("textblob").name
        'textblob'
    """
    backends = {"textblob": TextBlobScorer, "transformer": TransformerScorer}
    try:
        factory = backends[name.lower()]
    except KeyError:
        raise ValueError(f"Unknown scorer {name!r}. Available: {sorted(backends)}") from None
    return factory(**kwargs)  # type: ignore[arg-type]

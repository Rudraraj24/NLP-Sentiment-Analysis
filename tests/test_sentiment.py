"""Tests for the sentiment scorers.

The transformer tests are marked ``slow`` because they download roughly 500 MB
from the HuggingFace Hub on first run. Deselect them with ``-m "not slow"``,
which is what CI does.
"""

from __future__ import annotations

import pytest

from budget_sentiment.sentiment import (
    NEGATIVE,
    NEUTRAL,
    POSITIVE,
    Scorer,
    SentimentResult,
    TextBlobScorer,
    TransformerScorer,
    get_scorer,
)

LABELS = {POSITIVE, NEUTRAL, NEGATIVE}


class TestGetScorer:
    """Behaviour of :func:`get_scorer`."""

    @pytest.mark.parametrize(("name", "expected"), [("textblob", "textblob"),
                                                    ("TextBlob", "textblob"),
                                                    ("transformer", "transformer")])
    def test_resolves_known_backends(self, name: str, expected: str) -> None:
        assert get_scorer(name).name == expected

    def test_unknown_backend_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown scorer"):
            get_scorer("vader")

    def test_forwards_kwargs(self) -> None:
        scorer = get_scorer("textblob", threshold=0.1)
        assert scorer.threshold == pytest.approx(0.1)

    def test_backends_satisfy_the_protocol(self) -> None:
        assert isinstance(get_scorer("textblob"), Scorer)
        assert isinstance(get_scorer("transformer"), Scorer)


class TestTextBlobScorer:
    """Behaviour of :class:`TextBlobScorer`."""

    def test_obvious_polarity(self) -> None:
        scorer = TextBlobScorer()
        results = scorer.score(
            [
                "This budget is excellent and wonderful.",
                "This budget is terrible and awful.",
                "The finance minister presented the budget.",
            ]
        )
        assert [r.label for r in results] == [POSITIVE, NEGATIVE, NEUTRAL]

    def test_returns_one_result_per_input(self) -> None:
        texts = ["good", "bad", "the", "excellent news", ""]
        assert len(TextBlobScorer().score(texts)) == len(texts)

    def test_results_are_the_expected_type(self) -> None:
        result = TextBlobScorer().score(["great budget"])[0]
        assert isinstance(result, SentimentResult)
        assert result.label in LABELS
        assert -1.0 <= result.score <= 1.0

    def test_empty_batch_returns_empty_list(self) -> None:
        assert TextBlobScorer().score([]) == []

    def test_empty_string_is_neutral(self) -> None:
        assert TextBlobScorer().score([""])[0].label == NEUTRAL

    def test_handles_noisy_raw_input(self) -> None:
        # Scorers take raw text and clean internally, so URLs and mentions
        # must not leak into the polarity computation.
        result = TextBlobScorer().score(["@FinMin excellent budget https://t.co/x #Budget2023"])[0]
        assert result.label == POSITIVE

    def test_threshold_widens_the_neutral_band(self) -> None:
        text = "The scheme is fine."
        strict = TextBlobScorer(threshold=0.0).score([text])[0]
        lenient = TextBlobScorer(threshold=0.9).score([text])[0]
        assert lenient.label == NEUTRAL
        # The underlying polarity is identical; only the banding changed.
        assert strict.score == pytest.approx(lenient.score)

    def test_negative_threshold_rejected(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            TextBlobScorer(threshold=-0.1)

    def test_is_deterministic(self) -> None:
        texts = ["a great and wonderful budget", "a dreadful budget"]
        assert TextBlobScorer().score(texts) == TextBlobScorer().score(texts)

    def test_clean_can_be_disabled(self) -> None:
        scorer = TextBlobScorer(clean=False)
        assert scorer.score(["This budget is excellent!"])[0].label == POSITIVE


class TestTransformerScorerWithoutDownloading:
    """Checks that need no model weights."""

    def test_construction_is_lazy(self) -> None:
        # Constructing must not import torch or touch the network, so the
        # class stays importable when the optional extra is absent.
        scorer = TransformerScorer()
        assert scorer._model is None
        assert scorer.name == "transformer"

    def test_invalid_batch_size_rejected(self) -> None:
        with pytest.raises(ValueError, match="batch_size"):
            TransformerScorer(batch_size=0)

    def test_default_checkpoint_is_a_twitter_model(self) -> None:
        assert "twitter" in TransformerScorer().model_name


@pytest.fixture(scope="module")
def scorer() -> TransformerScorer:
    """A CPU transformer scorer, loaded once per module."""
    pytest.importorskip("transformers")
    pytest.importorskip("torch")
    return TransformerScorer(device="cpu")


@pytest.mark.slow
class TestTransformerScorer:
    """Behaviour of :class:`TransformerScorer`. Downloads model weights."""

    def test_obvious_polarity(self, scorer: TransformerScorer) -> None:
        results = scorer.score(
            [
                "Really happy with the new tax slabs, great budget!",
                "Absolutely disgusted by this budget, total betrayal.",
                "The finance minister will present the budget at 11am.",
            ]
        )
        assert [r.label for r in results] == [POSITIVE, NEGATIVE, NEUTRAL]

    def test_returns_one_result_per_input(self, scorer: TransformerScorer) -> None:
        texts = ["good budget", "bad budget", "a budget"]
        assert len(scorer.score(texts)) == len(texts)

    def test_scores_are_probabilities(self, scorer: TransformerScorer) -> None:
        for result in scorer.score(["great budget", "awful budget"]):
            assert 0.0 <= result.score <= 1.0

    def test_labels_are_canonical(self, scorer: TransformerScorer) -> None:
        # Guards the LABEL_0/1/2 mapping: a wrong mapping would silently
        # produce labels that never match the ground-truth vocabulary.
        assert {r.label for r in scorer.score(["good", "bad", "the"])} <= LABELS

    def test_batching_does_not_change_results(self, scorer: TransformerScorer) -> None:
        texts = ["great budget", "awful budget", "a neutral statement", "wonderful news"]
        big = scorer.score(texts)
        small = TransformerScorer(device="cpu", batch_size=1).score(texts)
        assert [r.label for r in big] == [r.label for r in small]

    def test_empty_batch_returns_empty_list(self, scorer: TransformerScorer) -> None:
        assert scorer.score([]) == []

    def test_beats_textblob_on_understated_negativity(
        self, scorer: TransformerScorer
    ) -> None:
        # The motivating example from the sample data: TextBlob reads this as
        # Positive (the word "honestly" carries positive polarity), while the
        # transformer reads the sentence.
        text = "does nothing for the middle class, honestly a letdown this year."
        assert TextBlobScorer().score([text])[0].label == POSITIVE
        assert scorer.score([text])[0].label == NEGATIVE

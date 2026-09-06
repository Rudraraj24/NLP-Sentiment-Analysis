"""Tests for lexicon-based emotion scoring."""

from __future__ import annotations

import pytest

from budget_sentiment.emotions import EMOTIONS, emotion_frame, emotion_scores, emotions_by_sentiment


class TestEmotionScores:
    """Behaviour of :func:`emotion_scores`."""

    def test_returns_all_eight_emotions(self) -> None:
        scores = emotion_scores("I am angry and afraid about this budget")
        assert set(scores) == set(EMOTIONS)

    def test_scores_are_frequencies(self) -> None:
        for value in emotion_scores("joyful trust and happy anticipation").values():
            assert 0.0 <= value <= 1.0

    def test_detects_the_obvious_emotion(self) -> None:
        scores = emotion_scores("anger rage furious outrage")
        assert scores["anger"] > 0.0

    @pytest.mark.parametrize("text", ["", "   ", "zzzz qqqq"])
    def test_degenerate_input_is_all_zeros(self, text: str) -> None:
        assert set(emotion_scores(text).values()) == {0.0}

    def test_is_deterministic(self) -> None:
        text = "delighted and hopeful about the tax relief"
        assert emotion_scores(text) == emotion_scores(text)


class TestEmotionFrame:
    """Behaviour of :func:`emotion_frame`."""

    def test_one_row_per_text_and_one_column_per_emotion(self) -> None:
        frame = emotion_frame(["angry budget", "joyful budget", ""])
        assert frame.shape == (3, len(EMOTIONS))
        assert frame.columns.tolist() == list(EMOTIONS)

    def test_empty_input_yields_empty_frame(self) -> None:
        assert emotion_frame([]).empty


class TestEmotionsBySentiment:
    """Behaviour of :func:`emotions_by_sentiment`."""

    def test_indexed_by_sentiment_class(self) -> None:
        means = emotions_by_sentiment(
            ["joyful and happy", "angry and afraid", "delighted"],
            ["Positive", "Negative", "Positive"],
        )
        assert set(means.index) == {"Positive", "Negative"}
        assert means.columns.tolist() == list(EMOTIONS)

    def test_values_are_means_in_range(self) -> None:
        means = emotions_by_sentiment(["joyful", "happy"], ["Positive", "Positive"])
        assert ((means >= 0.0) & (means <= 1.0)).all().all()

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            emotions_by_sentiment(["a", "b"], ["Positive"])

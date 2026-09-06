"""Tests for the scorer comparison harness."""

from __future__ import annotations

import pandas as pd
import pytest

from budget_sentiment.evaluate import (
    compare_scorers,
    results_to_frame,
    results_to_markdown,
    score_frame,
)
from budget_sentiment.sentiment import TextBlobScorer
from budget_sentiment.train import evaluate_predictions


class TestScoreFrame:
    """Behaviour of :func:`score_frame`."""

    def test_adds_prefixed_columns(self, tiny_frame: pd.DataFrame) -> None:
        scored = score_frame(tiny_frame, TextBlobScorer())
        assert "textblob_label" in scored.columns
        assert "textblob_score" in scored.columns

    def test_does_not_mutate_the_input(self, tiny_frame: pd.DataFrame) -> None:
        before = tiny_frame.columns.tolist()
        score_frame(tiny_frame, TextBlobScorer())
        assert tiny_frame.columns.tolist() == before

    def test_preserves_row_count_and_original_columns(self, tiny_frame: pd.DataFrame) -> None:
        scored = score_frame(tiny_frame, TextBlobScorer())
        assert len(scored) == len(tiny_frame)
        assert set(tiny_frame.columns) <= set(scored.columns)

    def test_custom_prefix(self, tiny_frame: pd.DataFrame) -> None:
        scored = score_frame(tiny_frame, TextBlobScorer(), prefix="rule")
        assert "rule_label" in scored.columns

    def test_missing_text_column_raises(self, tiny_frame: pd.DataFrame) -> None:
        with pytest.raises(KeyError, match="no 'body' column"):
            score_frame(tiny_frame, TextBlobScorer(), text_column="body")


class TestCompareScorers:
    """Behaviour of :func:`compare_scorers`."""

    @pytest.fixture
    def results(self, sample_csv):
        from budget_sentiment.data import load_tweets

        return compare_scorers(load_tweets(sample_csv), scorers=["textblob"])

    def test_returns_one_result_per_approach(self, results) -> None:
        assert {r.name for r in results} == {"textblob", "tfidf+logreg"}

    def test_all_approaches_share_one_test_set(self, results) -> None:
        # The whole point of the harness: identical n means identical rows,
        # so the numbers are comparable rather than merely adjacent.
        assert len({r.n_samples for r in results}) == 1

    def test_sorted_by_macro_f1_descending(self, results) -> None:
        scores = [r.macro_f1 for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_metrics_are_in_range(self, results) -> None:
        for result in results:
            assert 0.0 <= result.accuracy <= 1.0
            assert 0.0 <= result.macro_f1 <= 1.0

    def test_textblob_is_not_perfect_on_ground_truth(self, results) -> None:
        # The regression this guards against is the circular evaluation the
        # original notebook had: scoring TextBlob against TextBlob's own labels
        # would give exactly 1.0 and mean nothing.
        textblob = next(r for r in results if r.name == "textblob")
        assert textblob.accuracy < 1.0

    def test_baseline_can_be_skipped(self, sample_csv) -> None:
        from budget_sentiment.data import load_tweets

        results = compare_scorers(
            load_tweets(sample_csv), scorers=["textblob"], include_baseline_classifier=False
        )
        assert [r.name for r in results] == ["textblob"]

    def test_missing_labels_raise(self, tiny_frame: pd.DataFrame) -> None:
        with pytest.raises(KeyError, match="ground-truth"):
            compare_scorers(tiny_frame.drop(columns=["label"]))

    def test_is_reproducible(self, sample_csv) -> None:
        from budget_sentiment.data import load_tweets

        frame = load_tweets(sample_csv)
        first = compare_scorers(frame, scorers=["textblob"], seed=3)
        second = compare_scorers(frame, scorers=["textblob"], seed=3)
        assert [r.accuracy for r in first] == [r.accuracy for r in second]


class TestResultRendering:
    """Behaviour of :func:`results_to_frame` and :func:`results_to_markdown`."""

    @pytest.fixture
    def results(self):
        truth = ["Positive", "Negative", "Neutral", "Positive"]
        return [
            evaluate_predictions(truth, truth, name="perfect"),
            evaluate_predictions(truth, ["Negative", "Positive", "Neutral", "Positive"],
                                 name="imperfect"),
        ]

    def test_frame_has_one_row_per_result(self, results) -> None:
        frame = results_to_frame(results)
        assert len(frame) == 2
        assert frame["Model"].tolist() == ["perfect", "imperfect"]

    def test_frame_has_expected_columns(self, results) -> None:
        frame = results_to_frame(results)
        for column in ("Model", "Accuracy", "Macro F1", "N"):
            assert column in frame.columns

    def test_markdown_is_a_valid_table(self, results) -> None:
        table = results_to_markdown(results).splitlines()
        assert table[1].startswith("|---")
        # Header, divider, then one row per result.
        assert len(table) == 4
        assert all(line.startswith("|") and line.endswith("|") for line in table)

    def test_markdown_column_counts_are_consistent(self, results) -> None:
        counts = {line.count("|") for line in results_to_markdown(results).splitlines()}
        assert len(counts) == 1

    def test_empty_results_do_not_crash(self) -> None:
        assert results_to_frame([]).empty

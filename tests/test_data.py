"""Tests for dataset loading and schema validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from budget_sentiment.data import (
    BUDGET_TOTAL_COLUMN,
    SENTIMENT_LABELS,
    SchemaError,
    load_budget,
    load_tweets,
    ministry_totals,
)


class TestLoadTweets:
    """Behaviour of :func:`load_tweets`."""

    def test_loads_the_sample_dataset(self, sample_csv: Path) -> None:
        frame = load_tweets(sample_csv)
        assert len(frame) > 0
        assert "tweets" in frame.columns

    def test_carries_labels_when_present(self, tiny_csv: Path) -> None:
        frame = load_tweets(tiny_csv)
        assert "label" in frame.columns
        assert set(frame["label"]) <= set(SENTIMENT_LABELS)

    def test_works_without_a_label_column(self, tmp_path: Path) -> None:
        path = tmp_path / "unlabelled.csv"
        pd.DataFrame({"tweets": ["a tweet", "another"]}).to_csv(path, index=False)
        frame = load_tweets(path)
        assert frame.columns.tolist() == ["tweets"]

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_tweets(tmp_path / "nope.csv")

    def test_missing_text_column_raises_schema_error(self, tmp_path: Path) -> None:
        path = tmp_path / "wrong.csv"
        pd.DataFrame({"body": ["a"]}).to_csv(path, index=False)
        with pytest.raises(SchemaError, match="no 'tweets' column"):
            load_tweets(path)

    def test_custom_text_column(self, tmp_path: Path) -> None:
        path = tmp_path / "custom.csv"
        pd.DataFrame({"body": ["a tweet"]}).to_csv(path, index=False)
        assert load_tweets(path, text_column="body").columns.tolist() == ["body"]

    def test_invalid_label_values_raise(self, tmp_path: Path) -> None:
        path = tmp_path / "badlabels.csv"
        pd.DataFrame({"tweets": ["a"], "label": ["VERY_GOOD"]}).to_csv(path, index=False)
        with pytest.raises(SchemaError, match="unexpected values"):
            load_tweets(path)

    def test_blank_rows_are_dropped(self, tmp_path: Path) -> None:
        path = tmp_path / "blanks.csv"
        pd.DataFrame({"tweets": ["real tweet", "", "   ", None]}).to_csv(path, index=False)
        frame = load_tweets(path)
        assert len(frame) == 1
        assert list(frame.index) == [0]

    def test_all_blank_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "allblank.csv"
        pd.DataFrame({"tweets": ["", "  "]}).to_csv(path, index=False)
        with pytest.raises(SchemaError, match="no usable rows"):
            load_tweets(path)

    def test_dropna_can_be_disabled(self, tmp_path: Path) -> None:
        path = tmp_path / "blanks.csv"
        pd.DataFrame({"tweets": ["real", ""]}).to_csv(path, index=False)
        assert len(load_tweets(path, dropna=False)) == 2


class TestLoadBudget:
    """Behaviour of :func:`load_budget`."""

    def test_loads_the_official_dataset(self, budget_csv: Path) -> None:
        frame = load_budget(budget_csv)
        assert BUDGET_TOTAL_COLUMN in frame.columns
        assert len(frame) > 0

    def test_strips_whitespace_from_labels(self, budget_csv: Path) -> None:
        frame = load_budget(budget_csv)
        for column in ("Ministry", "Ministry/Demand"):
            assert (frame[column] == frame[column].str.strip()).all()

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_budget(tmp_path / "nope.csv")

    def test_missing_columns_raise_schema_error(self, tmp_path: Path) -> None:
        path = tmp_path / "wrong.csv"
        pd.DataFrame({"Ministry": ["X"]}).to_csv(path, index=False)
        with pytest.raises(SchemaError, match="missing expected columns"):
            load_budget(path)


class TestMinistryTotals:
    """Behaviour of :func:`ministry_totals`."""

    def test_selects_only_total_rows(self, budget_csv: Path) -> None:
        totals = ministry_totals(load_budget(budget_csv), top_n=None)
        assert (totals["Ministry/Demand"] == "Total").all()

    def test_sorted_descending(self, budget_csv: Path) -> None:
        totals = ministry_totals(load_budget(budget_csv), top_n=None)
        values = totals[BUDGET_TOTAL_COLUMN].tolist()
        assert values == sorted(values, reverse=True)

    def test_respects_top_n(self, budget_csv: Path) -> None:
        assert len(ministry_totals(load_budget(budget_csv), top_n=5)) == 5

    def test_finance_is_the_largest_allocation(self, budget_csv: Path) -> None:
        # A sanity check on the real data: Finance dwarfs every other ministry
        # because it carries interest payments, transfers to states and pensions.
        top = ministry_totals(load_budget(budget_csv), top_n=1)
        assert "Finance" in top.loc[0, "Ministry"]

    def test_does_not_double_count_departments(self, budget_csv: Path) -> None:
        # Each ministry contributes exactly one row, so summing the result is
        # safe; summing the raw file would count departments twice.
        totals = ministry_totals(load_budget(budget_csv), top_n=None)
        assert totals["Ministry"].is_unique

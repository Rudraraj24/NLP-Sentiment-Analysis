"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Absolute path to the repository root."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def sample_csv(repo_root: Path) -> Path:
    """Path to the checked-in synthetic tweet dataset."""
    path = repo_root / "sample_budget_tweets.csv"
    if not path.exists():
        pytest.skip("sample_budget_tweets.csv missing; run scripts/generate_sample_data.py")
    return path


@pytest.fixture(scope="session")
def budget_csv(repo_root: Path) -> Path:
    """Path to the official ministry-wise budget allocation CSV."""
    path = repo_root / "MRFS_1_Union_Budget.csv"
    if not path.exists():
        pytest.skip("MRFS_1_Union_Budget.csv missing")
    return path


@pytest.fixture
def tiny_frame() -> pd.DataFrame:
    """A small in-memory labelled dataset.

    Every class has enough rows for a stratified split at ``test_size=0.25``,
    and the wording is unambiguous enough that a lexicon scorer should mostly
    agree with the labels.
    """
    rows = [
        ("This budget is excellent and I am delighted with the tax relief.", "Positive"),
        ("Wonderful news, a truly great and happy announcement for farmers.", "Positive"),
        ("Fantastic capex push, I love this brilliant plan.", "Positive"),
        ("Superb move, this is a very good and helpful budget.", "Positive"),
        ("This budget is terrible and I am deeply disappointed.", "Negative"),
        ("Awful decision, a horrible and painful outcome for the poor.", "Negative"),
        ("Dreadful allocation, this is a bad and sad failure.", "Negative"),
        ("Worst budget ever, an ugly and disgusting betrayal.", "Negative"),
        ("The finance minister presented the budget in parliament today.", "Neutral"),
        ("The document lists allocations by ministry and department.", "Neutral"),
        ("The session began at eleven in the morning.", "Neutral"),
        ("The report contains tables of revenue and capital figures.", "Neutral"),
    ]
    return pd.DataFrame(rows, columns=["tweets", "label"])


@pytest.fixture
def tiny_csv(tiny_frame: pd.DataFrame, tmp_path: Path) -> Path:
    """``tiny_frame`` written to a temporary CSV."""
    path = tmp_path / "tiny.csv"
    tiny_frame.to_csv(path, index=False)
    return path

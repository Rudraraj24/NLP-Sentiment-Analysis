"""Dataset loading and schema validation.

Both datasets in this project have quirks worth encapsulating rather than
rediscovering at every call site: the tweet CSV may or may not carry ground
truth labels, and the official budget CSV is Latin-1 encoded with a nested
ministry/department layout.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

__all__ = [
    "BUDGET_TOTAL_COLUMN",
    "LABEL_COLUMN",
    "SENTIMENT_LABELS",
    "TEXT_COLUMN",
    "SchemaError",
    "load_budget",
    "load_tweets",
    "ministry_totals",
]

TEXT_COLUMN = "tweets"
"""Default name of the raw-text column in the tweet CSV."""

LABEL_COLUMN = "label"
"""Default name of the optional ground-truth column in the tweet CSV."""

SENTIMENT_LABELS: tuple[str, str, str] = ("Positive", "Neutral", "Negative")
"""Canonical label set, in the display order used across plots and reports."""

BUDGET_TOTAL_COLUMN = "Budget Estimates2023-2024-Total"
"""Column holding each row's total allocation, in crore rupees."""


class SchemaError(ValueError):
    """Raised when an input file loads but lacks the columns the pipeline needs."""


def load_tweets(
    path: str | Path,
    *,
    text_column: str = TEXT_COLUMN,
    label_column: str = LABEL_COLUMN,
    dropna: bool = True,
) -> pd.DataFrame:
    """Load a tweet CSV and validate that it has a usable text column.

    Args:
        path: Path to a CSV file.
        text_column: Name of the column holding raw tweet text.
        label_column: Name of the optional ground-truth column. If present it
            is validated against :data:`SENTIMENT_LABELS` and carried through;
            if absent, the returned frame simply has no label column.
        dropna: Drop rows whose text is missing or blank after stripping.

    Returns:
        A ``DataFrame`` with a ``RangeIndex``, guaranteed to contain
        ``text_column`` as ``object`` dtype, plus ``label_column`` if the file
        had one.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        SchemaError: If ``text_column`` is absent, if the file has no rows, or
            if a present label column contains values outside
            :data:`SENTIMENT_LABELS`.

    Examples:
        >>> load_tweets("sample_budget_tweets.csv").columns.tolist()
        ['tweets', 'label']
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Tweet CSV not found: {path}")

    frame = pd.read_csv(path)

    if text_column not in frame.columns:
        raise SchemaError(
            f"{path} has no {text_column!r} column. Found: {frame.columns.tolist()}. "
            f"Pass text_column=... if your file names it differently."
        )

    keep = [text_column]
    if label_column in frame.columns:
        unexpected = set(frame[label_column].dropna().unique()) - set(SENTIMENT_LABELS)
        if unexpected:
            raise SchemaError(
                f"{path} column {label_column!r} contains unexpected values "
                f"{sorted(unexpected)}; expected only {list(SENTIMENT_LABELS)}."
            )
        keep.append(label_column)

    frame = frame[keep].copy()
    frame[text_column] = frame[text_column].astype("object")

    if dropna:
        blank = frame[text_column].isna() | (
            frame[text_column].astype(str).str.strip() == ""
        )
        frame = frame.loc[~blank]

    if frame.empty:
        raise SchemaError(f"{path} contains no usable rows in column {text_column!r}.")

    return frame.reset_index(drop=True)


def load_budget(path: str | Path, *, encoding: str = "ISO-8859-1") -> pd.DataFrame:
    """Load the official ministry-wise Union Budget allocation CSV.

    The published file is Latin-1 encoded (it contains rupee and en-dash
    characters that are invalid UTF-8), hence the non-default ``encoding``.

    Args:
        path: Path to ``MRFS_1_Union_Budget.csv`` or an equivalent export.
        encoding: Text encoding to read with.

    Returns:
        The budget table with whitespace stripped from the ``Ministry`` and
        ``Ministry/Demand`` label columns.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        SchemaError: If the expected ministry or total-allocation columns are
            missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Budget CSV not found: {path}")

    frame = pd.read_csv(path, encoding=encoding)

    required = {"Ministry", "Ministry/Demand", BUDGET_TOTAL_COLUMN}
    missing = required - set(frame.columns)
    if missing:
        raise SchemaError(f"{path} is missing expected columns: {sorted(missing)}")

    for column in ("Ministry", "Ministry/Demand"):
        frame[column] = frame[column].astype(str).str.strip()

    return frame


def ministry_totals(budget: pd.DataFrame, *, top_n: int | None = 10) -> pd.DataFrame:
    """Extract per-ministry totals from the nested budget table.

    The source file interleaves two row types: a ``Total`` row per ministry and
    one row per constituent department. Summing the raw column would therefore
    double count, so this selects only the ``Total`` rows.

    Args:
        budget: A frame as returned by :func:`load_budget`.
        top_n: Return only the ``top_n`` largest ministries, or all of them if
            ``None``.

    Returns:
        A frame of ministry-level rows sorted by total allocation descending,
        with a fresh ``RangeIndex``.
    """
    totals = budget.loc[budget["Ministry/Demand"].eq("Total")]
    totals = totals.sort_values(BUDGET_TOTAL_COLUMN, ascending=False)
    if top_n is not None:
        totals = totals.head(top_n)
    return totals.reset_index(drop=True)

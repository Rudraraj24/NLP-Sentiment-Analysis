"""Figures from the analysis, as reusable functions.

Every function returns a Matplotlib ``Figure`` rather than calling ``show()``,
so the same code serves the notebook (which renders the returned figure) and
the CLI (which saves it to disk).

Plotting dependencies are optional. Importing this module is always safe; the
imports happen inside the functions, and :func:`require_viz` raises a clear
message if the extra is missing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

from budget_sentiment.data import BUDGET_TOTAL_COLUMN, SENTIMENT_LABELS

if TYPE_CHECKING:  # pragma: no cover
    from matplotlib.figure import Figure

__all__ = [
    "plot_budget_ministries",
    "plot_emotion_heatmap",
    "plot_length_by_sentiment",
    "plot_sentiment_distribution",
    "plot_top_words",
    "plot_wordclouds",
    "require_viz",
]

_INSTALL_HINT = 'Plotting needs the optional viz extra:  pip install -e ".[viz]"'


def require_viz() -> tuple[Any, Any]:
    """Import the plotting stack, with an actionable error if it is absent.

    Returns:
        A ``(pyplot, seaborn)`` tuple.

    Raises:
        ImportError: If Matplotlib or seaborn are not installed.
    """
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError as exc:  # pragma: no cover - only hit without the extra
        raise ImportError(_INSTALL_HINT) from exc

    sns.set_theme(style="whitegrid")
    return plt, sns


def plot_sentiment_distribution(
    sentiments: pd.Series,
    *,
    title: str = "Sentiment Distribution -- Union Budget 2023 Tweets",
) -> Figure:
    """Bar chart of how many texts fall into each sentiment class.

    Args:
        sentiments: Series of sentiment labels.
        title: Figure title.

    Returns:
        The Matplotlib figure.
    """
    plt, sns = require_viz()

    order = [label for label in SENTIMENT_LABELS if label in set(sentiments)]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.countplot(
        x=sentiments, order=order, hue=sentiments, palette="pastel", legend=False, ax=ax
    )
    ax.set_title(title)
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Number of Tweets")
    fig.tight_layout()
    return fig


def plot_wordclouds(
    frame: pd.DataFrame,
    *,
    text_column: str = "cleaned",
    sentiment_column: str = "sentiment",
    sentiments: tuple[str, str] = ("Positive", "Negative"),
) -> Figure:
    """Side-by-side word clouds for two sentiment classes.

    Args:
        frame: Frame containing cleaned text and sentiment labels.
        text_column: Column holding cleaned text.
        sentiment_column: Column holding sentiment labels.
        sentiments: The two classes to render.

    Returns:
        The Matplotlib figure. A class with no matching text renders as an
        empty panel with an explanatory title rather than raising.

    Raises:
        ImportError: If the ``wordcloud`` package is not installed.
    """
    plt, _ = require_viz()
    try:
        from wordcloud import WordCloud
    except ImportError as exc:  # pragma: no cover - only hit without the extra
        raise ImportError(_INSTALL_HINT) from exc

    fig, axes = plt.subplots(1, len(sentiments), figsize=(14, 5))
    colormaps = {"Positive": "Greens", "Negative": "Reds", "Neutral": "Blues"}

    for ax, sentiment in zip(axes, sentiments, strict=True):
        text = " ".join(frame.loc[frame[sentiment_column] == sentiment, text_column].astype(str))
        ax.axis("off")
        if not text.strip():
            ax.set_title(f"No {sentiment} tweets", fontsize=14)
            continue
        cloud = WordCloud(
            width=800, height=400, background_color="white",
            colormap=colormaps.get(sentiment, "viridis"),
        ).generate(text)
        ax.imshow(cloud, interpolation="bilinear")
        ax.set_title(f"{sentiment} Tweets Word Cloud", fontsize=14)

    fig.tight_layout()
    return fig


def plot_top_words(
    texts: pd.Series,
    *,
    top_n: int = 15,
    ngram_range: tuple[int, int] = (1, 1),
    title: str | None = None,
) -> Figure:
    """Horizontal bar chart of the most frequent terms.

    Args:
        texts: Cleaned texts.
        top_n: How many terms to show.
        ngram_range: Passed to the vectoriser -- ``(1, 1)`` for words,
            ``(2, 2)`` for bigrams.
        title: Figure title. Defaults to a description of the n-gram setting.

    Returns:
        The Matplotlib figure.
    """
    from sklearn.feature_extraction.text import CountVectorizer

    plt, sns = require_viz()

    vectorizer = CountVectorizer(ngram_range=ngram_range, stop_words="english")
    matrix = vectorizer.fit_transform(texts.astype(str))
    counts = matrix.sum(axis=0).A1
    frame = (
        pd.DataFrame({"term": vectorizer.get_feature_names_out(), "count": counts})
        .sort_values("count", ascending=False)
        .head(top_n)
    )

    unit = "Words" if ngram_range == (1, 1) else f"{ngram_range[0]}-{ngram_range[1]}-grams"
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(x="count", y="term", data=frame, hue="term", palette="mako", legend=False, ax=ax)
    ax.set_title(title or f"Top {top_n} Most Frequent {unit}")
    fig.tight_layout()
    return fig


def plot_length_by_sentiment(
    frame: pd.DataFrame,
    *,
    text_column: str = "cleaned",
    sentiment_column: str = "sentiment",
) -> Figure:
    """Box plot of text length by sentiment class.

    Args:
        frame: Frame containing cleaned text and sentiment labels.
        text_column: Column holding cleaned text.
        sentiment_column: Column holding sentiment labels.

    Returns:
        The Matplotlib figure.
    """
    plt, sns = require_viz()

    lengths = frame[text_column].astype(str).str.len()
    order = [label for label in SENTIMENT_LABELS if label in set(frame[sentiment_column])]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.boxplot(
        x=frame[sentiment_column], y=lengths, order=order,
        hue=frame[sentiment_column], palette="pastel", legend=False, ax=ax,
    )
    ax.set_title("Tweet Length by Sentiment")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Characters (cleaned)")
    fig.tight_layout()
    return fig


def plot_emotion_heatmap(emotion_means: pd.DataFrame) -> Figure:
    """Heatmap of mean emotion scores per sentiment class.

    Args:
        emotion_means: Frame as returned by
            :func:`~budget_sentiment.emotions.emotions_by_sentiment`.

    Returns:
        The Matplotlib figure.
    """
    plt, sns = require_viz()

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.heatmap(emotion_means, cmap="YlGnBu", annot=True, fmt=".2f", ax=ax)
    ax.set_title("Average Emotion Scores by Sentiment (NRCLex)")
    fig.tight_layout()
    return fig


def plot_budget_ministries(top_ministries: pd.DataFrame) -> Figure:
    """Bar chart of the largest ministry allocations.

    Args:
        top_ministries: Frame as returned by
            :func:`~budget_sentiment.data.ministry_totals`.

    Returns:
        The Matplotlib figure.
    """
    plt, sns = require_viz()

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(
        x=BUDGET_TOTAL_COLUMN, y="Ministry", data=top_ministries,
        hue="Ministry", palette="crest", legend=False, ax=ax,
    )
    ax.set_title("Top Ministries by Total Budget Allocation, 2023-24")
    ax.set_xlabel("Budget Estimates 2023-24 -- Total (Rs crore)")
    ax.set_ylabel("")
    fig.tight_layout()
    return fig

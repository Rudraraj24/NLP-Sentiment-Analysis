"""Text normalisation for tweet-style input.

Two cleaning routines live here, because the two families of model in this
project want different things from their input:

- :func:`clean_tweet` strips the text down to bare lowercase words. This is what
  the bag-of-words models (TextBlob polarity, TF-IDF + Logistic Regression) are
  fed, and it reproduces the original notebook's behaviour exactly.
- :func:`preprocess_for_transformer` keeps casing and punctuation and only
  masks mentions and URLs, matching the preprocessing the ``cardiffnlp``
  Twitter-RoBERTa models were trained with.

Using ``clean_tweet`` output for the transformer would measurably hurt it, so
the distinction is deliberate rather than incidental.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import pandas as pd

__all__ = ["clean_series", "clean_tweet", "preprocess_for_transformer"]

_URL_RE = re.compile(r"http\S+")
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#\w+")
_PUNCT_RE = re.compile(r"[^\w\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_tweet(
    text: object,
    *,
    drop_hashtags: bool = True,
    lowercase: bool = True,
) -> str:
    r"""Normalise a single tweet for bag-of-words modelling.

    Applies, in order: URL removal, mention removal, optional hashtag removal,
    punctuation removal, optional lowercasing, and whitespace collapsing.

    Args:
        text: The raw tweet. Non-string input (including ``NaN`` from a pandas
            column with missing values) is treated as an empty string rather
            than raising, so the function is safe to ``.apply()`` over a column
            straight off disk.
        drop_hashtags: If ``True`` (the default, matching the original
            notebook) remove ``#tag`` tokens entirely. If ``False``, only the
            ``#`` is stripped and the tag body is kept as a word -- often worth
            trying, since hashtags like ``#Budget2023India`` carry topic signal.
        lowercase: Whether to lowercase the result.

    Returns:
        The cleaned text, with runs of whitespace collapsed to single spaces
        and no leading or trailing whitespace. May be an empty string if the
        input consisted solely of URLs, mentions, hashtags and punctuation.

    Note:
        The punctuation pass uses ``[^\w\s]``, and Python's ``\w`` does not
        match Unicode combining marks. Devanagari and other Indic text
        therefore loses its vowel signs here ("अच्छा" becomes "अचछ"). That is
        acceptable for the English-only sample corpus but is a real limitation
        on Hindi or code-mixed tweets -- use
        :func:`preprocess_for_transformer` and a multilingual model for those.

    Examples:
        >>> clean_tweet("Great move by @FinMinIndia! https://t.co/x #Budget2023")
        'great move by'
        >>> clean_tweet("Great move! #Budget2023", drop_hashtags=False)
        'great move budget2023'
        >>> clean_tweet("I don't like the fiscal deficit target.")
        'i dont like the fiscal deficit target'
        >>> clean_tweet(float("nan"))
        ''
    """
    if not isinstance(text, str):
        # Covers NaN, None and stray numerics in a text column.
        if text is None or (isinstance(text, float) and pd.isna(text)):
            return ""
        text = str(text)

    # Empty-string replacement (rather than a space) is deliberate and matches
    # the original notebook: it keeps contractions intact, so "don't" becomes
    # "dont" rather than the two-token "don t".
    text = _URL_RE.sub("", text)
    text = _MENTION_RE.sub("", text)
    text = _HASHTAG_RE.sub("", text) if drop_hashtags else text.replace("#", "")
    text = _PUNCT_RE.sub("", text)

    if lowercase:
        text = text.lower()

    return _WHITESPACE_RE.sub(" ", text).strip()


def clean_series(texts: Iterable[object], **kwargs: object) -> pd.Series:
    """Apply :func:`clean_tweet` across an iterable of texts.

    Args:
        texts: Any iterable of raw texts -- a list, or a pandas Series read
            straight from a CSV.
        **kwargs: Forwarded verbatim to :func:`clean_tweet`.

    Returns:
        A ``pd.Series`` of cleaned strings with a fresh ``RangeIndex``.
    """
    return pd.Series([clean_tweet(t, **kwargs) for t in texts], dtype="string").astype(str)


def preprocess_for_transformer(text: object) -> str:
    """Normalise a tweet the way the ``cardiffnlp`` Twitter models expect.

    Their published preprocessing replaces every mention with the literal
    token ``@user`` and every URL with ``http``, and otherwise leaves the text
    -- casing, punctuation, emoji and hashtags -- untouched. The model learned
    those placeholder tokens during pretraining, so preserving them matters.

    Args:
        text: The raw tweet. Non-string input is coerced as in
            :func:`clean_tweet`.

    Returns:
        The tweet with mentions and URLs masked.

    Examples:
        >>> preprocess_for_transformer("Thanks @FinMinIndia see https://t.co/abc")
        'Thanks @user see http'
    """
    if not isinstance(text, str):
        if text is None or (isinstance(text, float) and pd.isna(text)):
            return ""
        text = str(text)

    text = _MENTION_RE.sub("@user", text)
    text = _URL_RE.sub("http", text)
    return _WHITESPACE_RE.sub(" ", text).strip()

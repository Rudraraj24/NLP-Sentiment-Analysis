"""Lexicon-based emotion scoring via NRCLex.

NRCLex maps words to the eight Plutchik emotions using the NRC Word-Emotion
Association Lexicon. It answers a different question from polarity: two tweets
can both be Negative while one is angry and the other fearful.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

__all__ = ["EMOTIONS", "emotion_frame", "emotion_scores", "emotions_by_sentiment"]

EMOTIONS: tuple[str, ...] = (
    "anger",
    "fear",
    "sadness",
    "disgust",
    "trust",
    "joy",
    "anticipation",
    "surprise",
)
"""The eight Plutchik emotions, in the display order used by the heatmap."""


def emotion_scores(text: str) -> dict[str, float]:
    """Score one text across the eight emotions.

    Args:
        text: Text to score. Cleaned text works best, since NRCLex matches on
            bare word forms.

    Returns:
        A mapping of each name in :data:`EMOTIONS` to its affect frequency in
        ``[0, 1]``. Emotions absent from the text score ``0.0``. An empty or
        non-matching input yields all zeros rather than raising.
    """
    from nrclex import NRCLex

    lexicon = NRCLex()
    lexicon.load_raw_text(str(text))
    frequencies = lexicon.affect_frequencies
    return {emotion: float(frequencies.get(emotion, 0.0)) for emotion in EMOTIONS}


def emotion_frame(texts: Iterable[str]) -> pd.DataFrame:
    """Score many texts into a frame with one column per emotion.

    Args:
        texts: Texts to score.

    Returns:
        A ``DataFrame`` with columns :data:`EMOTIONS` and a ``RangeIndex``.
    """
    return pd.DataFrame([emotion_scores(text) for text in texts], columns=list(EMOTIONS))


def emotions_by_sentiment(
    texts: Iterable[str],
    sentiments: Iterable[str],
) -> pd.DataFrame:
    """Average emotion scores within each sentiment class.

    Args:
        texts: Texts to score.
        sentiments: Sentiment label per text, same length and order.

    Returns:
        A frame indexed by sentiment label with one column per emotion, holding
        mean affect frequencies.

    Raises:
        ValueError: If the two inputs differ in length.
    """
    texts = list(texts)
    sentiments = list(sentiments)
    if len(texts) != len(sentiments):
        raise ValueError(
            f"texts and sentiments must be the same length, "
            f"got {len(texts)} and {len(sentiments)}"
        )

    frame = emotion_frame(texts)
    frame.insert(0, "sentiment", sentiments)
    return frame.groupby("sentiment", observed=True).mean()

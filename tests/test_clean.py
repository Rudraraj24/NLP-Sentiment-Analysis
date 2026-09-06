"""Tests for text normalisation."""

from __future__ import annotations

import numpy as np
import pytest

from budget_sentiment.clean import clean_series, clean_tweet, preprocess_for_transformer


class TestCleanTweet:
    """Behaviour of :func:`clean_tweet`."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Great move by @FinMinIndia!", "great move by"),
            ("Check https://t.co/abc123 now", "check now"),
            ("Check http://example.com/x?y=1 now", "check now"),
            ("Budget thoughts #Budget2023 #UnionBudget", "budget thoughts"),
            ("Mixed! @user #tag http://a.co text", "mixed text"),
            ("I don't like it", "i dont like it"),
            ("Multiple    spaces   here", "multiple spaces here"),
            ("   leading and trailing   ", "leading and trailing"),
            ("UPPER Case TEXT", "upper case text"),
        ],
    )
    def test_removes_noise(self, raw: str, expected: str) -> None:
        assert clean_tweet(raw) == expected

    def test_contraction_stays_one_token(self) -> None:
        # Punctuation is deleted rather than replaced with a space, so
        # contractions do not get split into two meaningless tokens.
        assert clean_tweet("doesn't") == "doesnt"

    def test_keeps_digits_and_underscores(self) -> None:
        assert clean_tweet("Budget 2023 saw fiscal_deficit fall") == (
            "budget 2023 saw fiscal_deficit fall"
        )

    @pytest.mark.parametrize("raw", ["", "   ", "@user", "#tag", "!!!", "https://t.co/x"])
    def test_degenerate_input_yields_empty_string(self, raw: str) -> None:
        assert clean_tweet(raw) == ""

    @pytest.mark.parametrize("raw", [None, float("nan"), np.nan])
    def test_missing_values_do_not_raise(self, raw: object) -> None:
        assert clean_tweet(raw) == ""

    def test_numeric_input_is_coerced(self) -> None:
        assert clean_tweet(2023) == "2023"

    def test_keep_hashtag_bodies(self) -> None:
        assert clean_tweet("Great #Budget2023India", drop_hashtags=False) == (
            "great budget2023india"
        )

    def test_lowercase_can_be_disabled(self) -> None:
        assert clean_tweet("Great Move", lowercase=False) == "Great Move"

    def test_devanagari_loses_combining_vowel_marks(self) -> None:
        r"""Document a real limitation of the regex cleaner on Indic scripts.

        Python's ``\w`` matches Devanagari base consonants but not the
        combining vowel signs (matras), which are Unicode category Mn and so
        get deleted by the punctuation pass. "अच्छा" degrades to "अचछ".

        This matters for an India-focused corpus: any Hindi or code-mixed text
        is mangled on the bag-of-words path. The transformer path is unaffected
        (see :func:`preprocess_for_transformer`), which is one more reason to
        prefer it on real, multilingual data.
        """
        assert clean_tweet("बजट अच्छा है") == "बजट अचछ ह"
        # The transformer path keeps the text intact.
        assert preprocess_for_transformer("बजट अच्छा है") == "बजट अच्छा है"

    def test_emoji_are_stripped_as_punctuation(self) -> None:
        assert clean_tweet("Good budget 🎉🎉") == "good budget"

    def test_is_idempotent(self) -> None:
        once = clean_tweet("Great move by @FinMinIndia! #Budget2023 https://t.co/x")
        assert clean_tweet(once) == once


class TestCleanSeries:
    """Behaviour of :func:`clean_series`."""

    def test_maps_elementwise(self) -> None:
        result = clean_series(["A! #x", "@bob hi", None])
        assert list(result) == ["a", "hi", ""]

    def test_preserves_length_and_resets_index(self) -> None:
        result = clean_series(["one", "two", "three"])
        assert len(result) == 3
        assert list(result.index) == [0, 1, 2]

    def test_forwards_kwargs(self) -> None:
        assert list(clean_series(["#Tag"], drop_hashtags=False)) == ["tag"]


class TestPreprocessForTransformer:
    """Behaviour of :func:`preprocess_for_transformer`."""

    def test_masks_mentions_and_urls(self) -> None:
        assert preprocess_for_transformer("Thanks @FinMinIndia see https://t.co/abc") == (
            "Thanks @user see http"
        )

    def test_preserves_case_punctuation_and_hashtags(self) -> None:
        # These carry signal the transformer was trained to use, unlike the
        # bag-of-words path where they are noise.
        assert preprocess_for_transformer("Great Budget! #Budget2023") == (
            "Great Budget! #Budget2023"
        )

    def test_preserves_emoji(self) -> None:
        assert preprocess_for_transformer("Good budget 🎉") == "Good budget 🎉"

    @pytest.mark.parametrize("raw", [None, float("nan"), ""])
    def test_missing_values_do_not_raise(self, raw: object) -> None:
        assert preprocess_for_transformer(raw) == ""

    def test_differs_from_clean_tweet(self) -> None:
        raw = "AMAZING budget! #Budget2023"
        assert preprocess_for_transformer(raw) != clean_tweet(raw)

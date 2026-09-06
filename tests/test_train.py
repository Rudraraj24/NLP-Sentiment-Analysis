"""Tests for the supervised baseline and the metrics helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from budget_sentiment.clean import clean_tweet
from budget_sentiment.train import (
    EvaluationResult,
    build_pipeline,
    evaluate_predictions,
    load_model,
    save_model,
    train_classifier,
)


class TestBuildPipeline:
    """Behaviour of :func:`build_pipeline`."""

    def test_has_both_stages(self) -> None:
        pipeline = build_pipeline()
        assert isinstance(pipeline, Pipeline)
        assert list(dict(pipeline.steps)) == ["tfidf", "clf"]

    def test_vectoriser_is_inside_the_pipeline(self) -> None:
        # This is what prevents test-set vocabulary leaking into training:
        # the vectoriser is fitted per-fold, not once over the whole dataset.
        pipeline = build_pipeline()
        assert not hasattr(pipeline.named_steps["tfidf"], "vocabulary_")

    def test_respects_hyperparameters(self) -> None:
        pipeline = build_pipeline(max_features=123, ngram_range=(1, 3))
        assert pipeline.named_steps["tfidf"].max_features == 123
        assert pipeline.named_steps["tfidf"].ngram_range == (1, 3)

    def test_fits_and_predicts(self, tiny_frame: pd.DataFrame) -> None:
        pipeline = build_pipeline()
        pipeline.fit(tiny_frame["tweets"], tiny_frame["label"])
        predictions = pipeline.predict(tiny_frame["tweets"])
        assert len(predictions) == len(tiny_frame)


class TestEvaluatePredictions:
    """Behaviour of :func:`evaluate_predictions`."""

    def test_perfect_predictions(self) -> None:
        labels = ["Positive", "Negative", "Neutral", "Positive"]
        result = evaluate_predictions(labels, labels)
        assert result.accuracy == pytest.approx(1.0)
        assert result.macro_f1 == pytest.approx(1.0)
        assert result.n_samples == 4

    def test_completely_wrong_predictions(self) -> None:
        result = evaluate_predictions(["Positive", "Negative"], ["Negative", "Positive"])
        assert result.accuracy == pytest.approx(0.0)

    def test_partial_accuracy(self) -> None:
        result = evaluate_predictions(
            ["Positive", "Positive", "Negative", "Negative"],
            ["Positive", "Negative", "Negative", "Negative"],
        )
        assert result.accuracy == pytest.approx(0.75)

    def test_confusion_matrix_shape_matches_labels(self) -> None:
        result = evaluate_predictions(
            ["Positive", "Neutral", "Negative"], ["Positive", "Neutral", "Negative"]
        )
        assert len(result.confusion) == len(result.labels)
        assert all(len(row) == len(result.labels) for row in result.confusion)

    def test_labels_follow_canonical_order(self) -> None:
        result = evaluate_predictions(
            ["Negative", "Positive", "Neutral"], ["Negative", "Positive", "Neutral"]
        )
        assert result.labels == ["Positive", "Neutral", "Negative"]

    def test_absent_classes_are_excluded(self) -> None:
        result = evaluate_predictions(["Positive", "Negative"], ["Positive", "Negative"])
        assert "Neutral" not in result.labels

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            evaluate_predictions(["Positive"], ["Positive", "Negative"])

    def test_empty_input_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            evaluate_predictions([], [])

    def test_summary_is_a_single_line(self) -> None:
        result = evaluate_predictions(
            ["Positive", "Positive", "Negative"],
            ["Positive", "Negative", "Negative"],
            name="demo",
        )
        summary = result.summary()
        assert "\n" not in summary
        assert "demo" in summary


class TestTrainClassifier:
    """Behaviour of :func:`train_classifier`."""

    @pytest.fixture
    def trained(self, tiny_frame: pd.DataFrame):
        texts = [clean_tweet(t) for t in tiny_frame["tweets"]]
        return train_classifier(texts, tiny_frame["label"].tolist(), test_size=0.25)

    def test_returns_pipeline_result_and_split(self, trained) -> None:
        pipeline, result, split = trained
        assert isinstance(pipeline, Pipeline)
        assert isinstance(result, EvaluationResult)
        assert set(split) == {"test_texts", "y_test", "y_pred"}

    def test_pipeline_is_fitted(self, trained) -> None:
        pipeline, _, _ = trained
        assert hasattr(pipeline.named_steps["tfidf"], "vocabulary_")
        assert len(pipeline.predict(["a great budget"])) == 1

    def test_split_arrays_are_aligned(self, trained) -> None:
        _, result, split = trained
        assert len(split["y_test"]) == len(split["y_pred"]) == len(split["test_texts"])
        assert len(split["y_test"]) == result.n_samples

    def test_metrics_are_in_range(self, trained) -> None:
        _, result, _ = trained
        assert 0.0 <= result.accuracy <= 1.0
        assert 0.0 <= result.macro_f1 <= 1.0

    def test_is_reproducible(self, tiny_frame: pd.DataFrame) -> None:
        texts = [clean_tweet(t) for t in tiny_frame["tweets"]]
        labels = tiny_frame["label"].tolist()
        first = train_classifier(texts, labels, test_size=0.25, seed=7)[1]
        second = train_classifier(texts, labels, test_size=0.25, seed=7)[1]
        assert first.accuracy == pytest.approx(second.accuracy)
        assert first.confusion == second.confusion

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            train_classifier(["a", "b"], ["Positive"])

    def test_singleton_class_raises(self) -> None:
        with pytest.raises(ValueError, match="at least 2 examples"):
            train_classifier(
                ["a good one", "another good one", "a lone bad one"],
                ["Positive", "Positive", "Negative"],
            )

    def test_learns_something_on_separable_data(self, trained) -> None:
        # The tiny fixture is deliberately easy; a pipeline that could not beat
        # chance (1/3) on it would indicate the wiring is broken.
        _, result, _ = trained
        assert result.accuracy > 0.33


class TestModelPersistence:
    """Round-tripping a fitted pipeline through disk."""

    def test_save_and_load_preserves_predictions(
        self, tiny_frame: pd.DataFrame, tmp_path: Path
    ) -> None:
        pipeline, _, _ = train_classifier(
            [clean_tweet(t) for t in tiny_frame["tweets"]],
            tiny_frame["label"].tolist(),
            test_size=0.25,
        )
        texts = ["a truly excellent budget", "an awful and terrible budget"]
        before = list(pipeline.predict(texts))

        path = save_model(pipeline, tmp_path / "nested" / "model.joblib")
        assert path.exists()

        assert list(load_model(path).predict(texts)) == before

    def test_loading_a_missing_model_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_model(tmp_path / "nope.joblib")

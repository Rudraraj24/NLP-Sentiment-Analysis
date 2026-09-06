"""End-to-end tests for the command line interface.

These call :func:`budget_sentiment.run.main` in-process rather than shelling
out, so failures surface as real tracebacks and the suite stays fast. One
subprocess test covers the ``python -m`` entry point itself.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from budget_sentiment.run import build_parser, main


class TestParser:
    """Argument parsing."""

    def test_requires_a_subcommand(self) -> None:
        with pytest.raises(SystemExit):
            build_parser().parse_args([])

    def test_score_requires_input(self) -> None:
        with pytest.raises(SystemExit):
            build_parser().parse_args(["score"])

    def test_rejects_unknown_scorer(self) -> None:
        with pytest.raises(SystemExit):
            build_parser().parse_args(["score", "-i", "x.csv", "--scorer", "vader"])

    def test_parses_score_defaults(self) -> None:
        args = build_parser().parse_args(["score", "-i", "x.csv"])
        assert args.command == "score"
        assert args.scorer == "textblob"
        assert args.text_column == "tweets"


class TestScoreCommand:
    """The ``score`` subcommand."""

    def test_writes_a_scored_csv(self, tiny_csv: Path, tmp_path: Path) -> None:
        out = tmp_path / "scored.csv"
        assert main(["score", "-i", str(tiny_csv), "-o", str(out)]) == 0

        result = pd.read_csv(out)
        assert len(result) == 12
        for column in ("tweets", "cleaned", "textblob_label", "textblob_score"):
            assert column in result.columns

    def test_labels_are_canonical(self, tiny_csv: Path, tmp_path: Path) -> None:
        out = tmp_path / "scored.csv"
        main(["score", "-i", str(tiny_csv), "-o", str(out)])
        labels = set(pd.read_csv(out)["textblob_label"])
        assert labels <= {"Positive", "Neutral", "Negative"}

    def test_creates_missing_output_directories(self, tiny_csv: Path, tmp_path: Path) -> None:
        out = tmp_path / "nested" / "deep" / "scored.csv"
        assert main(["score", "-i", str(tiny_csv), "-o", str(out)]) == 0
        assert out.exists()

    def test_works_without_ground_truth_labels(self, tmp_path: Path) -> None:
        source = tmp_path / "unlabelled.csv"
        pd.DataFrame({"tweets": ["a great budget", "an awful budget"]}).to_csv(
            source, index=False
        )
        out = tmp_path / "scored.csv"
        assert main(["score", "-i", str(source), "-o", str(out)]) == 0

    def test_custom_text_column(self, tmp_path: Path) -> None:
        source = tmp_path / "custom.csv"
        pd.DataFrame({"body": ["a great budget", "an awful budget"]}).to_csv(
            source, index=False
        )
        out = tmp_path / "scored.csv"
        assert main(
            ["score", "-i", str(source), "-o", str(out), "--text-column", "body"]
        ) == 0


class TestTrainCommand:
    """The ``train`` subcommand."""

    def test_runs_and_reports(self, tiny_csv: Path, capsys) -> None:
        assert main(["train", "-i", str(tiny_csv), "--test-size", "0.25"]) == 0
        out = capsys.readouterr().out
        assert "accuracy=" in out
        assert "macro-F1=" in out

    def test_persists_a_model(self, tiny_csv: Path, tmp_path: Path) -> None:
        model = tmp_path / "model.joblib"
        assert main(
            ["train", "-i", str(tiny_csv), "--test-size", "0.25", "--model-out", str(model)]
        ) == 0
        assert model.exists()

    def test_refuses_without_labels(self, tmp_path: Path, capsys) -> None:
        source = tmp_path / "unlabelled.csv"
        pd.DataFrame({"tweets": ["a", "b"]}).to_csv(source, index=False)
        with pytest.raises(SystemExit) as excinfo:
            main(["train", "-i", str(source)])
        assert "ground-truth" in str(excinfo.value)


class TestCompareCommand:
    """The ``compare`` subcommand."""

    def test_prints_a_markdown_table(self, sample_csv: Path, capsys) -> None:
        assert main(["compare", "-i", str(sample_csv)]) == 0
        out = capsys.readouterr().out
        assert "| Model |" in out
        assert "textblob" in out
        assert "tfidf+logreg" in out

    def test_writes_markdown_to_disk(self, sample_csv: Path, tmp_path: Path) -> None:
        out = tmp_path / "metrics.md"
        assert main(["compare", "-i", str(sample_csv), "--markdown-out", str(out)]) == 0
        assert out.read_text(encoding="utf-8").startswith("| Model |")

    def test_no_baseline_flag(self, sample_csv: Path, capsys) -> None:
        assert main(["compare", "-i", str(sample_csv), "--no-baseline"]) == 0
        assert "tfidf+logreg" not in capsys.readouterr().out

    def test_refuses_without_labels(self, tmp_path: Path) -> None:
        source = tmp_path / "unlabelled.csv"
        pd.DataFrame({"tweets": ["a", "b"]}).to_csv(source, index=False)
        with pytest.raises(SystemExit):
            main(["compare", "-i", str(source)])


class TestErrorHandling:
    """Expected failures exit non-zero with a message rather than a traceback."""

    def test_missing_input_file(self, tmp_path: Path, capsys) -> None:
        assert main(["score", "-i", str(tmp_path / "nope.csv")]) == 1
        assert "error:" in capsys.readouterr().err

    def test_bad_schema(self, tmp_path: Path, capsys) -> None:
        source = tmp_path / "wrong.csv"
        pd.DataFrame({"body": ["a"]}).to_csv(source, index=False)
        assert main(["score", "-i", str(source)]) == 1
        assert "error:" in capsys.readouterr().err


class TestModuleEntryPoint:
    """The ``python -m budget_sentiment.run`` invocation itself."""

    def test_version_flag(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "budget_sentiment.run", "--version"],
            capture_output=True, text=True, timeout=120,
        )
        assert result.returncode == 0
        assert "budget-sentiment" in result.stdout

    def test_help_lists_subcommands(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "budget_sentiment.run", "--help"],
            capture_output=True, text=True, timeout=120,
        )
        assert result.returncode == 0
        for command in ("score", "train", "compare"):
            assert command in result.stdout

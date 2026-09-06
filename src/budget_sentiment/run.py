"""Command line entry point.

Three subcommands::

    python -m budget_sentiment.run score   --input sample_budget_tweets.csv
    python -m budget_sentiment.run train   --input sample_budget_tweets.csv
    python -m budget_sentiment.run compare --input sample_budget_tweets.csv

``score`` labels a CSV with a chosen backend and needs no ground truth.
``train`` and ``compare`` both require a ``label`` column, because measuring a
model against labels it produced itself is circular.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from budget_sentiment import __version__
from budget_sentiment.clean import clean_tweet
from budget_sentiment.data import LABEL_COLUMN, TEXT_COLUMN, SchemaError, load_tweets
from budget_sentiment.evaluate import compare_scorers, results_to_markdown, score_frame
from budget_sentiment.sentiment import get_scorer
from budget_sentiment.train import DEFAULT_SEED, save_model, train_classifier

__all__ = ["build_parser", "main"]


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser.

    Returns:
        The configured parser, with one subparser per subcommand.
    """
    parser = argparse.ArgumentParser(
        prog="budget-sentiment",
        description="Sentiment analysis of public reaction to India's Union Budget 2023-24.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--input", "-i", required=True, type=Path,
            help="Path to a CSV with a text column.",
        )
        sub.add_argument(
            "--text-column", default=TEXT_COLUMN,
            help=f"Name of the raw-text column (default: {TEXT_COLUMN}).",
        )
        sub.add_argument(
            "--label-column", default=LABEL_COLUMN,
            help=f"Name of the ground-truth column (default: {LABEL_COLUMN}).",
        )

    score = subparsers.add_parser("score", help="Label a CSV with a sentiment backend.")
    add_common(score)
    score.add_argument(
        "--scorer", "-s", default="textblob", choices=["textblob", "transformer"],
        help="Sentiment backend to use (default: textblob).",
    )
    score.add_argument(
        "--output", "-o", type=Path, default=Path("sentiment_results.csv"),
        help="Where to write the scored CSV (default: sentiment_results.csv).",
    )

    train = subparsers.add_parser("train", help="Train and evaluate the TF-IDF baseline.")
    add_common(train)
    train.add_argument(
        "--model-out", type=Path, default=None,
        help="Optional path to persist the fitted pipeline (joblib).",
    )
    train.add_argument("--test-size", type=float, default=0.2, help="Held-out fraction.")
    train.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")

    compare = subparsers.add_parser(
        "compare", help="Compare sentiment approaches against ground truth."
    )
    add_common(compare)
    compare.add_argument(
        "--scorers", nargs="+", default=["textblob"], choices=["textblob", "transformer"],
        help="Unsupervised backends to include (default: textblob).",
    )
    compare.add_argument(
        "--no-baseline", action="store_true",
        help="Skip the TF-IDF + Logistic Regression baseline.",
    )
    compare.add_argument("--test-size", type=float, default=0.2, help="Held-out fraction.")
    compare.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    compare.add_argument(
        "--markdown-out", type=Path, default=None,
        help="Optional path to write the results table as Markdown.",
    )

    return parser


def _require_labels(frame: pd.DataFrame, label_column: str, command: str) -> None:
    """Exit with an actionable message if ground-truth labels are missing.

    Args:
        frame: The loaded frame.
        label_column: Expected label column name.
        command: Subcommand name, used in the error message.

    Raises:
        SystemExit: If the column is absent.
    """
    if label_column not in frame.columns:
        raise SystemExit(
            f"'{command}' needs a ground-truth {label_column!r} column, which "
            f"{', '.join(frame.columns)} does not provide.\n"
            f"Generate the labelled sample with:  python scripts/generate_sample_data.py"
        )


def _cmd_score(args: argparse.Namespace) -> int:
    """Run the ``score`` subcommand."""
    frame = load_tweets(args.input, text_column=args.text_column, label_column=args.label_column)
    scorer = get_scorer(args.scorer)

    print(f"Scoring {len(frame)} rows with '{scorer.name}'...")
    scored = score_frame(frame, scorer, text_column=args.text_column)
    scored.insert(1, "cleaned", [clean_tweet(t) for t in scored[args.text_column]])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output, index=False)

    counts = scored[f"{scorer.name}_label"].value_counts()
    print(f"\nWrote {args.output}\n")
    print(counts.to_string())
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    """Run the ``train`` subcommand."""
    frame = load_tweets(args.input, text_column=args.text_column, label_column=args.label_column)
    _require_labels(frame, args.label_column, "train")

    texts = [clean_tweet(t) for t in frame[args.text_column]]
    labels = frame[args.label_column].astype(str).tolist()

    _, result, _ = train_classifier(
        texts, labels, test_size=args.test_size, seed=args.seed
    )
    print(result.summary())
    print("\nPer-class F1:")
    for label, metrics in result.per_class.items():
        print(f"  {label:<10} {metrics['f1-score']:.3f}  (support {int(metrics['support'])})")

    if args.model_out:
        pipeline, _, _ = train_classifier(
            texts, labels, test_size=args.test_size, seed=args.seed
        )
        path = save_model(pipeline, args.model_out)
        print(f"\nSaved model to {path}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    """Run the ``compare`` subcommand."""
    frame = load_tweets(args.input, text_column=args.text_column, label_column=args.label_column)
    _require_labels(frame, args.label_column, "compare")

    results = compare_scorers(
        frame,
        text_column=args.text_column,
        label_column=args.label_column,
        scorers=args.scorers,
        include_baseline_classifier=not args.no_baseline,
        test_size=args.test_size,
        seed=args.seed,
    )

    table = results_to_markdown(results)
    print(f"\nEvaluated on {results[0].n_samples} held-out rows:\n")
    print(table)

    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(table + "\n", encoding="utf-8")
        print(f"\nWrote {args.markdown_out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and dispatch to the selected subcommand.

    Args:
        argv: Argument list, defaulting to ``sys.argv[1:]``.

    Returns:
        A process exit code: ``0`` on success, ``1`` on an expected,
        user-correctable failure such as a missing file or bad schema.
    """
    args = build_parser().parse_args(argv)
    handlers = {"score": _cmd_score, "train": _cmd_train, "compare": _cmd_compare}

    try:
        return handlers[args.command](args)
    except (FileNotFoundError, SchemaError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

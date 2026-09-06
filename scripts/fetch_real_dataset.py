r"""Download a real, human-labelled tweet dataset and convert it to this repo's schema.

Defaults to the sentiment subset of **TweetEval** (Barbieri et al., 2020), which
is a genuinely good fit for swapping in here:

- Real tweets, human-annotated Positive / Neutral / Negative -- the same three
  classes this project uses.
- Redistributed under CC BY 3.0 with the tweet text included, so unlike most
  "tweet ID" datasets it needs no rehydration through the paid X API.
- It is the benchmark ``cardiffnlp/twitter-roberta-base-sentiment-latest`` was
  evaluated on, which makes the comparison in the README meaningful.

The catch, and it is worth stating in the README rather than hiding: TweetEval
is general-domain English Twitter, not Indian budget discourse. It gives you
real, hard, human-labelled text to benchmark the pipeline honestly; it does not
give you Union Budget topicality. See the README's "Getting better data"
section for domain-specific options.

Requires the optional dependency::

    pip install datasets

Usage::

    python scripts/fetch_real_dataset.py --split test --limit 2000
    python -m budget_sentiment.run compare -i data/tweeteval_test.csv \\
        --scorers textblob transformer
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

DATASET = "cardiffnlp/tweet_eval"
CONFIG = "sentiment"

# TweetEval encodes sentiment as 0/1/2; map onto this project's vocabulary.
LABEL_MAP = {0: "Negative", 1: "Neutral", 2: "Positive"}


def fetch(split: str = "test", limit: int | None = None) -> pd.DataFrame:
    """Download a TweetEval sentiment split and convert it to this repo's schema.

    Args:
        split: Which split to pull -- ``"train"``, ``"validation"`` or ``"test"``.
        limit: Optional cap on the number of rows, taken from the front of the
            split. Useful for a quick run: the full test split is 12,284 rows,
            which takes a few minutes to score on CPU with the transformer.

    Returns:
        A frame with ``tweets`` and ``label`` columns, ready for
        :func:`budget_sentiment.data.load_tweets`.

    Raises:
        ImportError: If the ``datasets`` package is not installed.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "This script needs the HuggingFace datasets package:  pip install datasets"
        ) from exc

    dataset = load_dataset(DATASET, CONFIG, split=split)
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))

    frame = pd.DataFrame(
        {
            "tweets": dataset["text"],
            "label": [LABEL_MAP[value] for value in dataset["label"]],
        }
    )
    return frame


def main() -> int:
    """Fetch the dataset and write it to disk.

    Returns:
        A process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--split", default="test", choices=["train", "validation", "test"],
        help="Which split to download (default: test).",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Cap the number of rows (default: the whole split).",
    )
    parser.add_argument(
        "--output", "-o", type=Path, default=None,
        help="Destination CSV (default: data/tweeteval_<split>.csv).",
    )
    args = parser.parse_args()

    output = args.output or Path("data") / f"tweeteval_{args.split}.csv"

    try:
        frame = fetch(split=args.split, limit=args.limit)
    except ImportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)

    print(f"Wrote {len(frame)} real, human-labelled tweets to {output}")
    print(frame["label"].value_counts().to_string())
    print(f"\nNext:  python -m budget_sentiment.run compare -i {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Regenerate ``sample_budget_tweets.csv``.

The tweets originally scraped for this project were lost, so this script builds
a small synthetic dataset from templates covering real Union Budget 2023
discussion themes, purely so the analysis runs end-to-end out of the box.

Each row carries the template family it was drawn from as a ``label`` column.
That label is genuine ground truth -- it was decided before any model saw the
text -- which is what makes the model comparison in the README meaningful
rather than circular. It is *easy* ground truth, though: the text is templated,
so every model scores far higher here than it would on real tweets. See the
README's "About the data" section.

Run from the repository root::

    python scripts/generate_sample_data.py

To use real data instead, drop in any CSV with a ``tweets`` column (and
optionally a ``label`` column of Positive/Neutral/Negative) and point the CLI
at it with ``--input``.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

SEED = 42

TOPICS: list[str] = [
    "the new income tax slabs",
    "the capex push for infrastructure",
    "the agriculture credit target",
    "the fiscal deficit target",
    "the railway budget allocation",
    "the MSME credit guarantee scheme",
    "the green hydrogen mission funding",
    "the customs duty changes",
    "the senior citizen savings scheme limit",
    "the startup tax relief",
    "the education sector allocation",
    "the healthcare budget",
    "the PM Awas Yojana outlay",
    "the subsidy cuts on fertilizers",
    "the digital economy push",
    "the women entrepreneurship scheme",
    "the corporate tax structure",
    "the disinvestment target",
    "the defence budget hike",
    "the skill development mission",
]

TEMPLATES: dict[str, list[str]] = {
    "Positive": [
        "Really happy to see {t} in this year's budget, a step in the "
        "right direction. #UnionBudget2023",
        "{t} looks like a genuine game changer for the middle class. Well done FM! #Budget2023",
        "Loving {t} - this will boost growth and create jobs. #UnionBudget",
        "{t} is exactly what the economy needed right now. Great budget overall.",
        "Kudos to the government for {t}, this shows real long-term thinking. #Budget2023India",
        "{t} will genuinely help small businesses recover and grow. Positive move!",
        "Finally some relief with {t}, taxpayers will be pleased this year.",
        "{t} is a smart, forward-looking move. Confidence in the economy is rising.",
    ],
    "Negative": [
        "Not convinced at all by {t}, feels like more of the same old promises. #UnionBudget2023",
        "{t} is disappointing, common people will bear the brunt again. #Budget2023",
        "Another budget where {t} ignores ground realities. Frustrating to watch.",
        "{t} does nothing for the middle class, honestly a letdown this year.",
        "Angry about {t} - inflation is already high and this doesn't help at all.",
        "{t} feels rushed and poorly thought out. Expected much better.",
        "Still no clarity on {t}, government keeps dodging the real issues.",
        "{t} is a missed opportunity, small farmers and traders will suffer.",
    ],
    "Neutral": [
        "Government has announced {t} as part of this year's Union Budget.",
        "Here's a quick summary of {t} from today's budget speech. #Budget2023",
        "FM Nirmala Sitharaman spoke about {t} during the budget session today.",
        "{t} was one of the key highlights mentioned in the budget presentation.",
        "Analysts are still reviewing the details of {t} announced today.",
        "Budget 2023: details on {t} released by the finance ministry.",
        "Watching the debate in parliament on {t} right now.",
        "Full breakdown of {t} available in the budget documents.",
    ],
}

# Rows per class. Deliberately imbalanced so the pipeline has to cope with
# skew, as it would on real data, and capped by the number of unique
# topic x template combinations available (20 x 8 = 160 per class).
CLASS_SIZES: dict[str, int] = {"Positive": 160, "Negative": 128, "Neutral": 112}


def build_dataset(seed: int = SEED) -> pd.DataFrame:
    """Build the labelled synthetic tweet dataset.

    Sampling is done without replacement from the full grid of topic x template
    combinations, so every row is unique and the class balance is exact.

    Args:
        seed: Random seed controlling combination choice and row order.

    Returns:
        A frame with ``tweets`` and ``label`` columns, shuffled, with a fresh
        ``RangeIndex``.

    Raises:
        ValueError: If a requested class size exceeds the number of unique
            combinations available for that class.
    """
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []

    for label, templates in TEMPLATES.items():
        combinations = [(topic, template) for template in templates for topic in TOPICS]
        wanted = CLASS_SIZES[label]
        if wanted > len(combinations):
            raise ValueError(
                f"Requested {wanted} rows for {label!r} but only "
                f"{len(combinations)} unique combinations exist."
            )
        for topic, template in rng.sample(combinations, wanted):
            rows.append({"tweets": template.format(t=topic), "label": label})

    frame = pd.DataFrame(rows).drop_duplicates(subset="tweets")
    frame = frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return frame


def main() -> int:
    """Write the dataset to disk.

    Returns:
        A process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--output", "-o", type=Path, default=Path("sample_budget_tweets.csv"),
        help="Destination CSV (default: sample_budget_tweets.csv in the cwd).",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed.")
    args = parser.parse_args()

    frame = build_dataset(seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)

    print(f"Wrote {len(frame)} rows to {args.output}")
    print(frame["label"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

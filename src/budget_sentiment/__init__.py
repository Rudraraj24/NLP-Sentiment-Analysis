"""Sentiment and emotion analysis of public reaction to India's Union Budget 2023-24.

The package is organised as a small, importable pipeline:

- :mod:`budget_sentiment.clean` -- text normalisation
- :mod:`budget_sentiment.data` -- dataset loading and schema validation
- :mod:`budget_sentiment.sentiment` -- pluggable sentiment scorers
- :mod:`budget_sentiment.train` -- the TF-IDF + Logistic Regression baseline
- :mod:`budget_sentiment.evaluate` -- head-to-head scorer comparison
- :mod:`budget_sentiment.plots` -- the notebook's figures, as functions
- :mod:`budget_sentiment.run` -- command line entry point
"""

from budget_sentiment.clean import clean_tweet
from budget_sentiment.data import load_budget, load_tweets
from budget_sentiment.sentiment import NEGATIVE, NEUTRAL, POSITIVE, SentimentResult, get_scorer

__version__ = "0.2.0"

__all__ = [
    "NEGATIVE",
    "NEUTRAL",
    "POSITIVE",
    "SentimentResult",
    "__version__",
    "clean_tweet",
    "get_scorer",
    "load_budget",
    "load_tweets",
]

# Union Budget Sentiment Analysis

[![CI](https://github.com/Rudraraj24/NLP-Sentiment-Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/Rudraraj24/NLP-Sentiment-Analysis/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Sentiment and emotion analysis of public reaction to India's Union Budget 2023-24,
alongside the official ministry-wise allocation figures.

Three approaches are compared head-to-head against ground-truth labels: a rule-based
lexicon (TextBlob), a supervised bag-of-words baseline (TF-IDF + Logistic Regression),
and a fine-tuned transformer (`cardiffnlp/twitter-roberta-base-sentiment-latest`).

```bash
pip install -e ".[viz]"
python -m textblob.download_corpora
python -m budget_sentiment.run compare --input sample_budget_tweets.csv
```

## Results

### On real, human-labelled tweets

The honest benchmark. 1,000 held-out rows from [TweetEval]'s sentiment test set —
real tweets, annotated by people, with the same three classes this project uses.
Reproduce with `python scripts/fetch_real_dataset.py --split test --limit 2000`.

| Model | Accuracy | Macro F1 | F1 (Positive) | F1 (Neutral) | F1 (Negative) |
|---|---|---|---|---|---|
| **transformer** (RoBERTa) | **0.730** | **0.736** | 0.766 | 0.719 | 0.724 |
| tfidf+logreg | 0.541 | 0.527 | 0.467 | 0.570 | 0.545 |
| textblob | 0.464 | 0.438 | 0.373 | 0.556 | 0.384 |

The transformer wins by ~0.20 macro-F1 over a trained bag-of-words model and ~0.30
over the lexicon. That gap is the entire argument for the extra 500 MB of dependency.

### On this repo's synthetic sample data

| Model | Accuracy | Macro F1 | F1 (Positive) | F1 (Neutral) | F1 (Negative) |
|---|---|---|---|---|---|
| transformer (RoBERTa) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| tfidf+logreg | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| textblob | 0.700 | 0.683 | 0.750 | 0.667 | 0.632 |

**Both supervised approaches saturate at 1.000, and that is a fact about the data, not
the models.** Every row is generated from one of 24 templates, so the classes are
almost trivially separable by bag of words. The number is reported here because
hiding it would be worse, but the real-data table above is the one that means
something. Across the full 400 rows the two unsupervised scorers land at 98.2%
(transformer) and 66.8% (TextBlob).

### Where the lexicon breaks

TextBlob misreads 133 of 400 sample rows, and the failures are systematic rather than
random:

| Tweet | Truth | TextBlob | Polarity |
|---|---|---|---|
| "…does nothing for the middle class, honestly a letdown this year." | Negative | **Positive** | +0.30 |
| "Watching the debate in parliament on the MSME credit guarantee scheme right now." | Neutral | **Positive** | +0.29 |

A lexicon sums word polarities. "honestly" is a positive word, so the sentence scores
positive — there is no mechanism in the method that can see negation or understatement.
The transformer recovers 131 of those 133 rows.

## Quickstart

```bash
git clone https://github.com/Rudraraj24/NLP-Sentiment-Analysis.git
cd NLP-Sentiment-Analysis
pip install -e ".[viz]"
python -m textblob.download_corpora
```

Optional extras: `.[transformers]` for the RoBERTa backend (~500 MB on first run),
`.[notebook]` to run the walkthrough, `.[dev]` for tests and linting.

### CLI

```bash
python -m budget_sentiment.run score --input sample_budget_tweets.csv --scorer textblob
```

```bash
python -m budget_sentiment.run train --input sample_budget_tweets.csv --model-out model.joblib
```

```bash
python -m budget_sentiment.run compare --input sample_budget_tweets.csv --scorers textblob transformer
```

`score` labels any CSV with a text column and needs no ground truth. `train` and
`compare` require a `label` column — see [Evaluation, honestly](#evaluation-honestly).
Add `--help` to any subcommand for the full flag list. Installing the package also
puts a `budget-sentiment` command on your PATH.

### Library

```python
from budget_sentiment.data import load_tweets
from budget_sentiment.evaluate import score_frame
from budget_sentiment.sentiment import get_scorer

tweets = load_tweets("sample_budget_tweets.csv")
scored = score_frame(tweets, get_scorer("transformer"))
print(scored[["tweets", "transformer_label"]].head())
```

Both scorers implement the same `Scorer` protocol, so swapping `"textblob"` for
`"transformer"` is the only change needed anywhere in the pipeline.

### Notebook

[`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb) narrates the whole
analysis with charts. It is deliberately thin — it imports from `budget_sentiment`
rather than defining logic, so the tested package stays the single source of truth.
It is generated from [`scripts/build_notebook.py`](scripts/build_notebook.py), and CI
checks the two stay in sync.

## Layout

| Path | What it is |
|---|---|
| `src/budget_sentiment/clean.py` | Text normalisation — one path for bag-of-words, one for the transformer |
| `src/budget_sentiment/data.py` | Dataset loading and schema validation |
| `src/budget_sentiment/sentiment.py` | `TextBlobScorer` and `TransformerScorer` behind one protocol |
| `src/budget_sentiment/train.py` | TF-IDF + Logistic Regression pipeline, metrics, persistence |
| `src/budget_sentiment/evaluate.py` | Head-to-head comparison on a common held-out split |
| `src/budget_sentiment/emotions.py` | NRCLex emotion lexicon scoring |
| `src/budget_sentiment/plots.py` | Figures, as functions returning `Figure` objects |
| `src/budget_sentiment/run.py` | CLI entry point |
| `scripts/` | Dataset generation, real-data fetching, notebook generation |
| `tests/` | 154 pytest tests |
| `sample_budget_tweets.csv` | Synthetic labelled sample data (see below) |
| `MRFS_1_Union_Budget.csv` | Official ministry-wise Budget Estimates 2023-24 (₹ crore) |

## Methods

**Cleaning.** Two routines, because the two model families want different input.
`clean_tweet` strips URLs, mentions, hashtags and punctuation and lowercases, for the
bag-of-words path. `preprocess_for_transformer` keeps casing, punctuation, emoji and
hashtags and only masks mentions as `@user` and URLs as `http`, matching the
preprocessing the CardiffNLP models were trained with. Feeding the transformer
bag-of-words output measurably hurts it.

*Known limitation:* Python's `\w` does not match Unicode combining marks, so
Devanagari loses its vowel signs on the bag-of-words path (`अच्छा` → `अचछ`). That is
fine for this English-only corpus but is a real problem for Hindi or code-mixed
tweets. The transformer path is unaffected.

**Sentiment.** TextBlob polarity with a configurable neutral band; RoBERTa fine-tuned
on ~124M tweets, batched, with lazy model loading so importing the package never
pulls in torch.

**Baseline classifier.** TF-IDF (unigrams + bigrams, sublinear TF) into balanced
Logistic Regression. The vectoriser lives *inside* the scikit-learn `Pipeline`, so it
is fitted per-fold. Fitting it over the whole dataset before splitting — which the
original version of this project did — leaks test-set vocabulary and IDF statistics
into training and inflates the reported score.

**Emotions.** NRCLex affect frequencies across the eight Plutchik emotions. Polarity
collapses distinct reactions onto one axis; anger and fear are both "Negative" but
imply very different public responses to a budget.

## Evaluation, honestly

The original version of this project trained a classifier on TextBlob's own output and
reported the resulting accuracy. That number measures how imitable TextBlob is, not
how good anything is at sentiment — and scoring TextBlob against TextBlob's labels
would give a meaningless 1.000.

So: `sample_budget_tweets.csv` carries a `label` column recording which template family
each row came from, decided before any model saw the text. `compare_scorers` draws one
stratified split and evaluates every approach on exactly those held-out rows, and
`train`/`compare` refuse to run without ground truth rather than silently falling back
to a circular comparison.

## About the data

The tweets originally scraped for this project were lost, so `sample_budget_tweets.csv`
is a **synthetic, template-generated** dataset (400 rows) built to mirror real Budget
2023 discussion themes — tax slabs, capex, agriculture credit, fiscal deficit, MSME
schemes. It exists so the pipeline is reproducible out of the box. It is **not** real
scraped social media data, its ground-truth labels are *easy*, and every model scores
far higher on it than it would in the wild. Regenerate with
`python scripts/generate_sample_data.py`.

`MRFS_1_Union_Budget.csv` is the one real, original dataset here. Note that it
interleaves ministry totals with per-department rows, so `ministry_totals()` selects
only the `Total` rows — summing the raw column double counts.

## Getting better data

`scripts/fetch_real_dataset.py` pulls **[TweetEval]** (sentiment subset) and converts it
to this repo's schema in one command. It is the best available swap-in: 45,615 train /
2,000 validation / 12,284 test real tweets, human-annotated Positive/Neutral/Negative,
distributed under CC BY 3.0 **with the tweet text included** — so unlike most Twitter
datasets it needs no rehydration through the paid X API. It is also the benchmark the
RoBERTa model was evaluated on. Its limitation: general-domain English Twitter, not
Indian budget discourse. It buys realism, not topicality.

```bash
pip install datasets
python scripts/fetch_real_dataset.py --split test --limit 2000
python -m budget_sentiment.run compare -i data/tweeteval_test.csv --scorers textblob transformer
```

For domain-specific Indian political text, these Kaggle datasets look relevant from
their listings — **I have not been able to verify their contents, row counts or
licences**, since Kaggle's pages need JavaScript to render. Check the licence tab and
a data preview before relying on any of them:

- [Indian Election Sentiment Dataset Tweets](https://www.kaggle.com/datasets/noorsaeed/indian-election-sentiment-dataset-tweets) — advertises sentiment labels
- [Indian Election Tweets (2019)](https://www.kaggle.com/datasets/rishabhvyas/indian-election-tweets)
- [Twitter Data — Indian General Election 2019](https://www.kaggle.com/datasets/yogesh239/twitter-data-about-2019-indian-general-election)
- [Election opinion 2019 & 2024](https://www.kaggle.com/datasets/shwethlana/election-opinion-2019-and-2024sentiment-analysis)

Two caveats worth knowing before you go dataset hunting:

1. **X/Twitter's terms restrict redistributing tweet text.** Many academic datasets
   therefore ship only tweet *IDs*, which must be "rehydrated" through the API — and
   that is no longer free at any useful volume. Prefer datasets that include text
   outright, like TweetEval.
2. **Beware machine-labelled "sentiment" datasets.** A large share of Kaggle tweet
   datasets have labels generated by TextBlob or VADER. Benchmarking against those
   reproduces exactly the circularity described above. Confirm the labels are human
   before trusting a number.

Any CSV with a `tweets` column works; add a `label` column of
Positive/Neutral/Negative to unlock `train` and `compare`. Use `--text-column` and
`--label-column` for different names.

## Development

```bash
pip install -e ".[dev,viz,notebook]"
python -m textblob.download_corpora
```

```bash
pytest -m "not slow"
```

154 tests. The `slow` marker covers the 7 transformer tests, which download model
weights — run them with `pytest -m slow`, and everything with plain `pytest`.

```bash
ruff check src tests scripts
```

CI runs the fast suite plus lint on Python 3.11 and 3.12, and separately checks that
the notebook still executes end to end and matches its generator. The transformer
tests are deselected in CI so the build stays fast and does not depend on HuggingFace
Hub availability.

After editing `scripts/build_notebook.py`, regenerate and re-execute:

```bash
python scripts/build_notebook.py && cd notebooks && jupyter nbconvert --to notebook --execute --inplace walkthrough.ipynb
```

## Next steps

- **Fine-tune rather than infer zero-shot.** The RoBERTa numbers above are
  out-of-the-box. Fine-tuning on in-domain budget tweets should beat 0.73 macro-F1.
- **Topic modelling.** Link emotions to specific budget measures — which announcements
  drive anger versus which drive trust — rather than treating the corpus as one blob.
- **Handle code-mixed Hinglish**, which is a large share of real Indian political
  Twitter and which both current backends handle poorly. A multilingual checkpoint
  such as `cardiffnlp/twitter-xlm-roberta-base-sentiment` would be the starting point.
- **Calibration.** The transformer's confidence scores are unvalidated; reliability
  diagrams would show whether they mean anything.

## License

MIT — see [LICENSE](LICENSE).

[TweetEval]: https://huggingface.co/datasets/cardiffnlp/tweet_eval

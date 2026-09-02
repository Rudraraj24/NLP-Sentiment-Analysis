# Union Budget Sentiment Analysis

A sentiment analysis project on public reactions to India's Union Budget 2023-24,
with a short exploratory look at the official ministry-wise budget allocations.

## What's in here

| File | Description |
|---|---|
| `union_budget_sentiment_analysis.ipynb` | Main notebook: cleaning, sentiment scoring, visualizations, a baseline ML classifier, and emotion analysis |
| `sample_budget_tweets.csv` | Sample text data the notebook runs on (see note below) |
| `MRFS_1_Union_Budget.csv` | Official ministry-wise Budget Estimates 2023-24 (revenue/capital/total, ₹ crore) |
| `requirements.txt` | Python dependencies |

## About the data

The tweets originally scraped for this project were lost, so `sample_budget_tweets.csv`
is a small **synthetic, template-generated** dataset built to mirror real Budget 2023
discussion themes (tax slabs, capex, agriculture credit, fiscal deficit, MSME schemes,
etc.). It exists so the notebook is fully reproducible out of the box — it is **not**
real scraped social media data, and the notebook says so explicitly.

To run this on real data, swap in your own CSV with a `tweets` column (or use the
optional Tweepy snippet in the notebook to collect fresh tweets with the X/Twitter API),
and re-run.

`MRFS_1_Union_Budget.csv` is the one real, original dataset in this project.

## Methods

- **Text cleaning:** regex-based removal of URLs, mentions, hashtags, and punctuation
- **Sentiment scoring:** rule-based polarity via [TextBlob](https://textblob.readthedocs.io/)
- **Emotion analysis:** lexicon-based scoring via [NRCLex](https://pypi.org/project/NRCLex/) (anger, fear, joy, trust, etc.)
- **Baseline classifier:** TF-IDF features + Logistic Regression, trained to recover the
  rule-based sentiment labels, as a pipeline sanity check
- **Visualization:** sentiment distribution, word clouds, top bigrams/words, tweet
  length by sentiment, an emotion heatmap, and a bar chart of top ministries by budget

## Setup

```bash
git clone https://github.com/Rudraraj24/NLP-Sentiment-Analysis.git
cd NLP-Sentiment-Analysis
pip install -r requirements.txt
python -m textblob.download_corpora
jupyter notebook union_budget_sentiment_analysis.ipynb
```

## Results (on the sample data)

The notebook produces a sentiment distribution chart, word clouds for positive/negative
tweets, the top bigrams and most frequent words, an NRCLex emotion heatmap by sentiment,
and a baseline classification report. Because the sample data is templated, treat the
classifier's accuracy as a pipeline check rather than a real-world benchmark — the
numbers will look different (and more meaningful) on real scraped tweets.

## Next steps

- Swap in real tweets via the Tweepy snippet in the notebook
- Try a transformer-based sentiment model (e.g. `cardiffnlp/twitter-roberta-base-sentiment`)
  for better accuracy on informal, hashtag-heavy text
- Extend the emotion analysis with topic modeling (e.g. LDA) to see which budget topics
  drive which emotions

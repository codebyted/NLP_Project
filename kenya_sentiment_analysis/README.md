# Sentiment Analysis of Kenyan Political Discourse on Twitter

Classifies ~11.7k Kenyan political tweets (2021, BBI/COVID-era) as
positive, neutral, or negative, and visualizes trends over time and by
hashtag.

## Structure

Just two code files:

```
kenya_sentiment_analysis/
├── data/
│   └── kenya_political_tweets.csv   # raw input
├── outputs/
│   ├── sentiment_results.csv
│   └── charts/
├── main.py                # ALL pipeline logic: cleaning, tokenizing,
│                           # sentiment classification, chart generation,
│                           # and the command-line entry point
├── app.py                 # Streamlit UI — imports directly from main.py
├── tests/                 # pytest tests (run offline with VADER)
├── .env.example           # optional settings (HF_TOKEN, SENTIMENT_BACKEND)
└── requirements.txt
```

`main.py` contains everything: text cleaning, tokenizing, the
sentiment classifier (Transformer + offline fallback), chart
generation, and the pipeline that runs them in order. `app.py` is the
only other code file — it imports functions straight out of `main.py`
(`from main import clean_text, tokenize_batch, SentimentAnalyzer,
COLORS`, etc.) rather than duplicating any of that logic, so there's
exactly one place each piece of logic lives.

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Optional: faster Hugging Face downloads with a token

The Transformer model downloads fine with no token at all — this step is
purely optional, for higher rate limits / slightly faster downloads.

1. Get a free token at https://huggingface.co/settings/tokens
2. Copy `.env.example` to `.env` (same folder as `main.py`)
3. Put your token in it: `HF_TOKEN=hf_your_actual_token`

`main.py` loads `.env` automatically on startup. **Never put a real token
directly in `main.py` or any file you plan to share/submit/commit** — `.env`
is already listed in `.gitignore` and is the one file that's meant to stay
local to your machine only.

### Runs from any folder, with any CSV

`main.py` resolves its default paths relative to its own location, not
whatever folder you happen to be standing in when you run it — so
`python main.py` (or `py main.py`) reads `data/` and writes `outputs/` next
to `main.py` whether you run it from inside the project folder, from your
Desktop, or anywhere else. If it can't find the CSV, it automatically opens
a file picker so you can browse to any tweet CSV on your machine instead of
erroring out.

## Run — command line

```bash
python main.py --input data/kenya_political_tweets.csv --output outputs
```

## Run — interactive UI (Streamlit)

```bash
streamlit run app.py
```

This opens a browser tab (usually http://localhost:8501) with two modes:

- **Analyze a CSV** — upload any tweet CSV, pick which column holds the
  tweet text, click "Run sentiment analysis." Shows a live sentiment
  distribution chart, a sentiment-over-time chart (if a `date` column
  exists), a top-hashtags chart (if a `hashtags` column exists), a
  preview table, and a button to download the full labeled CSV. A
  sidebar slider lets you cap how many rows are processed, trading
  completeness for speed on large files.
- **Analyze a single tweet** — paste any text, get an instant
  positive/neutral/negative verdict plus the exact text the model read.

The sentiment model loads once and is cached for the rest of the
session (`st.cache_resource`), so repeated runs are fast. It's 100%
free and runs entirely on your own machine — no paid API keys, no
usage limits, nothing sent to a third party beyond the one-time model
download from huggingface.co the first time it runs with internet
access.

## Sentiment model — important note

`main.py`'s `SentimentAnalyzer` class is written to use a Hugging Face
Transformer model fine-tuned specifically on tweets,
**cardiffnlp/twitter-roberta-base-sentiment-latest**. This is the
intended production path and needs internet access to huggingface.co
the first time it runs (to download the model weights).

If the model can't be reached, `SentimentAnalyzer` automatically falls
back to **VADER**, a lexicon-based sentiment tool that ships fully
offline. To use VADER on purpose (fast, no download), set
`SENTIMENT_BACKEND=vader` in `.env` or your environment.

The `sentiment_score` column means different things per backend: for the
Transformer it is the model's confidence in the label (0 to 1); for VADER
it is the compound polarity (-1 to +1).

### What the model reads

The classifier sees the tweet almost as written (`model_text`): only
@mentions become `@user` and links become `http`, the same preprocessing
the Cardiff NLP model was trained with. Negations ("not", "never"),
punctuation, capitals and emojis all stay, because they carry sentiment.

Stopword removal is still used, but only for the `keywords` column (word
analysis). Earlier versions classified the stopword-free text, which
deletes "not" and "never": "Raila Odinga will never rule this great
nation" became "raila odinga rule great nation" and was labelled
positive. Fixing this changed 21% of all labels, and 34% of the tweets
that contain a negation.

Columns added to `outputs/sentiment_results.csv`: `model_text` (what was
classified), `cleaned_text` (links, mentions and symbols removed),
`keywords` (stopwords removed), `sentiment` and `sentiment_score`.

## Current results (Transformer model)

11,722 tweets, classified with `cardiffnlp/twitter-roberta-base-sentiment-latest`:

| Sentiment | Share |
| --- | --- |
| Neutral | 63.7% |
| Negative | 20.6% |
| Positive | 15.7% |

The outputs committed before this fix were 73.2% neutral, 18.1% negative
and 8.8% positive.

## Known data quirks worth being aware of

- Only ~10% of tweets have hashtags recorded, so the hashtag chart
  covers a minority slice of the data — treat it as illustrative, not
  representative of overall sentiment.
- Dataset is a snapshot around the 2021 BBI court ruling; sentiment
  patterns are specific to that period, not a general baseline for
  Kenyan political mood.
- `is_retweet` is `False` for every row in this file — despite the
  column existing, no retweets are present to de-duplicate.

## Tests

The tests run offline with the VADER and NLTK fallbacks, so they don't need
torch, transformers or spaCy:

```bash
pip install pandas matplotlib nltk vaderSentiment python-dotenv streamlit pytest
pytest
```

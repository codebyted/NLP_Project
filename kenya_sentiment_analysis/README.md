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

`main.py` resolves paths relative to its own location, not whatever folder
you happen to be standing in when you run it — so `python main.py` (or
`py main.py`) works the same whether you run it from inside the project
folder, from your Desktop, or anywhere else. If it can't find the default
CSV, it automatically opens a file picker so you can browse to any tweet
CSV on your machine instead of erroring out.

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
  positive/neutral/negative verdict plus the cleaned tokens used to
  classify it.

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
offline. The results in `outputs/` right now were generated with the
VADER fallback, because the sandbox this was built in has no route to
huggingface.co. On your own machine (or Colab) with normal internet
access, running `main.py` again will use the Transformer model instead
— re-run it there for the final numbers you'd want to report, since
the Transformer model is meaningfully better at picking up sarcasm,
negation, and code-switched Sheng/Swahili-English phrasing than VADER.

## Current results (VADER fallback, for reference)

Overall split: 40.1% positive, 37.5% neutral, 22.4% negative.

These are directional, not final — re-run with the Transformer model
before drawing conclusions for a report or publication.

## Known data quirks worth being aware of

- Only ~10% of tweets have hashtags recorded, so the hashtag chart
  covers a minority slice of the data — treat it as illustrative, not
  representative of overall sentiment.
- Dataset is a snapshot around the 2021 BBI court ruling; sentiment
  patterns are specific to that period, not a general baseline for
  Kenyan political mood.
- `is_retweet` is `False` for every row in this file — despite the
  column existing, no retweets are present to de-duplicate.

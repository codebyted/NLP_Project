"""
Kenya Political Tweet Sentiment Analysis — full pipeline (single file).

Everything the project needs to go from a raw tweet CSV to labeled
sentiment + charts lives here: text cleaning, tokenizing, the sentiment
classifier (Transformer, with an offline VADER fallback), chart
generation, and the command-line pipeline that ties them together.

app.py (the Streamlit UI) imports directly from this file.

Command-line usage:
    python main.py --input data/kenya_political_tweets.csv --output outputs/
"""

import argparse
import ast
import os
import re
from typing import Dict, List

# Directory this script lives in — used so the script works correctly no
# matter what folder it's launched from (e.g. double-clicked, run via a
# scheduler, or run with a different current working directory).
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Load HF_TOKEN (and any other secrets) from a local .env file if present.
# This file is never bundled/shared — each machine keeps its own, with its
# own token, so the code itself never contains a credential. See
# .env.example for the expected format.
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(SCRIPT_DIR, ".env"))
except ImportError:
    pass  # python-dotenv not installed — HF_TOKEN can still be set as a
          # regular environment variable instead; everything still works,
          # just without the .env convenience.

# Quiet down the transformers/huggingface_hub library's verbose console output
# (model load reports, progress bars, unauthenticated-request notices) — none
# of it indicates a problem, it's just noisy by default.
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# ============================================================================
# PREPROCESSING — text cleaning, tokenizing, loading data
# ============================================================================

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_SYMBOL_RE = re.compile(r"#")
MULTISPACE_RE = re.compile(r"\s+")
NON_ALPHA_RE = re.compile(r"[^a-zA-Z\s]")

_NLP = None  # module-level cache slot so the spaCy model loads only once


def _get_nlp():
    """Lazily load the spaCy pipeline (disable heavy components we don't need)."""
    global _NLP
    if _NLP is None:
        import spacy

        _NLP = spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])
    return _NLP


def load_tweets(csv_path: str) -> pd.DataFrame:
    """Load the raw tweet CSV and apply light structural cleanup."""
    df = pd.read_csv(csv_path)

    # Drop fully empty / malformed rows (there is a handful with all-NaN fields)
    df = df.dropna(subset=["text"]).reset_index(drop=True)

    # Parse dates (source data is DD/MM/YYYY HH:MM)
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M", errors="coerce")

    # Parse the stringified hashtag lists, e.g. "['BBIJudgement']" -> ['BBIJudgement']
    def parse_hashtags(val):
        if pd.isna(val):
            return []
        try:
            parsed = ast.literal_eval(val)
            return parsed if isinstance(parsed, list) else []
        except (ValueError, SyntaxError):
            return []

    df["hashtags_list"] = df["hashtags"].apply(parse_hashtags)

    return df


def normalize_for_model(text: str) -> str:
    """Light normalisation for the sentiment model.

    Keeps everything that carries sentiment: negations such as "not" and
    "never", punctuation, emojis and capitals. Only @mentions and links are
    replaced, the same way the Cardiff NLP model's own preprocessing does
    ("@user" and "http"). VADER also reads negations, punctuation and emojis.
    """
    if not isinstance(text, str):
        return ""
    text = URL_RE.sub("http", text)
    text = MENTION_RE.sub("@user", text)
    return MULTISPACE_RE.sub(" ", text).strip()


def clean_text(text: str) -> str:
    """Strip URLs, @mentions, hashtag symbols, and non-alphabetic noise."""
    if not isinstance(text, str):
        return ""
    text = URL_RE.sub("", text)
    text = MENTION_RE.sub("", text)
    text = HASHTAG_SYMBOL_RE.sub("", text)  # keep the word, drop the '#'
    text = NON_ALPHA_RE.sub(" ", text)
    text = MULTISPACE_RE.sub(" ", text).strip()
    return text


def _nltk_stopwords() -> set:
    """English stopwords from NLTK (downloaded on first use)."""
    import nltk
    from nltk.corpus import stopwords

    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))


def _simple_tokens(text: str, stop_words: set) -> list:
    return [w for w in text.lower().split() if w not in stop_words and len(w) > 1]


def tokenize_and_remove_stopwords(text: str) -> list:
    """Tokenize cleaned text and remove stopwords using spaCy. Use tokenize_batch()
    instead when processing many rows — this single-text version is only efficient
    for one-off (e.g. single tweet) use.

    The tokens are keywords for word-level analysis. Do not classify them:
    stopword lists include "not", "no" and "never", so the sentiment of
    "not good" would flip. Classify normalize_for_model(text) instead."""
    try:
        nlp = _get_nlp()
    except (OSError, ImportError):
        # Fallback: NLTK stopwords if spaCy or its English model isn't installed
        return _simple_tokens(text, _nltk_stopwords())
    doc = nlp(text.lower())
    return [tok.text for tok in doc if not tok.is_stop and not tok.is_space and len(tok.text) > 1]


def tokenize_batch(texts: list, batch_size: int = 200) -> list:
    """Tokenize many texts at once using spaCy's nlp.pipe — dramatically faster
    than calling tokenize_and_remove_stopwords() in a per-row loop, since it
    avoids re-paying spaCy's per-call overhead for every single row."""
    lowered = [t.lower() if isinstance(t, str) else "" for t in texts]
    try:
        nlp = _get_nlp()
    except (OSError, ImportError):
        stop_words = _nltk_stopwords()
        return [_simple_tokens(t, stop_words) for t in lowered]
    return [
        [tok.text for tok in doc if not tok.is_stop and not tok.is_space and len(tok.text) > 1]
        for doc in nlp.pipe(lowered, batch_size=batch_size)
    ]


def preprocess_dataframe(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Add the text columns the pipeline needs (batched for speed):

    - model_text:   what the sentiment model classifies (see normalize_for_model)
    - cleaned_text: URLs, mentions and symbols removed, for reading
    - tokens / keywords: stopword-free words, for word-level analysis only
    """
    df = df.copy()
    df["model_text"] = df[text_col].apply(normalize_for_model)
    df["cleaned_text"] = df[text_col].apply(clean_text)
    df["tokens"] = tokenize_batch(df["cleaned_text"].tolist())
    df["keywords"] = df["tokens"].apply(lambda toks: " ".join(toks))
    return df


# ============================================================================
# SENTIMENT — Transformer primary, VADER offline fallback
# ============================================================================

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

# Cardiff NLP model's raw labels map to these
_LABEL_MAP = {
    "LABEL_0": "negative",
    "LABEL_1": "neutral",
    "LABEL_2": "positive",
    "negative": "negative",
    "neutral": "neutral",
    "positive": "positive",
}


class SentimentAnalyzer:
    """Classifies texts as positive / neutral / negative.

    The "score" of each result depends on the backend: for the Transformer it
    is the model's confidence in the label (0 to 1); for VADER it is the
    compound polarity (-1 to +1).
    """

    def __init__(self, prefer_transformer: bool = True, batch_size: int = 32):
        # SENTIMENT_BACKEND=vader skips the Transformer (no model download;
        # fast, offline runs and tests)
        if os.getenv("SENTIMENT_BACKEND", "").strip().lower() == "vader":
            prefer_transformer = False
        self.batch_size = batch_size
        self.backend = None
        self._pipe = None
        self._vader = None

        if prefer_transformer:
            try:
                from transformers import pipeline
                from transformers.utils import logging as hf_logging

                hf_logging.set_verbosity_error()  # silence the load-report/warning noise

                self._pipe = pipeline(
                    "sentiment-analysis", model=MODEL_NAME, tokenizer=MODEL_NAME
                )
                self.backend = "transformer"
            except Exception as e:  # noqa: BLE001 - want to fall back on any failure
                print(f"[sentiment] Transformer model unavailable ({e.__class__.__name__}); "
                      f"falling back to VADER.")
                self.backend = None

        if self.backend is None:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

            self._vader = SentimentIntensityAnalyzer()
            self.backend = "vader"

    def classify(self, texts: List[str]) -> List[Dict]:
        if self.backend == "transformer":
            return self._classify_transformer(texts)
        return self._classify_vader(texts)

    def _classify_transformer(self, texts: List[str]) -> List[Dict]:
        results = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            batch = [t if t.strip() else "neutral" for t in batch]  # avoid empty-string errors
            out = self._pipe(batch, truncation=True, max_length=128)
            for r in out:
                results.append({
                    "label": _LABEL_MAP.get(r["label"], r["label"].lower()),
                    "score": round(float(r["score"]), 4),
                })
        return results

    def _classify_vader(self, texts: List[str]) -> List[Dict]:
        results = []
        for t in texts:
            scores = self._vader.polarity_scores(t or "")
            compound = scores["compound"]
            if compound >= 0.05:
                label = "positive"
            elif compound <= -0.05:
                label = "negative"
            else:
                label = "neutral"
            results.append({"label": label, "score": round(compound, 4)})
        return results


# ============================================================================
# VISUALIZE — chart generation
# ============================================================================

COLORS = {"positive": "#2E9E5B", "neutral": "#8C8C8C", "negative": "#C0392B"}


def plot_sentiment_distribution(df: pd.DataFrame, out_path: str):
    counts = df["sentiment"].value_counts().reindex(["positive", "neutral", "negative"]).fillna(0)
    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(counts.index, counts.values, color=[COLORS[k] for k in counts.index])
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{int(val)}",
                ha="center", va="bottom", fontsize=10)
    ax.set_title("Overall Sentiment Distribution — Kenyan Political Tweets")
    ax.set_ylabel("Number of tweets")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_sentiment_over_time(df: pd.DataFrame, out_path: str, freq: str = "W"):
    d = df.dropna(subset=["date"]).copy()
    d["period"] = d["date"].dt.to_period(freq).dt.to_timestamp()
    grouped = d.groupby(["period", "sentiment"]).size().unstack(fill_value=0)
    grouped = grouped.reindex(columns=["positive", "neutral", "negative"], fill_value=0)
    shares = grouped.div(grouped.sum(axis=1), axis=0)

    fig, ax = plt.subplots(figsize=(10, 5))
    for label in ["positive", "neutral", "negative"]:
        ax.plot(shares.index, shares[label], label=label, color=COLORS[label], marker="o", markersize=3)
    ax.set_title("Sentiment Share Over Time")
    ax.set_ylabel("Share of tweets")
    ax.set_xlabel("Week")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_top_hashtags(df: pd.DataFrame, out_path: str, top_n: int = 15):
    exploded = df.explode("hashtags_list").dropna(subset=["hashtags_list"])
    if exploded.empty:
        return
    top_tags = exploded["hashtags_list"].value_counts().head(top_n).index.tolist()
    subset = exploded[exploded["hashtags_list"].isin(top_tags)]

    pivot = subset.groupby(["hashtags_list", "sentiment"]).size().unstack(fill_value=0)
    pivot = pivot.reindex(columns=["positive", "neutral", "negative"], fill_value=0)
    pivot = pivot.loc[top_tags]  # preserve frequency order

    fig, ax = plt.subplots(figsize=(9, 7))
    bottom = pd.Series(0, index=pivot.index)
    for label in ["positive", "neutral", "negative"]:
        ax.barh(pivot.index, pivot[label], left=bottom, color=COLORS[label], label=label)
        bottom += pivot[label]
    ax.invert_yaxis()
    ax.set_title(f"Top {top_n} Hashtags by Volume, Colored by Sentiment")
    ax.set_xlabel("Number of tweets")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_all_charts(df: pd.DataFrame, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    plot_sentiment_distribution(df, os.path.join(output_dir, "sentiment_distribution.png"))
    plot_sentiment_over_time(df, os.path.join(output_dir, "sentiment_over_time.png"))
    plot_top_hashtags(df, os.path.join(output_dir, "top_hashtags.png"))


# ============================================================================
# PATH HANDLING — lets this script run from any folder, with any CSV
# ============================================================================

DEFAULT_INPUT = os.path.join(SCRIPT_DIR, "data", "kenya_political_tweets.csv")
DEFAULT_OUTPUT = os.path.join(SCRIPT_DIR, "outputs")

def _prompt_for_csv_path() -> str:
    """Fallback used when the CSV can't be found automatically: open a file
    picker so the user can browse to any CSV, anywhere on their machine. Falls
    back to a plain text prompt if a graphical file dialog isn't available
    (e.g. running over SSH with no display)."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()  # hide the empty main window, we only want the dialog
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(
            title="Select a tweet CSV file",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        root.destroy()
        return path
    except Exception:
        return input("Enter the full path to your tweet CSV file: ").strip().strip('"')


def resolve_input_path(input_path: str) -> str:
    """Locate the input CSV so this script works from ANY folder:
    1. Use the path as-is if it exists (absolute, or relative to the
       current working directory).
    2. Otherwise try it relative to this script's own folder (handles the
       common case of double-clicking the script or running it from a
       different working directory than expected).
    3. Otherwise fall back to an upload/browse prompt so the user can point
       at any CSV on disk, instead of the pipeline just failing."""
    if os.path.isfile(input_path):
        return input_path

    candidate = os.path.join(SCRIPT_DIR, input_path)
    if os.path.isfile(candidate):
        return candidate

    print(f"Couldn't find '{input_path}'. Please choose your tweet CSV file...")
    chosen = _prompt_for_csv_path()
    if not chosen or not os.path.isfile(chosen):
        raise FileNotFoundError(
            f"No valid CSV was selected (looked for '{input_path}', "
            f"and '{candidate}')."
        )
    return chosen


# ============================================================================
# PIPELINE — command-line entry point that ties everything together
# ============================================================================

def run_pipeline(input_csv: str, output_dir: str):
    input_csv = resolve_input_path(input_csv)
    os.makedirs(output_dir, exist_ok=True)

    print(f"[1/4] Loading tweets from {input_csv} ...")
    df = load_tweets(input_csv)
    print(f"      {len(df)} tweets loaded.")

    print("[2/4] Cleaning and tokenizing text ...")
    df = preprocess_dataframe(df)

    print("[3/4] Running sentiment analysis ...")
    analyzer = SentimentAnalyzer()
    print(f"      Backend in use: {analyzer.backend}"
          + ("  (Transformer model unreachable in this environment — "
             "using offline VADER as a stand-in. See README for details.)"
             if analyzer.backend == "vader" else ""))
    results = analyzer.classify(df["model_text"].tolist())
    df["sentiment"] = [r["label"] for r in results]
    df["sentiment_score"] = [r["score"] for r in results]

    results_path = os.path.join(output_dir, "sentiment_results.csv")
    df.drop(columns=["tokens"]).to_csv(results_path, index=False)
    print(f"      Saved labeled results to {results_path}")

    print("[4/4] Generating visualizations ...")
    charts_dir = os.path.join(output_dir, "charts")
    generate_all_charts(df, charts_dir)
    print(f"      Charts saved to {charts_dir}/")

    # Console summary
    print("\n--- Summary ---")
    print(df["sentiment"].value_counts(normalize=True).round(3).to_string())

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Defaults live next to this script, so `python main.py` behaves the same
    # from any folder. Explicit relative paths are relative to the current folder.
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run_pipeline(args.input, args.output)

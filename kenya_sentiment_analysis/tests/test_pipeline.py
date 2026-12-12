import os

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import main

APP = os.path.join(os.path.dirname(main.__file__), "app.py")


@pytest.fixture
def vader(monkeypatch):
    monkeypatch.setenv("SENTIMENT_BACKEND", "vader")
    return main.SentimentAnalyzer()


def test_model_text_keeps_negations_punctuation_and_emoji():
    text = "@Ruto This is NOT good!!! 😡 https://t.co/abc #BBI"
    assert main.normalize_for_model(text) == "@user This is NOT good!!! 😡 http #BBI"


def test_negation_is_classified_as_negative(vader):
    df = main.preprocess_dataframe(pd.DataFrame({"text": ["This government is not good"]}))

    assert "not" in df.loc[0, "model_text"]
    assert "not" not in df.loc[0, "tokens"]  # keywords drop stopwords...
    label = vader.classify(df["model_text"].tolist())[0]["label"]
    assert label == "negative"  # ...but the verdict uses the full text


def test_transformer_labels_are_mapped_and_empty_text_is_safe(vader):
    seen = []

    def fake_pipe(batch, **kwargs):
        seen.extend(batch)
        return [{"label": "LABEL_2", "score": 0.91}, {"label": "negative", "score": 0.5}]

    vader.backend, vader._pipe = "transformer", fake_pipe
    out = vader.classify(["great", "   "])

    assert [r["label"] for r in out] == ["positive", "negative"]
    assert all(t.strip() for t in seen)


def test_load_tweets_parses_dates_and_hashtags(tmp_path):
    csv = tmp_path / "tweets.csv"
    pd.DataFrame({
        "date": ["22/05/2021 13:10", "01/06/2021 08:00", None],
        "text": ["One #BBI", "Two", None],
        "hashtags": ["['BBI']", None, None],
    }).to_csv(csv, index=False)

    df = main.load_tweets(str(csv))

    assert len(df) == 2  # the row without text is dropped
    assert df.loc[0, "date"] == pd.Timestamp("2021-05-22 13:10")
    assert df.loc[0, "hashtags_list"] == ["BBI"]
    assert df.loc[1, "hashtags_list"] == []


def test_run_pipeline_writes_results_and_charts(tmp_path, monkeypatch):
    monkeypatch.setenv("SENTIMENT_BACKEND", "vader")
    csv = tmp_path / "tweets.csv"
    pd.DataFrame({
        "date": ["22/05/2021 13:10", "29/05/2021 09:00", "05/06/2021 18:30"],
        "text": ["I love this! #BBI", "This is terrible #BBI", "The court sits today"],
        "hashtags": ["['BBI']", "['BBI']", None],
    }).to_csv(csv, index=False)

    df = main.run_pipeline(str(csv), str(tmp_path / "out"))

    results = pd.read_csv(tmp_path / "out" / "sentiment_results.csv")
    assert {"model_text", "keywords", "sentiment", "sentiment_score"} <= set(results.columns)
    assert list(df["sentiment"]) == ["positive", "negative", "neutral"]
    for chart in ("sentiment_distribution", "sentiment_over_time", "top_hashtags"):
        assert (tmp_path / "out" / "charts" / f"{chart}.png").exists()


def test_app_single_tweet_respects_negation(monkeypatch):
    monkeypatch.setenv("SENTIMENT_BACKEND", "vader")
    at = AppTest.from_file(APP, default_timeout=120).run()

    at.text_area[0].input("I do not trust this deal")
    at.button[0].click().run()

    assert not at.exception
    assert any("NEGATIVE" in m.value for m in at.markdown)

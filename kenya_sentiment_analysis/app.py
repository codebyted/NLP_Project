"""
Streamlit UI for the Kenyan political tweet sentiment pipeline.

Two modes:
  - Upload a CSV of tweets  -> runs the full pipeline, shows charts,
    lets you download the labeled results.
  - Paste a single tweet    -> instant sentiment verdict.

Run with:
    streamlit run app.py
"""

import ast
import time

import pandas as pd
import streamlit as st

from main import clean_text, tokenize_and_remove_stopwords, tokenize_batch
from main import SentimentAnalyzer
from main import COLORS

st.set_page_config(
    page_title="Kenya Political Sentiment",
    page_icon="🇰🇪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .hero {
        background: linear-gradient(120deg, #0B3D2E 0%, #146C43 55%, #1E8449 100%);
        padding: 2.1rem 2.4rem;
        border-radius: 18px;
        color: white;
        margin-bottom: 1.6rem;
        box-shadow: 0 8px 24px rgba(20, 108, 67, 0.25);
    }
    .hero h1 {
        margin: 0 0 0.35rem 0;
        font-size: 2rem;
        font-weight: 800;
        color: white;
    }
    .hero p {
        margin: 0;
        opacity: 0.92;
        font-size: 1.02rem;
    }

    .card {
        background: var(--background-color, #ffffff);
        border: 1px solid rgba(120,120,120,0.15);
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.04);
        margin-bottom: 1rem;
    }

    div[data-testid="stMetric"] {
        background: rgba(120,120,120,0.06);
        border-radius: 12px;
        padding: 0.8rem 0.6rem 0.5rem 0.6rem;
        border: 1px solid rgba(120,120,120,0.12);
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        padding: 10px 18px;
        font-weight: 600;
    }

    .badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        color: white;
    }
    .badge-positive { background-color: #2E9E5B; }
    .badge-neutral  { background-color: #8C8C8C; }
    .badge-negative { background-color: #C0392B; }

    .stButton>button {
        border-radius: 10px;
        font-weight: 700;
        padding: 0.55rem 1.4rem;
    }

    section[data-testid="stSidebar"] {
        border-right: 1px solid rgba(120,120,120,0.15);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading sentiment model (first run only)...")
def get_analyzer():
    return SentimentAnalyzer()


@st.cache_data(show_spinner=False)
def read_csv_cached(file_bytes: bytes) -> pd.DataFrame:
    import io
    return pd.read_csv(io.BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def clean_and_tokenize_cached(texts: tuple, file_hash: str) -> pd.DataFrame:
    """Cached so re-running with the same file + column doesn't redo this work.
    file_hash is just a cache key, not otherwise used."""
    cleaned = [clean_text(t) for t in texts]
    tokens = tokenize_batch(cleaned)
    cleaned_for_model = [" ".join(t) for t in tokens]
    return pd.DataFrame({"cleaned_text": cleaned, "tokens": tokens, "cleaned_text_for_model": cleaned_for_model})


def parse_hashtags_col(df: pd.DataFrame) -> pd.DataFrame:
    if "hashtags" in df.columns:
        def parse_hashtags(val):
            if pd.isna(val):
                return []
            try:
                parsed = ast.literal_eval(val)
                return parsed if isinstance(parsed, list) else []
            except (ValueError, SyntaxError):
                return []
        df["hashtags_list"] = df["hashtags"].apply(parse_hashtags)
    else:
        df["hashtags_list"] = [[] for _ in range(len(df))]
    return df


def classify_with_progress(texts: list, analyzer, chunk_size: int = 200) -> list:
    """Classify in visible chunks so the UI shows real progress instead of
    one long blocking spinner."""
    results = []
    progress = st.progress(0, text="Classifying sentiment...")
    n = len(texts)
    for i in range(0, n, chunk_size):
        chunk = texts[i : i + chunk_size]
        results.extend(analyzer.classify(chunk))
        done = min(i + chunk_size, n)
        progress.progress(done / n, text=f"Classifying sentiment... {done}/{n}")
    progress.empty()
    return results


def sentiment_badge(label: str) -> str:
    return f'<span class="badge badge-{label}">{label.upper()}</span>'


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🇰🇪 About")
    st.write(
        "Classifies Kenyan political tweets as **positive**, **neutral**, "
        "or **negative** using a tweet-tuned Transformer model, with a "
        "fully offline fallback if no internet is available."
    )
    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    max_rows = st.slider(
        "Max rows to process (speed vs. completeness)",
        min_value=200, max_value=10000, value=2000, step=200,
        help="Lower = faster. Raise this once you've confirmed everything works.",
    )
    chunk_size = st.select_slider(
        "Batch size", options=[50, 100, 200, 400], value=200,
        help="Larger batches are faster per-row but show progress less often.",
    )
    st.markdown("---")
    st.caption("Runs 100% locally — free, no API keys, no rate limits.")

# --------------------------------------------------------------------------
# Hero header
# --------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🇰🇪 Kenyan Political Tweet Sentiment Analyzer</h1>
        <p>Upload a dataset or paste a single tweet to see public sentiment, instantly.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

backend_slot = st.empty()

tab_csv, tab_single = st.tabs(["📊  Analyze a CSV", "💬  Analyze a single tweet"])

# ---------------------------------------------------------------- CSV TAB ---
with tab_csv:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### 1. Upload your data")
    uploaded = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)

    if uploaded is not None:
        file_bytes = uploaded.getvalue()
        t0 = time.time()
        raw_df = read_csv_cached(file_bytes)
        total_rows = len(raw_df)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### 2. Configure")
        c1, c2 = st.columns([2, 1])
        with c1:
            default_col = "text" if "text" in raw_df.columns else raw_df.columns[0]
            text_col = st.selectbox(
                "Which column holds the tweet text?",
                options=list(raw_df.columns),
                index=list(raw_df.columns).index(default_col),
            )
        with c2:
            st.metric("Rows in file", f"{total_rows:,}")
            if total_rows > max_rows:
                st.caption(f"⚡ Will process first {max_rows:,} rows (see sidebar) for speed.")

        with st.expander("Preview raw data"):
            st.dataframe(raw_df.head(5), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        date_col = "date" if "date" in raw_df.columns else None

        run = st.button("🚀 Run sentiment analysis", type="primary")

        if run:
            work_df = raw_df.dropna(subset=[text_col]).reset_index(drop=True)
            if len(work_df) > max_rows:
                work_df = work_df.head(max_rows)
            if date_col:
                work_df["date"] = pd.to_datetime(work_df[date_col], errors="coerce", dayfirst=True)

            file_hash = str(hash(file_bytes))[:16]
            pre = clean_and_tokenize_cached(tuple(work_df[text_col].tolist()), file_hash)
            work_df = pd.concat([work_df.reset_index(drop=True), pre.reset_index(drop=True)], axis=1)
            work_df = parse_hashtags_col(work_df)

            analyzer = get_analyzer()
            results = classify_with_progress(
                work_df["cleaned_text_for_model"].tolist(), analyzer, chunk_size=chunk_size
            )
            work_df["sentiment"] = [r["label"] for r in results]
            work_df["sentiment_score"] = [r["score"] for r in results]

            elapsed = time.time() - t0
            backend_slot.info(
                f"🧠 Backend: **{analyzer.backend}**  •  ✅ Processed **{len(work_df):,}** tweets in **{elapsed:.1f}s**"
            )

            counts = work_df["sentiment"].value_counts()
            st.markdown("#### 3. Results")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("🟢 Positive", int(counts.get("positive", 0)))
            m2.metric("⚪ Neutral", int(counts.get("neutral", 0)))
            m3.metric("🔴 Negative", int(counts.get("negative", 0)))
            m4.metric("⏱️ Speed", f"{len(work_df)/max(elapsed,0.01):.0f} tw/s")

            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown("**Sentiment distribution**")
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(5, 3.4))
                plot_counts = counts.reindex(["positive", "neutral", "negative"]).fillna(0)
                ax.bar(plot_counts.index, plot_counts.values,
                       color=[COLORS[k] for k in plot_counts.index])
                ax.set_ylabel("Tweets")
                ax.spines[["top", "right"]].set_visible(False)
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            with chart_col2:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                if date_col and work_df["date"].notna().any():
                    st.markdown("**Sentiment share over time**")
                    d = work_df.dropna(subset=["date"]).copy()
                    d["period"] = d["date"].dt.to_period("W").dt.to_timestamp()
                    grouped = d.groupby(["period", "sentiment"]).size().unstack(fill_value=0)
                    grouped = grouped.reindex(columns=["positive", "neutral", "negative"], fill_value=0)
                    shares = grouped.div(grouped.sum(axis=1), axis=0)
                    st.line_chart(shares, color=["#2E9E5B", "#8C8C8C", "#C0392B"])
                else:
                    st.markdown("**Top hashtags by sentiment**")
                    exploded = work_df.explode("hashtags_list").dropna(subset=["hashtags_list"])
                    if len(exploded):
                        top_tags = exploded["hashtags_list"].value_counts().head(10).index.tolist()
                        subset = exploded[exploded["hashtags_list"].isin(top_tags)]
                        pivot = subset.groupby(["hashtags_list", "sentiment"]).size().unstack(fill_value=0)
                        pivot = pivot.reindex(columns=["positive", "neutral", "negative"], fill_value=0).loc[top_tags]
                        st.bar_chart(pivot, color=["#2E9E5B", "#8C8C8C", "#C0392B"])
                    else:
                        st.caption("No hashtag data in this file.")
                st.markdown('</div>', unsafe_allow_html=True)

            if date_col and work_df["hashtags_list"].apply(len).sum() > 0:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown("**Top hashtags by sentiment**")
                exploded = work_df.explode("hashtags_list").dropna(subset=["hashtags_list"])
                top_tags = exploded["hashtags_list"].value_counts().head(15).index.tolist()
                subset = exploded[exploded["hashtags_list"].isin(top_tags)]
                pivot = subset.groupby(["hashtags_list", "sentiment"]).size().unstack(fill_value=0)
                pivot = pivot.reindex(columns=["positive", "neutral", "negative"], fill_value=0).loc[top_tags]
                st.bar_chart(pivot, color=["#2E9E5B", "#8C8C8C", "#C0392B"])
                st.markdown('</div>', unsafe_allow_html=True)

            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("**Labeled results**")
            display_cols = [text_col, "sentiment", "sentiment_score"]
            st.dataframe(work_df[display_cols].head(50), use_container_width=True)

            csv_bytes = work_df.drop(columns=["tokens"]).to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download full labeled CSV",
                data=csv_bytes,
                file_name="sentiment_results.csv",
                mime="text/csv",
            )
            st.markdown('</div>', unsafe_allow_html=True)

# ------------------------------------------------------------- SINGLE TAB ---
with tab_single:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### Paste a tweet")
    tweet_text = st.text_area(
        "Tweet text", height=100, label_visibility="collapsed",
        placeholder="e.g. Uhuru Kenyatta has done a great job for the country",
    )
    analyze_clicked = st.button("🔍 Analyze tweet", type="primary")
    st.markdown('</div>', unsafe_allow_html=True)

    if analyze_clicked:
        if not tweet_text.strip():
            st.warning("Type or paste some text first.")
        else:
            analyzer = get_analyzer()
            backend_slot.info(f"🧠 Backend: **{analyzer.backend}**")

            cleaned = clean_text(tweet_text)
            tokens = tokenize_and_remove_stopwords(cleaned)
            cleaned_for_model = " ".join(tokens)

            result = analyzer.classify([cleaned_for_model])[0]
            label, score = result["label"], result["score"]

            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown(f"### {sentiment_badge(label)}  &nbsp; score: `{score:+.3f}`", unsafe_allow_html=True)
            with st.expander("See cleaned text / tokens used for classification"):
                st.write("**Cleaned text:**", cleaned)
                st.write("**Tokens:**", tokens)
            st.markdown('</div>', unsafe_allow_html=True)

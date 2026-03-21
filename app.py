import streamlit as st
import re
import nltk
from textblob import TextBlob
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------- VADER DOWNLOAD ----------------------
def ensure_vader():
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)

ensure_vader()
vader = SentimentIntensityAnalyzer()

# ---------------------- DOMAIN LEXICONS ----------------------
CUSTOM_POS = {
    "smooth","useful","helpful","intuitive","responsive","appreciate",
    "recommend","amazing","excellent","satisfied","great experience",
    "works well","fast","like","love"
}

CUSTOM_NEG = {
    "laggy","buggy","confusing","slow","crash","bad experience",
    "terrible","disappointed","not working","needs improvement",
    "worst","poor","freezes","hangs"
}

CUSTOM_NEG_PHRASES = {
    "below average": -0.40,
    "not good": -0.35,
    "needs improvement": -0.30,
    "not satisfied": -0.40,
    "expected more": -0.25,
    "not up to the mark": -0.35,
    "doesn't work properly": -0.30,
    "does not work": -0.30,
    "doesnt work": -0.30,
    "did not work": -0.30,
    "this is not working": -0.30,
    "disappointed": -0.40,
    "unsatisfactory": -0.40,
    "poor experience": -0.35,
    "not as expected": -0.25,
}

NEUTRAL_PHRASES = {
    "not happy not sad",
    "not good not bad",
    "neither happy nor sad",
    "neither good nor bad",
    "nothing special",
    "okay i guess",
    "fine i guess",
    "it's okay i guess",
}

BOOSTERS = {"very","extremely","really","so","too","absolutely","highly",
            "incredibly","utterly","completely","slightly","quite"}

NEGATIONS = {"not","no","never","none","n't","hardly","rarely","without"}

# ---------------------- PREPROCESSING TO HANDLE CONTRACTIONS ----------------------
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"\bidont\b", "i don't", text)
    text = re.sub(r"\bdoesnt\b", "doesn't", text)
    text = re.sub(r"\bdidnt\b", "didn't", text)
    text = re.sub(r"\bcant\b", "can't", text)
    text = re.sub(r"\bwont\b", "won't", text)
    text = re.sub(r"\bshouldnt\b", "shouldn't", text)
    # More replacements as needed
    return text

# ---------------------- UTILITIES ----------------------
def normalize_text(text):
    if not isinstance(text, str):
        text = str(text)
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"[“”„‟❝❞`’‘']", "'", text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def count_boosters(text):
    tokens = re.findall(r"\b\w+\b", text.lower())
    return sum(1 for t in tokens if t in BOOSTERS)

def uppercase_ratio(text):
    words = re.findall(r"\b\w+\b", text)
    if not words: return 0
    upper = sum(1 for w in words if w.isalpha() and w.isupper())
    return upper / len(words)

def contrast_split_weighting(text, base_fn):
    parts = re.split(r'(?i)\bbut\b|\bhowever\b|\bthough\b', text)
    if len(parts) <= 1:
        return base_fn(text)
    last = parts[-1].strip()
    other = " ".join(p.strip() for p in parts[:-1] if p.strip())
    return 0.6 * base_fn(last) + 0.4 * base_fn(other)

# ---------------------- IMPROVED ENHANCED TEXTBLOB WITH NEGATION SCOPE ----------------------
def enhanced_textblob_score(text):
    text = normalize_text(text)
    text = preprocess_text(text)
    tb = TextBlob(text)
    subj = tb.sentiment.subjectivity
    sentences = list(tb.sentences)
    if not sentences:
        return tb.sentiment.polarity

    total_words = sum(len(s.words) for s in sentences)
    s_score = 0.0

    for s in sentences:
        s_text = str(s).lower()
        tokens = s_text.split()
        polarity_sum = 0.0
        negation_window = 0

        # Apply phrase deltas once per sentence (not per token)
        for phrase, delta in CUSTOM_NEG_PHRASES.items():
            if phrase in s_text:
                polarity_sum += delta

        for i, w in enumerate(tokens):
            token_polarity = 0.0

            # Start negation window BEFORE computing polarity so the
            # word immediately following the negation is also flipped
            if w in NEGATIONS:
                negation_window = 3  # window size can be tuned

            # Base polarity from lexicons
            if w in CUSTOM_POS:
                token_polarity += 0.08
            if w in CUSTOM_NEG:
                token_polarity -= 0.10

            # Flip polarity if within negation window
            if negation_window > 0:
                token_polarity = -token_polarity
                negation_window -= 1

            polarity_sum += token_polarity

        # Combine with TextBlob polarity weighted by sentence length 
        combined_sp = ((polarity_sum + s.sentiment.polarity) / 2) * (len(s.words) / total_words)
        s_score += combined_sp

    b = count_boosters(text)
    if b:
        s_score *= (1 + 0.12 * min(b, 3))

    if text.count("!"):
        s_score *= 1.08
    if uppercase_ratio(text) > 0.25:
        s_score *= 1.08

    if subj > 0.6:
        s_score *= (1 + (subj - 0.6) * 0.15)

    s_score = max(-1, min(1, s_score))
    return s_score, subj

# ---------------------- VADER and lexicon scores unchanged ----------------------
def vader_score(text):
    return vader.polarity_scores(text)["compound"]

def lexicon_score(text):
    text_l = text.lower()
    tokens = re.findall(r"\b\w+\b", text_l)
    pos_count = sum(1 for t in tokens if t in CUSTOM_POS)
    neg_count = sum(1 for t in tokens if t in CUSTOM_NEG)

    if pos_count + neg_count == 0:
        delta = 0
        for phrase, d in CUSTOM_NEG_PHRASES.items():
            if phrase in text_l:
                delta += d
        return max(-1, min(1, delta))

    score = (pos_count - neg_count) / (pos_count + neg_count)
    return max(-1, min(1, score * 0.7))

# ---------------------- ENSEMBLE ----------------------
def ensemble_score(text, supervised_pipe=None, weights=None):
    text = normalize_text(text)
    text = preprocess_text(text)
    text_l = text.lower().strip()

    # Neutral phrase override
    for phrase in NEUTRAL_PHRASES:
        if phrase in text_l:
            return 0.0, 0.0

    v = vader_score(text)
    tb, subj = enhanced_textblob_score(text)
    lx = lexicon_score(text)

    if weights is None:
        weights = {"vader": 0.40, "textblob": 0.40, "lexicon": 0.20}

    if supervised_pipe is not None:
        try:
            proba = supervised_pipe.predict_proba([text])[0]
            classes = list(supervised_pipe.classes_)
            pos_p = proba[classes.index("Positive")] if "Positive" in classes else 0
            neg_p = proba[classes.index("Negative")] if "Negative" in classes else 0

            ml_score = pos_p - neg_p
            final = 0.6 * ml_score + 0.25 * v + 0.10 * tb + 0.05 * lx
        except (ValueError, IndexError, AttributeError):
            final = weights["vader"] * v + weights["textblob"] * tb + weights["lexicon"] * lx
    else:
        final = weights["vader"] * v + weights["textblob"] * tb + weights["lexicon"] * lx

    # Negation with positive words decrease adjustment
    if any(n in text_l for n in NEGATIONS) and any(p in text_l for p in ["good","great","love","like"]):
        final -= 0.25

    final = max(-1, min(1, final))
    return final, subj

def score_to_label(score, sensitive=True, pos_thresh=0.15, neg_thresh=-0.15):
    # sensitive=True lowers the bar for positive/negative classification
    margin = 0.05 if sensitive else 0
    if score >= pos_thresh - margin:
        return "Positive"
    if score <= neg_thresh + margin:
        return "Negative"
    return "Neutral"

# ---------------------- STREAMLIT UI ----------------------
st.set_page_config(page_title="Hybrid Sentiment Analyzer", layout="centered")

st.markdown("""
<style>
/* Required to allow background to fill viewport */
html, body {
    height: 100% !important;
    margin: 0;
    padding: 0;
}

/* Apply background image to the actual scroll container */
[data-testid="stAppViewContainer"] {
    background-image: url("https://tse1.mm.bing.net/th/id/OIP.Dtl7UI5Ht8CedH1TAfT4NwHaEK?pid=Api&P=0&h=180") !important;
    background-size: cover !important;
    background-repeat: no-repeat !important;
    background-position: center center !important;
    background-attachment: fixed !important;
}

/* Ensure inner main container does not cover the background */
[data-testid="stAppViewContainer"] > .main {
    background: transparent !important;
    min-height: 100vh !important;
}

/* Your existing UI styles remain unchanged */
.title {
    text-align:center;
    font-size:44px;
    font-weight:800;
    color: #ccff33;
}
textarea {
    background-color: rgba(0,0,0,0.45) !important;
    border-radius:12px !important;
    border:1px solid #8a2be2 !important;
    color: white !important;
}
.result-box {
    background: rgba(0,0,0,0.45);
    border-radius:12px;
    padding:14px;
    text-align:center;
    font-weight:700;
    border:2px solid #00ffff;
}
h1,h2,h3,h4,h5,h6,.css-1v0mbdj {
    color: white !important;
}
[data-testid="stSidebar"] h2 {
    color: white !important;
}
</style>
""", unsafe_allow_html=True)


st.markdown("<h1 class='title'>Hybrid Sentiment Analyzer</h1>", unsafe_allow_html=True)

st.subheader("🔹 Analyze Single Text Input")
text_input = st.text_area("Enter feedback here:", height=120)

if st.button("Analyze"):
    if text_input.strip():
        weights = {"vader": 0.40, "textblob": 0.40, "lexicon": 0.20}
        pos_thresh = 0.15
        neg_thresh = -0.15
        sensitive_mode = True

        score, subj = ensemble_score(text_input, weights=weights)
        label = score_to_label(score, sensitive=sensitive_mode, pos_thresh=pos_thresh, neg_thresh=neg_thresh)

        color_map = {"Positive": "#00ff88", "Negative": "#ff5555", "Neutral": "#ffcc00"}
        st.markdown(
            f"<div class='result-box' style='color:{color_map[label]}'>{label} Sentiment</div>",
            unsafe_allow_html=True,
        )

st.markdown("---")
st.subheader("📂 Bulk CSV Analysis")

uploaded = st.file_uploader("Upload CSV with 'feedback' column", type=["csv"], key="bulk")

if uploaded:
    try:
        df = pd.read_csv(uploaded, encoding='latin1')  # specify encoding to avoid utf-8 errors
        if "feedback" not in df.columns:
            st.error("CSV must contain a 'feedback' column.")
        else:
            weights = {"vader": 0.40, "textblob": 0.40, "lexicon": 0.20}
            pos_thresh = 0.15
            neg_thresh = -0.15
            sensitive_mode = True

            progress = st.progress(0, text="Analysing feedback...")
            total = len(df)
            scores, subjs = [], []
            for i, text in enumerate(df["feedback"].astype(str)):
                s, sub = ensemble_score(text, weights=weights)
                scores.append(s)
                subjs.append(sub)
                if i % max(1, total // 100) == 0:
                    progress.progress((i + 1) / total, text=f"Analysing row {i+1} of {total}…")
            progress.empty()

            df["score"] = scores
            df["subjectivity"] = subjs
            df["sentiment"] = df["score"].apply(
                lambda s: score_to_label(s, sensitive=sensitive_mode, pos_thresh=pos_thresh, neg_thresh=neg_thresh)
            )
            st.dataframe(df.head(1000), use_container_width=True)

            st.markdown("### Sentiment Score Distribution")
            fig, ax = plt.subplots()
            ax.hist(df["score"], bins=30, color="#00ffff", alpha=0.7)
            ax.set_xlabel("Sentiment Score")
            ax.set_ylabel("Count")
            st.pyplot(fig)
    except Exception as e:
        st.error(f"Error processing uploaded CSV: {e}")
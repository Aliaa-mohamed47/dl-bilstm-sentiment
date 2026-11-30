import html
import re
import string
import pandas as pd
import nltk
from nltk.corpus import stopwords

# Ensure NLTK English stopwords are available
try:
    STOPWORDS = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOPWORDS = set(stopwords.words("english"))

# Common negation contractions mapping (used in improved preprocessing only)
NEGATION_CONTRACTIONS = {
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not",
    "weren't": "were not", "haven't": "have not", "hasn't": "has not",
    "hadn't": "had not", "won't": "will not", "wouldn't": "would not",
    "can't": "can not", "cannot": "can not", "couldn't": "could not",
    "shouldn't": "should not", "mustn't": "must not", "needn't": "need not",
    "shan't": "shall not", "mightn't": "might not", "ain't": "is not",
    "dont": "do not", "doesnt": "does not", "didnt": "did not",
    "isnt": "is not", "arent": "are not", "wasnt": "was not",
    "werent": "were not", "wont": "will not", "wouldnt": "would not",
    "cant": "can not", "couldnt": "could not", "shouldnt": "should not",
}

KEEP_NEGATIONS = {"not", "no", "never", "neither", "nor", "against", "but", "however"}


def clean_text_paper(text: str) -> str:
    """
    Exact text preprocessing pipeline from the original paper (Section IV-B):
    1. Replace literal escape sequences (\n, \r, \t, \") with spaces.
    2. Convert text to lowercase.
    3. Remove all punctuation marks.
    4. Remove all English NLTK stopwords (no lemmatization or stemming).
    """
    if not isinstance(text, str):
        text = str(text)

    text = text.replace("\\n", " ").replace("\\r", " ").replace("\\t", " ").replace('\\"', " ")
    text = text.lower()
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    tokens = [w for w in text.split() if w not in STOPWORDS]
    return " ".join(tokens)


def clean_text_improved(text: str) -> str:
    """
    Enhanced text preprocessing pipeline for the bonus experiment:
    1. Unescape HTML entities and literal escape sequences (\n, \r, \t, \").
    2. Lowercase text and expand negation contractions (e.g., don't -> do not).
    3. Normalize repeated characters exceeding two occurrences (e.g., sooooo -> soo).
    4. Remove punctuation and digits while preserving negation and contrast words.
    """
    if not isinstance(text, str):
        text = str(text)

    text = html.unescape(text)
    text = text.replace("\\n", " ").replace("\\r", " ").replace("\\t", " ").replace('\\"', " ")
    text = text.lower()

    # Expand negation contractions before stripping punctuation
    words = [NEGATION_CONTRACTIONS.get(w, w) for w in text.split()]
    text = " ".join(words)

    # Normalize elongated words (3 or more repeated characters -> 2 characters)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)

    # Remove punctuation and standalone/embedded digits
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    text = re.sub(r"\d+", " ", text)

    improved_stopwords = STOPWORDS - KEEP_NEGATIONS
    tokens = [w for w in text.split() if w not in improved_stopwords]
    return " ".join(tokens)


def preprocess_text(text: str, mode: str = "paper") -> str:
    """Unified team interface: dispatches to 'paper' or 'improved' preprocessing."""
    if mode == "paper":
        return clean_text_paper(text)
    elif mode == "improved":
        return clean_text_improved(text)
    else:
        raise ValueError(f"Unknown preprocessing mode: {mode}. Use 'paper' or 'improved'.")


if __name__ == "__main__":
    train_df = pd.read_csv("data/processed/train.csv")

    print("=== 1. Sample Comparison: Raw vs Paper vs Improved ===")
    for i in range(3):
        raw = train_df["text"].iloc[i]
        p_txt = clean_text_paper(raw)
        i_txt = clean_text_improved(raw)
        print(f"\n[Review {i+1}] (Label: {train_df['label'].iloc[i]})")
        print("RAW     :", raw[:140])
        print("PAPER   :", p_txt[:140])
        print("IMPROVED:", i_txt[:140])

    paper_clean = train_df["text"].apply(clean_text_paper)
    imp_clean = train_df["text"].apply(clean_text_improved)

    print("\n=== 2. Empty Rows & Length Audit After Cleaning (Train = 48,000) ===")
    print("Empty rows (paper)   :", (paper_clean.str.strip() == "").sum())
    print("Empty rows (improved):", (imp_clean.str.strip() == "").sum())

    p_lens = paper_clean.str.split().str.len()
    i_lens = imp_clean.str.split().str.len()
    print(f"Paper lengths    -> Mean: {p_lens.mean():.1f} | 95%: {p_lens.quantile(0.95):.0f} | 98%: {p_lens.quantile(0.98):.0f} | Max: {p_lens.max()}")
    print(f"Improved lengths -> Mean: {i_lens.mean():.1f} | 95%: {i_lens.quantile(0.95):.0f} | 98%: {i_lens.quantile(0.98):.0f} | Max: {i_lens.max()}")
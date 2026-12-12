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

# Irregular negation contractions (applied via regex before punctuation removal)
IRREGULAR_NEGATIONS = [
    (r"\bwon't\b", "will not"),
    (r"\bcan't\b", "cannot"),
    (r"\bcannot\b", "can not"),
    (r"\bshan't\b", "shall not"),
    (r"\bain't\b", "is not"),
    (r"\bwont\b", "will not"),
    (r"\bcant\b", "can not"),
    (r"\bdont\b", "do not"),
    (r"\bdoesnt\b", "does not"),
    (r"\bdidnt\b", "did not"),
    (r"\bisnt\b", "is not"),
    (r"\barent\b", "are not"),
    (r"\bwasnt\b", "was not"),
    (r"\bwerent\b", "were not"),
    (r"\bwouldnt\b", "would not"),
    (r"\bcouldnt\b", "could not"),
    (r"\bshouldnt\b", "should not"),
]

KEEP_NEGATIONS = {"not", "no", "never", "neither", "nor", "against", "but", "however"}


def clean_text_paper(text: str) -> str:
    """
    Exact text preprocessing pipeline from the original paper (Section IV-B):
    1. Replace literal escape sequences (\\n, \\r, \\t, \\") with spaces.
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
    1. Unescape HTML entities, normalize curly apostrophes, and replace literal escapes.
    2. Lowercase text and expand negation contractions via regex before punctuation removal.
    3. Normalize repeated characters exceeding two occurrences (e.g., sooooo -> soo).
    4. Remove punctuation and digits while preserving negation and contrast words.
    """
    if not isinstance(text, str):
        text = str(text)

    text = html.unescape(text)
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("\\n", " ").replace("\\r", " ").replace("\\t", " ").replace('\\"', " ")
    text = text.lower()

    # Expand negation contractions before stripping punctuation
    for pattern, repl in IRREGULAR_NEGATIONS:
        text = re.sub(pattern, repl, text)
    text = re.sub(r"\b([a-z]+)n't\b", r"\1 not", text)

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
import html
import re
import string
import pandas as pd
import nltk
from nltk.corpus import stopwords

# Ensure NLTK English and Arabic stopwords are available
try:
    STOPWORDS = set(stopwords.words("english"))
    ARABIC_STOPWORDS = set(stopwords.words("arabic"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOPWORDS = set(stopwords.words("english"))
    ARABIC_STOPWORDS = set(stopwords.words("arabic"))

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

# Arabic negation and contrast words to preserve (normalized forms)
KEEP_ARABIC_NEGATIONS = {
    "لا", "لم", "لن", "ليس", "ليست", "ليسوا", "مش", "ما", "غير", "بدون", "بلا",
    "لكن", "ولكن", "بس", "الا", "ضد"
}


def clean_text_paper(text: str) -> str:
    """Exact text preprocessing pipeline from the original paper (Section IV-B)."""
    if not isinstance(text, str):
        text = str(text)

    text = text.replace("\\n", " ").replace("\\r", " ").replace("\\t", " ").replace('\\"', " ")
    text = text.lower()
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    tokens = [w for w in text.split() if w not in STOPWORDS]
    return " ".join(tokens)


def clean_text_improved(text: str) -> str:
    """Enhanced text preprocessing pipeline for the bonus experiment."""
    if not isinstance(text, str):
        text = str(text)

    text = html.unescape(text)
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("\\n", " ").replace("\\r", " ").replace("\\t", " ").replace('\\"', " ")
    text = text.lower()

    for pattern, repl in IRREGULAR_NEGATIONS:
        text = re.sub(pattern, repl, text)
    text = re.sub(r"\b([a-z]+)n't\b", r"\1 not", text)

    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    text = re.sub(r"\d+", " ", text)

    improved_stopwords = STOPWORDS - KEEP_NEGATIONS
    tokens = [w for w in text.split() if w not in improved_stopwords]
    return " ".join(tokens)


def clean_text_arabic(text: str) -> str:
    """
    Arabic Negation-Aware Preprocessing Pipeline:
    1. Unescape HTML, remove URLs, diacritics (Tashkeel), and Tatweel.
    2. Normalize Alef (أ/إ/آ -> ا), Ya (ى -> ي), and Ta Marbuta (ة -> ه).
    3. Normalize elongated characters (3+ -> 2) and strip punctuation/digits.
    4. Remove Arabic stopwords while preserving negation and contrast words.
    """
    if not isinstance(text, str):
        text = str(text)

    text = html.unescape(text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    # Remove Tashkeel (diacritics) and Tatweel (ـ)
    text = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text)
    # Orthographic normalization
    text = re.sub(r"[إأآا]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    # Normalize repeated characters (e.g., جمييييل -> جمييل)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    # Keep only Arabic letters and whitespace
    text = re.sub(r"[^\u0600-\u06FF\s]", " ", text)

    ar_stopwords = {re.sub(r"[إأآا]", "ا", w).replace("ى", "ي").replace("ة", "ه") for w in ARABIC_STOPWORDS}
    ar_stopwords = ar_stopwords - KEEP_ARABIC_NEGATIONS

    tokens = [w for w in text.split() if w not in ar_stopwords and len(w) > 1]
    return " ".join(tokens)


def preprocess_text(text: str, mode: str = "paper") -> str:
    """Unified team interface: dispatches to 'paper', 'improved', or 'arabic'."""
    if mode == "paper":
        return clean_text_paper(text)
    elif mode == "improved":
        return clean_text_improved(text)
    elif mode == "arabic":
        return clean_text_arabic(text)
    else:
        raise ValueError(f"Unknown preprocessing mode: {mode}. Use 'paper', 'improved', or 'arabic'.")
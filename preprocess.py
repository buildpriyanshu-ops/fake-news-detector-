"""
preprocess.py
--------------
Text cleaning utilities for the Fake News Detection project.

Steps performed on every piece of text:
1. Lowercase
2. Remove URLs, HTML tags, punctuation, numbers
3. Remove extra whitespace
4. Remove English stopwords
5. Stem words (Porter Stemmer) to reduce them to their root form
"""

import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download required NLTK data quietly (only downloads once)
for pkg in ["stopwords", "punkt"]:
    try:
        nltk.data.find(
            f"corpora/{pkg}" if pkg == "stopwords" else f"tokenizers/{pkg}"
        )
    except LookupError:
        nltk.download(pkg, quiet=True)

STOPWORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
HTML_PATTERN = re.compile(r"<.*?>")
NON_ALPHA_PATTERN = re.compile(r"[^a-zA-Z\s]")
MULTI_SPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Clean and normalize a single piece of text for ML use."""
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = URL_PATTERN.sub(" ", text)
    text = HTML_PATTERN.sub(" ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = NON_ALPHA_PATTERN.sub(" ", text)
    text = MULTI_SPACE_PATTERN.sub(" ", text).strip()

    # Tokenize, remove stopwords, stem
    tokens = text.split()
    tokens = [STEMMER.stem(tok) for tok in tokens if tok not in STOPWORDS and len(tok) > 2]

    return " ".join(tokens)


if __name__ == "__main__":
    sample = "BREAKING: Scientists find <b>SHOCKING</b> truth at https://fakesite.com!!! 12345"
    print("Original:", sample)
    print("Cleaned :", clean_text(sample))

"""Text-processing helpers for a course project.

See README.md for the course framework and completed work.
NLTK resources are installed explicitly in the baseline notebook, not at import.
"""

import re

import pandas as pd
from lime.lime_text import LimeTextExplainer
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.pipeline import make_pipeline


def preprocess_text(text) -> str:
    """Remove HTML, punctuation and stopwords; lowercase and lemmatize words."""
    lemmatiseur = WordNetLemmatizer()
    stop_words = set(stopwords.words("english"))
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"[^\w\s]|_", " ", text)
    tokens = word_tokenize(text)
    tokens = [word.lower() for word in tokens]
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [lemmatiseur.lemmatize(word) for word in tokens]
    tokens = [word for word in tokens if word.strip()]
    return " ".join(tokens)


def review_lengths(df) -> pd.Series:
    """Return the whitespace-separated word count of each cleaned review."""
    return df.str.split().str.len()


def word_frequency(df) -> pd.Series:
    """Count words across reviews, in decreasing frequency order."""
    words = " ".join(df).split()
    return pd.Series(words, dtype="object").value_counts()


def encode_sentiment(df, sentiment_column="sentiment") -> pd.DataFrame:
    """Return a copy with negative=0 and positive=1 integer labels."""
    df = df.copy()
    df[sentiment_column] = df[sentiment_column].map(
        {"positive": 1, "negative": 0}
    ).astype(int)
    return df


def explain_instance(tfidf_vectorizer, naive_bayes_classifier, X_test, idx,
                     num_features=10):
    """Explain a review selected by Series index label, not row position.

    Return the LIME explanation and the rounded positive-class probability.
    """
    pipeline = make_pipeline(tfidf_vectorizer, naive_bayes_classifier)
    explainer = LimeTextExplainer(
        class_names=["négatif", "positif"], random_state=42
    )
    text = X_test.loc[idx]
    explanation = explainer.explain_instance(
        text, pipeline.predict_proba, num_features=num_features
    )
    probability = float(round(pipeline.predict_proba([text])[0, 1], 4))
    return explanation, probability

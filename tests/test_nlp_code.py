"""Small synthetic checks; no IMDb reviews or model downloads are needed."""

import unittest

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from nlp_code import (
    encode_sentiment,
    explain_instance,
    preprocess_text,
    review_lengths,
    word_frequency,
)


class TestNlpCode(unittest.TestCase):
    def test_preprocess_text(self):
        self.assertEqual(preprocess_text("<b>The CATS</b> and dogs!!!"), "cat dog")
        self.assertEqual(preprocess_text(""), "")

    def test_review_lengths(self):
        reviews = pd.Series(["cat dog", "", "one"], index=[10, 20, 30])
        lengths = review_lengths(reviews)
        self.assertEqual(lengths.tolist(), [2, 0, 1])
        self.assertTrue(lengths.index.equals(reviews.index))

    def test_word_frequency(self):
        result = word_frequency(pd.Series(["cat dog cat", "dog bird"]))
        self.assertEqual(result.to_dict(), {"cat": 2, "dog": 2, "bird": 1})
        self.assertTrue(result.is_monotonic_decreasing)

    def test_encode_sentiment(self):
        original = pd.DataFrame({"sentiment": ["negative", "positive"]})
        result = encode_sentiment(original)
        self.assertEqual(result["sentiment"].tolist(), [0, 1])
        self.assertEqual(original["sentiment"].tolist(), ["negative", "positive"])
        self.assertTrue(pd.api.types.is_integer_dtype(result["sentiment"]))

    def test_explain_instance(self):
        reviews = pd.Series([
            "terrible bad boring movie", "excellent good fun movie",
            "awful bad movie", "great good movie",
        ], index=[10, 20, 30, 40])
        vectorizer = TfidfVectorizer()
        features = vectorizer.fit_transform(reviews)
        classifier = MultinomialNB().fit(features, [0, 1, 0, 1])
        explanation, probability = explain_instance(
            vectorizer, classifier, reviews, idx=10, num_features=3
        )
        expected = float(round(classifier.predict_proba(features[0])[0, 1], 4))
        self.assertEqual(probability, expected)
        self.assertIsInstance(probability, float)
        self.assertLessEqual(len(explanation.as_list()), 3)


if __name__ == "__main__":
    unittest.main()

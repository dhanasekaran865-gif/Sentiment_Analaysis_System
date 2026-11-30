"""TF-IDF configuration used by the training pipeline."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion


def build_vectorizer() -> TfidfVectorizer:
    # Keep function words: short inputs can consist mostly of words listed as stop words,
    # and negation/function-word context is useful for sentiment.
    return TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=2,
                           max_df=0.995, stop_words=None, sublinear_tf=True,
                           token_pattern=r"(?u)\b\w+\b")


def build_word_char_features(character_ngram_range=(2, 5)) -> FeatureUnion:
    """Combine word phrases with character fragments for spelling and morphology."""
    return FeatureUnion([
        ("word", build_vectorizer()),
        ("character", TfidfVectorizer(analyzer="char", ngram_range=character_ngram_range,
                                      min_df=2, max_features=100000,
                                      sublinear_tf=True)),
    ])

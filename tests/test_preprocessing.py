from backend.preprocessing import clean_text
from backend.feature_extraction import build_vectorizer, build_word_char_features


def test_normalization_keeps_negation_and_removes_url_html():
    result = clean_text("<b>NOT</b> good!!! https://example.com  ")
    assert "not" in result and "good" in result and "urltoken" in result


def test_missing_and_punctuation():
    assert clean_text(None) == ""
    assert clean_text("  Wow!!!  ") == "wow!!!"


def test_examples_and_negation():
    assert "love" in clean_text("I absolutely love this product. It works perfectly.")
    assert "regret" in clean_text("The service was terrible. I regret purchasing this.")
    assert "not" in clean_text("I do not like it")


def test_short_text_keeps_features_instead_of_becoming_empty():
    vectorizer = build_vectorizer()
    vectorizer.fit(["i can do anything", "i cannot do that", "this works well"])
    assert vectorizer.transform([clean_text("I can do anything")]).nnz > 0


def test_word_character_features_work_for_misspellings_and_short_text():
    features = build_word_char_features((2, 3))
    samples = ["this product is great", "this product is grate", "this service is poor"]
    features.fit(samples)
    encoded = features.transform(["product grate"])
    assert encoded.shape[0] == 1
    assert encoded.nnz > 0

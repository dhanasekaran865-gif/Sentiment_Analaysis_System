"""Text normalization shared by training and inference."""
import html
import re
import unicodedata

_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_TAGS = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")


def clean_text(value: object) -> str:
    """Normalize a text value while retaining negation and useful punctuation."""
    if value is None:
        return ""
    try:
        import pandas as pd
        if pd.isna(value):
            return ""
    except (ImportError, TypeError, ValueError):
        pass
    text = html.unescape(str(value))
    text = _TAGS.sub(" ", text)
    text = _URL.sub(" URLTOKEN ", text)
    text = unicodedata.normalize("NFKC", text).lower()
    # Keep letters, numbers, apostrophes and basic punctuation for emoticons/emphasis.
    text = re.sub(r"[^\w\s'!?.,#@-]", " ", text, flags=re.UNICODE)
    return _SPACE.sub(" ", text).strip()

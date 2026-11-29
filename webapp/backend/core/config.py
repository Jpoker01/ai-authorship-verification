from pathlib import Path

MODEL_DIR = Path(__file__).parent.parent / "models"
VECTORIZER_PATH = MODEL_DIR / "vectorizer.pkl"
CLASSIFIER_PATH = MODEL_DIR / "classifier.pkl"
MODEL_INFO_PATH = MODEL_DIR / "model_info.json"

MAX_TEXT_LENGTH = 100_000
MIN_TEXT_LENGTH = 10_000

# Distinct vocabulary words; every 10 000-character English sample measured had 224+
MIN_KNOWN_WORDS = 200
# Python's html.parser slows down quadratically with the number of unclosed tags
MAX_LESS_THAN_SIGNS = 300
# Python's re scans from every "[" to the next "]", so unclosed "[" cost quadratic time
MAX_OPENING_BRACKETS = 300

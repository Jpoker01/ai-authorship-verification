import os
from pathlib import Path

MODEL_DIR = Path(__file__).parent.parent / "models"
VECTORIZER_PATH = MODEL_DIR / "vectorizer.pkl"
CLASSIFIER_PATH = MODEL_DIR / "classifier.pkl"
MODEL_INFO_PATH = MODEL_DIR / "model_info.json"

MAX_TEXT_LENGTH = 100_000
MIN_TEXT_LENGTH = 20_000

# Two texts of the maximum length take at most about 1.2 MB as JSON
MAX_BODY_BYTES = 2_000_000

# Distinct vocabulary words; every 20 000-character English sample measured had 312+
MIN_KNOWN_WORDS = 200
# Python's html.parser slows down quadratically with the number of unclosed tags
MAX_LESS_THAN_SIGNS = 300
# Python's re scans from every "[" to the next "]", so unclosed "[" cost quadratic time
MAX_OPENING_BRACKETS = 300


# Comma-separated frontend origins, without spaces; the default is the Vite development server
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",")

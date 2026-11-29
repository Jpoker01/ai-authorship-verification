import json
import re
import warnings
from collections.abc import Callable
from functools import lru_cache
from typing import Any, NamedTuple

import joblib
from bs4 import BeautifulSoup
from bs4.exceptions import ParserRejectedMarkup
from scipy.sparse import spmatrix
from sklearn.base import BaseEstimator
from sklearn.exceptions import InconsistentVersionWarning

from .config import (
    CLASSIFIER_PATH,
    MAX_LESS_THAN_SIGNS,
    MAX_OPENING_BRACKETS,
    MIN_KNOWN_WORDS,
    MODEL_DIR,
    MODEL_INFO_PATH,
    VECTORIZER_PATH,
)

# [^]] = any character except "]", so every [...] block is removed
_BRACKET_BLOCK = re.compile(r"\[[^]]*\]")
_NOT_KEPT = re.compile(r"[^a-zA-Z0-9\s,']")


def _absolute_difference(vector1: spmatrix, vector2: spmatrix) -> spmatrix:
    """Return |vector1 - vector2|, feature by feature."""
    return abs(vector1 - vector2)


def _element_wise_product(vector1: spmatrix, vector2: spmatrix) -> spmatrix:
    """Return vector1 * vector2, feature by feature."""
    return vector1.multiply(vector2)


# Keys are the combination names the experiments log
COMBINATIONS: dict[str, Callable[[spmatrix, spmatrix], spmatrix]] = {
    "absolute_difference": _absolute_difference,
    "element-wise": _element_wise_product,
}


class UnsupportedTextError(ValueError):
    """Raised when a submitted text cannot be turned into input for the model."""


class Models(NamedTuple):
    """Fitted vectorizer and classifier the predictions are made with."""

    vectorizer: BaseEstimator
    classifier: BaseEstimator
    combination: str
    # name and test results of the model, returned with every prediction
    description: dict[str, Any]


@lru_cache(maxsize=1)
def load_models() -> Models:
    """Load the vectorizer, the classifier and their combination on the first call only.

    Returns:
        The loaded models, the same object on every later call.

    Raises:
        FileNotFoundError: If a model file is missing.
        InconsistentVersionWarning: If a model file was saved with another
            scikit-learn version.
        ValueError: If a loaded object is not a vectorizer or a classifier, or the
            combination in model_info.json is unknown.
        KeyError: If model_info.json misses a field of the model description.
    """
    vectorizer_path = MODEL_DIR / VECTORIZER_PATH
    classifier_path = MODEL_DIR / CLASSIFIER_PATH

    if not vectorizer_path.exists():
        raise FileNotFoundError(f"Vectorizer model not found at {vectorizer_path}. ")

    if not classifier_path.exists():
        raise FileNotFoundError(f"Classifier model not found at {classifier_path}. ")

    # A model saved with another scikit-learn version can silently give other scores
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        vectorizer = joblib.load(vectorizer_path)
        classifier = joblib.load(classifier_path)

    if not hasattr(vectorizer, "transform"):
        raise ValueError(
            "Loaded vectorizer doesn't have transform method. "
            "Please ensure the correct model file is saved.",
        )
    if not hasattr(classifier, "predict_proba"):
        raise ValueError(
            "Loaded classifier doesn't have predict_proba method. "
            "Please ensure the correct model file is saved.",
        )

    model_info = json.loads(MODEL_INFO_PATH.read_text(encoding="utf-8"))
    combination = model_info["combination"]
    if combination not in COMBINATIONS:
        raise ValueError(f"Unknown combination {combination!r} in {MODEL_INFO_PATH}.")

    description = {
        "name": model_info["name"],
        "test_f1": model_info["test_f1"],
        "test_accuracy": model_info["test_accuracy"],
        "test_pairs": model_info["test_pairs"],
    }

    return Models(
        vectorizer=vectorizer,
        classifier=classifier,
        combination=combination,
        description=description,
    )


def clean_text(text: str) -> str:
    """Remove HTML markup, [...] blocks and every character outside the kept set.

    Args:
        text: One raw PAN text.

    Returns:
        The text with only ASCII letters, digits, whitespace, commas and apostrophes.
    """
    text_html_parsed = BeautifulSoup(text, "html.parser").get_text()
    text_no_brackets = _BRACKET_BLOCK.sub("", text_html_parsed)
    text_desired_characters = _NOT_KEPT.sub("", text_no_brackets)
    return text_desired_characters


def clean_submitted_text(text: str) -> str:
    """Clean one submitted text, refusing input that makes the cleaning very slow.

    Args:
        text: One text sent to the API.

    Returns:
        The cleaned text.

    Raises:
        UnsupportedTextError: If the text has more than MAX_LESS_THAN_SIGNS "<",
            markup the parser rejects or more than MAX_OPENING_BRACKETS "[".
    """
    # Counted before parsing, so a text full of unclosed tags never reaches the parser
    if text.count("<") > MAX_LESS_THAN_SIGNS:
        raise UnsupportedTextError(
            f'The text has more than {MAX_LESS_THAN_SIGNS} "<" characters.',
        )
    try:
        text_html_parsed = BeautifulSoup(text, "html.parser").get_text()
    except ParserRejectedMarkup as error:
        raise UnsupportedTextError(
            "The text has markup that cannot be parsed.",
        ) from error
    # Counted after parsing, because entities such as &#91; turn into "[" there
    if text_html_parsed.count("[") > MAX_OPENING_BRACKETS:
        raise UnsupportedTextError(
            f'The text has more than {MAX_OPENING_BRACKETS} "[" characters.',
        )
    return clean_text(text)


def _check_known_words(embedding: spmatrix) -> None:
    """Refuse a text with fewer different vocabulary words than MIN_KNOWN_WORDS.

    Raises:
        UnsupportedTextError: If the text has too few words known to the model.
    """
    # nnz = number of different vocabulary words found in the text
    known_words = embedding.nnz
    if known_words < MIN_KNOWN_WORDS:
        raise UnsupportedTextError(
            f"The text has {known_words} words known to the model, at least {MIN_KNOWN_WORDS} are needed.",
        )


def _pair_features(models: Models, text1: str, text2: str) -> spmatrix:
    """Clean, vectorize and combine two texts into the classifier input (one row)."""
    text1 = clean_submitted_text(text1)
    text2 = clean_submitted_text(text2)

    text1_embedding = models.vectorizer.transform([text1])
    text2_embedding = models.vectorizer.transform([text2])

    _check_known_words(text1_embedding)
    _check_known_words(text2_embedding)

    combine = COMBINATIONS[models.combination]
    return combine(text1_embedding, text2_embedding)


def predict_probability(text1: str, text2: str) -> float:
    """
    Predict the probability that two texts are written by the same author.

    Args:
        text1: First text to compare
        text2: Second text to compare

    Returns:
        Probability that texts are from the same author (0.0 to 1.0)

    Raises:
        FileNotFoundError: If model files are not found
        ValueError: If loaded models are invalid
        UnsupportedTextError: If a text cannot be cleaned safely
    """
    models = load_models()
    features = _pair_features(models, text1, text2)

    # Column 1 of predict_proba = the same-author class
    return float(models.classifier.predict_proba(features)[0, 1])


def predict(text1: str, text2: str) -> dict[str, Any]:
    """Decide whether two texts were written by the same author.

    Args:
        text1: First text to compare.
        text2: Second text to compare.

    Returns:
        same_author (the decision of the classifier), score (its probability of
        the same-author class) and model (name and test results of the model).

    Raises:
        UnsupportedTextError: If a text cannot be cleaned safely.
    """
    models = load_models()
    features = _pair_features(models, text1, text2)

    same_author = bool(models.classifier.predict(features)[0])
    score = float(models.classifier.predict_proba(features)[0, 1])

    return {
        "same_author": same_author,
        "score": score,
        "model": models.description,
    }

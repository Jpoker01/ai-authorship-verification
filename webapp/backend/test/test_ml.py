from unittest.mock import patch

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.exceptions import InconsistentVersionWarning

from core import ml
from core.config import MAX_LESS_THAN_SIGNS, MAX_OPENING_BRACKETS, MIN_KNOWN_WORDS
from main import app
from schemas.prediction import ModelDescription

OTHER_SKLEARN_VERSION = "0.0.0"
CLEAN_TEXT_CASES = [
    ("<b>bold</b> text", "bold text"),
    ("&amp; don&#39;t", " don't"),
    ("a [note] b", "a  b"),
    ("[[x]] y", " y"),
    ("[a] b [c] d", " b  d"),
    ("&#91;x&#93; y", " y"),
    ("x[x", "xx"),
    ("x\\x", "xx"),
    ("x]x", "xx"),
    ("x^x", "xx"),
    ("x_x", "xx"),
    ("x`x", "xx"),
    ('x.!?;:-"()x', "xx"),
    ("Ab 9,\t'\n  \x1c", "Ab 9,\t'\n  \x1c"),
    ("café", "caf"),
]


def make_text(first_word: int, n_words: int) -> str:
    """Return a synthetic text of n_words different words from the model's vocabulary."""
    vocabulary = ml.load_models().vectorizer.get_feature_names_out()
    words = vocabulary[first_word : first_word + n_words]
    return " ".join(words)


class DisagreeingClassifier:
    """Classifier whose decision differs from a 0.5 cut of its probability."""

    def predict(self, features) -> np.ndarray:
        """Decide for the same-author class."""
        return np.array([1])

    def predict_proba(self, features) -> np.ndarray:
        """Give the same-author class a probability below 0.5."""
        return np.array([[0.7, 0.3]])


@pytest.fixture
def unloaded_models() -> None:
    """Force the next call to load the model files from disk."""
    ml.load_models.cache_clear()


def test_load_models_accepts_same_sklearn_version(unloaded_models):
    """Model files saved with the installed scikit-learn version load."""
    models = ml.load_models()
    assert isinstance(models, ml.Models)


@pytest.mark.parametrize("path_name", ["VECTORIZER_PATH", "CLASSIFIER_PATH"])
def test_load_models_refuses_each_file_from_other_sklearn_version(
    path_name,
    tmp_path,
    monkeypatch,
    unloaded_models,
):
    """Either model file saved with another scikit-learn version is refused."""
    real_path = getattr(ml, path_name)
    model = joblib.load(real_path)
    other_version_path = tmp_path / real_path.name
    with patch("sklearn.base.__version__", OTHER_SKLEARN_VERSION):
        joblib.dump(model, other_version_path)
    monkeypatch.setattr(ml, path_name, other_version_path)
    with pytest.raises(InconsistentVersionWarning):
        ml.load_models()


def test_load_models_returns_the_same_models_on_every_call(unloaded_models) -> None:
    """The model files are loaded only once, later calls return the same models."""
    first_models = ml.load_models()
    second_models = ml.load_models()
    assert second_models is first_models


def test_startup_loads_the_models() -> None:
    """The models are loaded when the application starts, not on the first request."""
    with patch("core.ml.load_models") as mock_load_models, TestClient(app):
        mock_load_models.assert_called_once_with()


def test_startup_fails_when_the_models_cannot_be_loaded() -> None:
    """A model file that cannot be loaded stops the application before the first request."""
    with (
        patch("core.ml.load_models", side_effect=FileNotFoundError),
        pytest.raises(FileNotFoundError),
        TestClient(app),
    ):
        pass


@pytest.mark.parametrize(("text", "expected"), CLEAN_TEXT_CASES)
def test_clean_text(text: str, expected: str) -> None:
    """Removes HTML and [...] blocks and keeps only letters, digits, whitespace, comma and apostrophe."""
    assert ml.clean_text(text) == expected


def test_clean_text_keeps_the_text_after_an_unclosed_end_tag() -> None:
    """The text after "</3" survives, as on the Python patch that cleaned the training data."""
    text = "I love you </3 so much. The end of it"
    # html.parser drops everything after an unclosed "</" from Python 3.11.14 on
    assert ml.clean_text(text) == "I love you 3 so much The end of it"


def test_predict_probability_uses_the_cached_models() -> None:
    """A prediction takes the models from load_models instead of reading the files again."""
    text = make_text(0, MIN_KNOWN_WORDS)
    with patch("core.ml.load_models", wraps=ml.load_models) as spy_load_models:
        ml.predict_probability(text, text)
    spy_load_models.assert_called_once_with()


def test_predict_probability_cleans_the_texts_before_vectorizing() -> None:
    """Markup and [...] blocks removed by the cleaning do not change the score."""
    text = make_text(0, MIN_KNOWN_WORDS)
    markup = '<div class="story">[the first chapter of the story]</div>' * 50
    text_with_markup = markup + text
    score = ml.predict_probability(text, text)
    score_with_markup = ml.predict_probability(text_with_markup, text)
    assert score_with_markup == score


def test_clean_submitted_text_accepts_the_maximum_counts() -> None:
    """A text with exactly the maximum numbers of "<" and "[" is cleaned as usual."""
    text = "<a " * MAX_LESS_THAN_SIGNS + "[" * MAX_OPENING_BRACKETS
    assert ml.clean_submitted_text(text) == ml.clean_text(text)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("<a " * (MAX_LESS_THAN_SIGNS + 1), id="too many less-than signs"),
        pytest.param("see <![ here", id="markup the parser rejects"),
        pytest.param("[" * (MAX_OPENING_BRACKETS + 1), id="too many brackets"),
        pytest.param("&#91;" * (MAX_OPENING_BRACKETS + 1), id="brackets as entities"),
    ],
)
def test_clean_submitted_text_rejects_unsupported_markup(text: str) -> None:
    """Too many "<" or "[" or markup the parser rejects raise UnsupportedTextError."""
    with pytest.raises(ml.UnsupportedTextError):
        ml.clean_submitted_text(text)


def test_predict_probability_rejects_unsupported_markup_in_either_text() -> None:
    """Both texts go through the markup checks before they are vectorized."""
    text = make_text(0, MIN_KNOWN_WORDS)
    unsupported_text = "<a " * (MAX_LESS_THAN_SIGNS + 1)
    with pytest.raises(ml.UnsupportedTextError):
        ml.predict_probability(unsupported_text, text)
    with pytest.raises(ml.UnsupportedTextError):
        ml.predict_probability(text, unsupported_text)


def test_model_info_names_a_known_combination() -> None:
    """The combination in model_info.json is one the app can build."""
    models = ml.load_models()
    assert models.combination in ml.COMBINATIONS


def test_predict_probability_uses_the_combination_of_the_models() -> None:
    """An element-wise model gets the element-wise product of the two vectors."""
    text1 = make_text(0, MIN_KNOWN_WORDS)
    text2 = make_text(MIN_KNOWN_WORDS, MIN_KNOWN_WORDS)
    real_models = ml.load_models()
    element_wise_models = real_models._replace(combination="element-wise")
    vector1 = real_models.vectorizer.transform([ml.clean_text(text1)])
    vector2 = real_models.vectorizer.transform([ml.clean_text(text2)])
    features = vector1.multiply(vector2)
    expected_score = float(real_models.classifier.predict_proba(features)[0, 1])

    with patch("core.ml.load_models", return_value=element_wise_models):
        score = ml.predict_probability(text1, text2)

    assert score == expected_score
    assert score != ml.predict_probability(text1, text2)


def test_load_models_refuses_an_unknown_combination(
    tmp_path,
    monkeypatch,
    unloaded_models,
) -> None:
    """A combination the app cannot build stops the loading."""
    model_info_path = tmp_path / "model_info.json"
    model_info_path.write_text('{"combination": "sum"}', encoding="utf-8")
    monkeypatch.setattr(ml, "MODEL_INFO_PATH", model_info_path)

    with pytest.raises(ValueError, match="Unknown combination"):
        ml.load_models()


def test_predict_returns_the_decision_score_and_model_description() -> None:
    """The result holds the decision, the score and every field of the model description."""
    text1 = make_text(0, MIN_KNOWN_WORDS)
    text2 = make_text(MIN_KNOWN_WORDS, MIN_KNOWN_WORDS)
    models = ml.load_models()

    result = ml.predict(text1, text2)

    assert result["score"] == ml.predict_probability(text1, text2)
    assert result["model"] == models.description
    assert set(result["model"]) == set(ModelDescription.model_fields)


def test_predict_takes_the_decision_from_the_classifier() -> None:
    """The decision comes from classifier.predict, not from cutting the score at 0.5."""
    text = make_text(0, MIN_KNOWN_WORDS)
    real_models = ml.load_models()
    disagreeing_models = real_models._replace(classifier=DisagreeingClassifier())

    with patch("core.ml.load_models", return_value=disagreeing_models):
        result = ml.predict(text, text)

    assert result["same_author"] is True
    assert result["score"] == 0.3


def test_predict_probability_accepts_texts_with_the_minimum_known_words() -> None:
    """Texts with exactly MIN_KNOWN_WORDS different vocabulary words are scored."""
    text1 = make_text(0, MIN_KNOWN_WORDS)
    text2 = make_text(MIN_KNOWN_WORDS, MIN_KNOWN_WORDS)
    score = ml.predict_probability(text1, text2)
    assert 0.0 <= score <= 1.0


def test_predict_probability_rejects_too_few_known_words_in_either_text() -> None:
    """A text with one known word fewer than MIN_KNOWN_WORDS is refused, in both positions."""
    text = make_text(0, MIN_KNOWN_WORDS)
    short_text = make_text(MIN_KNOWN_WORDS, MIN_KNOWN_WORDS - 1)
    with pytest.raises(ml.UnsupportedTextError):
        ml.predict_probability(short_text, text)
    with pytest.raises(ml.UnsupportedTextError):
        ml.predict_probability(text, short_text)


def test_predict_needs_200_known_words() -> None:
    """Texts with 200 different known words are scored, a text with 199 is refused."""
    text = make_text(0, 200)
    short_text = make_text(200, 199)

    result = ml.predict(text, text)

    assert 0.0 <= result["score"] <= 1.0
    with pytest.raises(ml.UnsupportedTextError):
        ml.predict(short_text, text)


def test_clean_submitted_text_allows_300_less_than_signs() -> None:
    """A text with 300 "<" is cleaned, a text with 301 is refused."""
    text = "<a " * 300
    long_text = "<a " * 301

    ml.clean_submitted_text(text)

    with pytest.raises(ml.UnsupportedTextError):
        ml.clean_submitted_text(long_text)


def test_clean_submitted_text_allows_300_opening_brackets() -> None:
    """A text with 300 "[" is cleaned, a text with 301 is refused."""
    text = "[" * 300
    long_text = "[" * 301

    ml.clean_submitted_text(text)

    with pytest.raises(ml.UnsupportedTextError):
        ml.clean_submitted_text(long_text)

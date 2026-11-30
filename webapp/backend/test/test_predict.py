import pytest
from fastapi import status
from fastapi.testclient import TestClient

from core import ml
from core.config import ALLOWED_ORIGINS, MIN_TEXT_LENGTH
from main import app
from routers.predict import UNSUPPORTED_TEXT_DETAIL

MOCKED_PREDICTION = {
    "same_author": True,
    "score": 0.75,
    "model": {
        "name": "test model",
        "test_f1": 0.9,
        "test_accuracy": 0.9,
        "test_pairs": 10,
    },
}


def make_body(size: int) -> str:
    """Return a JSON request body of exactly size bytes."""
    start = '{"text1": "'
    end = '", "text2": "b"}'
    filler = "a" * (size - len(start) - len(end))
    return start + filler + end


def test_predict_success(client: TestClient, mock_predict, sample_texts):
    """Test prediction success with mocked output of the ml.predict function"""
    mock_predict.return_value = MOCKED_PREDICTION

    response = client.post("/predict/", json=sample_texts)
    assert response.status_code == 200

    data = response.json()
    assert data == MOCKED_PREDICTION

    mock_predict.assert_called_once_with(sample_texts["text1"], sample_texts["text2"])


def test_predict_text1_too_short(client, mock_predict, sample_text):
    """Test prediction fails when text1 is too short."""
    short_text = "Short text"

    response = client.post(
        "/predict/",
        json={"text1": short_text, "text2": sample_text["text"]},
    )

    assert response.status_code == 422  # Unprocessable content error
    mock_predict.assert_not_called()


def test_predict_text2_too_short(client, mock_predict, sample_text):
    """Test prediction fails when text1 is too short."""
    short_text = "Short text"

    response = client.post(
        "/predict/",
        json={"text1": sample_text["text"], "text2": short_text},
    )

    assert response.status_code == 422  # Unprocessable content error
    mock_predict.assert_not_called()


def test_predict_both_texts_too_short(client, mock_predict, sample_text):
    """Test prediction fails when both texts are too short."""
    short_text = "Short text"
    response = client.post("/predict/", json={"text1": short_text, "text2": short_text})
    assert response.status_code == 422
    mock_predict.assert_not_called()


def test_predict_text1_too_long(client, mock_predict, sample_text):
    """Test prediction fails when text1 is too long."""
    long_text = sample_text["text"] * 10
    response = client.post(
        "/predict/",
        json={"text1": long_text, "text2": sample_text["text"]},
    )

    assert response.status_code == 422
    mock_predict.assert_not_called()


def test_predict_text2_too_long(client, mock_predict, sample_text):
    """Test prediction fails when text2 is too long."""
    long_text = sample_text["text"] * 10
    response = client.post(
        "/predict/",
        json={"text1": sample_text["text"], "text2": long_text},
    )
    assert response.status_code == 422
    mock_predict.assert_not_called()


def test_predict_both_texts_too_long(client, mock_predict, sample_text):
    """Test prediction fails when both texts are too long."""
    long_text = sample_text["text"] * 10
    response = client.post("/predict/", json={"text1": long_text, "text2": long_text})
    assert response.status_code == 422
    mock_predict.assert_not_called()


def test_predict_missing_text1(client, mock_predict, sample_text):
    """Test prediction fails when text1 is missing."""
    response = client.post("/predict/", json={"text1": sample_text["text"]})
    assert response.status_code == 422
    mock_predict.assert_not_called()


def test_predict_missing_text2(client, mock_predict, sample_text):
    """Test prediction fails when text2 is missing."""
    response = client.post("/predict/", json={"text2": sample_text["text"]})
    assert response.status_code == 422
    mock_predict.assert_not_called()


def test_predict_missing_both_texts(client, mock_predict):
    """Test prediction fails when both texts are missing."""
    response = client.post("/predict/", json={})
    assert response.status_code == 422
    mock_predict.assert_not_called()


def test_predict_texts_with_null_values(client, mock_predict):
    response = client.post("/predict/", json={"text1": None, "text2": None})
    assert response.status_code == 422
    mock_predict.assert_not_called()


def test_predict_unicode_characters(client, mock_predict):
    """Test prediction with unicode characters."""
    text1 = "这是一个测。😂✌️。😂" * 2_500
    text2 = "这是另一🐻💀️。😂️" * 2_500

    mock_predict.return_value = MOCKED_PREDICTION

    response = client.post("/predict/", json={"text1": text1, "text2": text2})

    assert response.status_code == 200
    data = response.json()
    assert data == MOCKED_PREDICTION

    mock_predict.assert_called_once_with(text1, text2)


def test_predict_special_characters(client, mock_predict):
    """Text predict on with text samples made of special characters only"""
    text = "!@#$%^&*()_+-={}[]|\\:;\"'<>,.?" * 1000
    mock_predict.return_value = MOCKED_PREDICTION

    response = client.post("/predict/", json={"text1": text, "text2": text})

    assert response.status_code == 200
    data = response.json()
    assert data == MOCKED_PREDICTION
    mock_predict.assert_called_once_with(text, text)


def test_predict_newlines_and_tabs(client, mock_predict):
    """Test prediction with texts containing newlines and tabs."""
    text = "\n\t\n\t\n\t\n\t\n\t\n\t\n\t\n\t\n\t" * 2000

    mock_predict.return_value = MOCKED_PREDICTION

    response = client.post("/predict/", json={"text1": text, "text2": text})

    assert response.status_code == 200
    data = response.json()
    assert data == MOCKED_PREDICTION

    mock_predict.assert_called_once_with(text, text)


def test_predict_whitespace(client, mock_predict):
    """Test prediction with texts containing newlines and tabs."""
    text = "            " * 2000

    mock_predict.return_value = MOCKED_PREDICTION

    response = client.post("/predict/", json={"text1": text, "text2": text})

    assert response.status_code == 200
    data = response.json()
    assert data == MOCKED_PREDICTION

    mock_predict.assert_called_once_with(text, text)


def test_predict_numeric_values(client, mock_predict):
    """Test prediction with texts containing newlines and tabs."""
    text = "1234567890" * 2000

    mock_predict.return_value = MOCKED_PREDICTION

    response = client.post("/predict/", json={"text1": text, "text2": text})

    assert response.status_code == 200
    data = response.json()
    assert data == MOCKED_PREDICTION

    mock_predict.assert_called_once_with(text, text)


def test_empty_json_body(client, mock_predict):
    """Test prediction with empty json body."""
    response = client.post("/predict/", json={})
    assert response.status_code == 422
    mock_predict.assert_not_called()


def test_invalid_json_body(client, mock_predict):
    """Test prediction with invalid json body."""
    response = client.post("/predict/", content="This is not JSON")
    assert response.status_code == 422
    mock_predict.assert_not_called()


def test_invalid_predict_http_method(client):
    """Test that GET is not allowed on predict endpoint."""
    response = client.get("/predict/")
    assert response.status_code == 405  # method not allowed code


def test_predict_unsupported_text_returns_422(client, mock_predict, sample_texts):
    """A text the model cannot take returns 422 with a fixed message."""
    mock_predict.side_effect = ml.UnsupportedTextError("raw error text")

    response = client.post("/predict/", json=sample_texts)

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert response.json() == {"detail": UNSUPPORTED_TEXT_DETAIL}


def test_predict_unexpected_error_returns_a_fixed_message(mock_predict):
    """An unexpected error returns 500 with a fixed body that holds no exception text."""
    mock_predict.side_effect = RuntimeError("secret internal detail")
    client = TestClient(app, raise_server_exceptions=False)
    texts = {"text1": "a" * MIN_TEXT_LENGTH, "text2": "a" * MIN_TEXT_LENGTH}

    response = client.post("/predict/", json=texts)

    assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    assert response.text == "Internal Server Error"


@pytest.mark.parametrize("length", [20_000, 100_000])
def test_predict_accepts_texts_at_the_length_limits(client, mock_predict, length):
    """Texts of exactly 20 000 or 100 000 characters reach the model."""
    mock_predict.return_value = MOCKED_PREDICTION
    text = "a" * length

    response = client.post("/predict/", json={"text1": text, "text2": text})

    assert response.status_code == status.HTTP_200_OK
    mock_predict.assert_called_once_with(text, text)


@pytest.mark.parametrize("length", [19_999, 100_001])
def test_predict_rejects_texts_just_outside_the_length_limits(
    client,
    mock_predict,
    length,
):
    """A text one character shorter than 20 000 or longer than 100 000 is refused."""
    text = "a" * length
    valid_text = "a" * 20_000

    response = client.post("/predict/", json={"text1": text, "text2": valid_text})

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    mock_predict.assert_not_called()


def test_predict_refused_request_does_not_return_the_texts(client, mock_predict):
    """The 422 for a text over the maximum length names the field and holds no part of the text."""
    long_text = "a" * 100_001
    valid_text = "b" * 20_000
    texts = {"text1": long_text, "text2": valid_text}

    response = client.post("/predict/", json=texts)

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert response.json()["detail"][0]["loc"] == ["body", "text1"]
    assert "aaaa" not in response.text
    mock_predict.assert_not_called()


def test_predict_lone_surrogate_returns_422(client, mock_predict):
    """A text with a character that is not valid Unicode is refused with 422, not with a server error."""
    # \ud800 is half of a surrogate pair: valid in JSON, but it cannot be encoded as UTF-8
    body = '{"text1": "\\ud800' + "a" * 20_000 + '", "text2": "' + "b" * 20_000 + '"}'
    headers = {"Content-Type": "application/json"}

    response = client.post("/predict/", content=body, headers=headers)

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    mock_predict.assert_not_called()


def test_predict_body_one_byte_over_the_size_limit_returns_413(client, mock_predict):
    """A body of 2 000 001 bytes is refused with 413."""
    body = make_body(2_000_001)
    headers = {"Content-Type": "application/json"}

    response = client.post("/predict/", content=body, headers=headers)

    assert response.status_code == status.HTTP_413_CONTENT_TOO_LARGE
    mock_predict.assert_not_called()


def test_predict_body_at_the_size_limit_reaches_the_validation(client, mock_predict):
    """A body of exactly 2 000 000 bytes passes the size check and is refused for its text length."""
    body = make_body(2_000_000)
    headers = {"Content-Type": "application/json"}

    response = client.post("/predict/", content=body, headers=headers)

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    mock_predict.assert_not_called()


def test_predict_largest_valid_request_is_under_the_size_limit(client, mock_predict):
    """Two texts of 100 000 characters that JSON writes with 6 bytes each are accepted."""
    mock_predict.return_value = MOCKED_PREDICTION
    # a control character is written as \u0001 in JSON, the longest form of one character
    text = "\u0001" * 100_000

    response = client.post("/predict/", json={"text1": text, "text2": text})

    assert response.status_code == status.HTTP_200_OK
    mock_predict.assert_called_once_with(text, text)


def test_predict_413_carries_the_cors_header(client, mock_predict):
    """The 413 has the CORS header of an allowed origin, so the page can read the answer."""
    body = make_body(2_000_001)
    allowed_origin = ALLOWED_ORIGINS[0]
    headers = {"Content-Type": "application/json", "Origin": allowed_origin}

    response = client.post("/predict/", content=body, headers=headers)

    assert response.headers["access-control-allow-origin"] == allowed_origin

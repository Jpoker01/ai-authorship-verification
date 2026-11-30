import json
from pathlib import Path

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from routers.predict import UNSUPPORTED_TEXT_DETAIL

GOLDEN_PAIRS_PATH = Path(__file__).parent / "data" / "golden_pairs.json"
GOLDEN_PAIRS = json.loads(GOLDEN_PAIRS_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize("pair", GOLDEN_PAIRS, ids=["same author", "different authors"])
def test_predict_golden_pair(client: TestClient, pair: dict) -> None:
    """The real model gives the pinned decision and score for a public-domain pair."""
    texts = {"text1": pair["text1"], "text2": pair["text2"]}

    response = client.post("/predict/", json=texts)

    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["same_author"] == pair["same_author"]
    assert data["score"] == pytest.approx(pair["score"], abs=1e-9)


def test_predict_junk_text_returns_422(client: TestClient) -> None:
    """A text without English words is refused by the real model with the fixed message."""
    junk_text = "1234567890 " * 2_000
    valid_text = GOLDEN_PAIRS[0]["text1"]

    response = client.post("/predict/", json={"text1": junk_text, "text2": valid_text})

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert response.json() == {"detail": UNSUPPORTED_TEXT_DETAIL}

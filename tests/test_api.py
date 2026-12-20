from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import Settings
from app.main import create_app

PATH = "/api/v1/predict"


def photo(fmt="JPEG", size=(128, 96), mode="RGB"):
    data = BytesIO()
    Image.new(mode, size, 88).save(data, format=fmt)
    return data.getvalue()


@pytest.fixture(scope="module")
def client():
    settings = Settings(db_config=None, max_upload_bytes=16_384, max_pixels=100_000)
    with TestClient(create_app(settings)) as session:
        yield session


def test_startup_and_labels(client):
    assert client.get("/health").json() == {"status": "ready", "models_loaded": 5}
    labels = client.get("/api/v1/crops").json()
    assert {key: len(value) for key, value in labels.items()} == {
        "cashew": 5,
        "cassava": 5,
        "maize": 7,
        "tomato": 5,
    }
    assert labels["cassava"][3] == "healthy"
    assert labels["maize"][6] == "streak virus"
    assert labels["tomato"][0] == "healthy"
    assert labels["cashew"][4] == "red rust"


@pytest.mark.parametrize("crop", ["cashew", "cassava", "maize", "tomato"])
def test_manual_classification(client, crop, monkeypatch):
    def unexpected_router(*args):
        pytest.fail("A manual crop should skip routing")

    monkeypatch.setattr(client.app.state.inference.models.router, "forward", unexpected_router)
    response = client.post(
        PATH, params={"top_k": 7}, data={"crop": crop}, files={"file": ("leaf.jpg", photo())}
    )
    assert response.status_code == 200
    result = response.json()
    assert result["crop"] == crop
    assert result["crop_source"] == "user"
    assert result["crop_confidence"] is None
    ranked = [result["prediction"], *result["alternatives"]]
    assert sorted(row["label"] for row in ranked) == sorted(
        client.get("/api/v1/crops").json()[crop]
    )
    scores = [row["confidence"] for row in ranked]
    assert scores == sorted(scores, reverse=True)
    assert sum(scores) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("fmt", "mode"), [("JPEG", "RGB"), ("PNG", "RGBA"), ("WEBP", "RGB"), ("PNG", "L")]
)
def test_automatic_matches_manual(client, fmt, mode):
    files = {"file": ("photo", photo(fmt, mode=mode), "application/octet-stream")}
    routed = client.post(PATH, files=files).json()
    assert routed["crop_source"] == "router"
    assert 0.25 <= routed["crop_confidence"] <= 1
    assert len(routed["alternatives"]) == 2
    manual = client.post(
        PATH, params={"top_k": 1}, files=files, data={"crop": routed["crop"]}
    ).json()
    assert manual["prediction"] == routed["prediction"]
    assert manual["alternatives"] == []


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        (b"", 400),
        (b"fake", 415),
        (photo("GIF"), 415),
        (photo()[:-40], 400),
        (photo(size=(512, 512)), 413),
        (b"x" * 17_000, 413),
        (b"x" * 90_000, 413),
    ],
)
def test_invalid_uploads(client, payload, status):
    response = client.post(PATH, files={"file": ("bad.jpg", payload, "image/jpeg")})
    assert response.status_code == status
    assert response.json()["detail"]


def test_chunked_limit(client):
    def chunks():
        yield b'--abc\r\nContent-Disposition: form-data; name="file"; filename="x"\r\n\r\n'
        yield b"x" * 50_000
        yield b"x" * 50_000
        yield b"\r\n--abc--\r\n"

    response = client.post(
        PATH, content=chunks(), headers={"content-type": "multipart/form-data; boundary=abc"}
    )
    assert response.status_code == 413


def test_validation(client):
    files = {"file": ("test.jpg", photo())}
    assert client.post(PATH).status_code == 422
    assert client.post(PATH, data={"crop": "rice"}, files=files).status_code == 422
    for invalid in (0, 8):
        assert client.post(PATH, params={"top_k": invalid}, files=files).status_code == 422


@pytest.mark.parametrize(
    "fields",
    [{"zoom": "0.9"}, {"zoom": "4.01"}, {"zoom": "nan"}, {"pan_x": "-0.1"}, {"pan_y": "1.01"}],
)
def test_invalid_frame(client, fields):
    response = client.post(PATH, files={"file": ("test.jpg", photo())}, data=fields)
    assert response.status_code == 422


def test_manual_frame_same_as_precropped_upload(client):
    image = Image.new("RGB", (300, 200), "teal")
    image.paste("orange", (150, 0, 300, 100))

    def analyze(img, fields):
        buf = BytesIO()
        img.save(buf, "PNG")
        r = client.post(PATH, files={"file": ("test.png", buf.getvalue())}, data=fields)
        assert r.status_code == 200
        return r.json()

    user_frame = {"zoom": 2.0, "pan_x": 1.0, "pan_y": 0.0}
    original = analyze(image, {})
    selected = analyze(image, user_frame)
    expected = analyze(image.crop((150, 0, 300, 100)), {})
    assert original["zoom"] == 1
    assert all(selected[k] == v for k, v in user_frame.items())
    assert selected["crop_scores"] == expected["crop_scores"] != original["crop_scores"]
    assert selected["prediction"] == expected["prediction"]

from io import BytesIO
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from app.accounts import Registration
from app.core.config import Settings
from app.main import create_app

DATA = dict(
    username="example_user",
    gmail="Example.User@gmail.com",
    full_name="Example User",
    password="test-only-pass",
    phone="+1 (555) 010-5555",
)


def test_profile_validation():
    user = Registration(**DATA)
    assert user.phone == "+15550105555"
    assert user.gmail == "example.user@gmail.com"
    assert DATA["password"] not in repr(user)
    for invalid in (
        {"gmail": "foo@other.test"},
        {"phone": "abc123"},
        {"password": "short"},
        {"username": " ' "},
        {"full_name": " "},
    ):
        with pytest.raises(ValidationError):
            Registration(**(DATA | invalid))


@pytest.fixture(scope="module")
def signed_app():
    with TestClient(create_app(Settings(db_config=None))) as client:
        store = Mock()
        store.owner.side_effect = lambda token: {"alpha": 123, "beta": 456}.get(token)
        store.history.return_value = []
        client.app.state.store = store
        yield client, store


def test_user_scope_comes_from_token(signed_app):
    client, store = signed_app
    assert client.get("/api/v1/history").status_code == 401
    assert (
        client.get("/api/v1/history", headers={"Authorization": "Bearer invalid"}).status_code
        == 401
    )
    response = client.get("/api/v1/history?user_id=123", headers={"Authorization": "Bearer beta"})
    assert response.status_code == 200
    store.history.assert_called_once_with(456, None, 15)


def test_no_password_echo(signed_app):
    client, _ = signed_app
    response = client.post("/api/v1/auth/register", json=DATA | {"password": "abc123"})
    assert response.status_code == 422
    assert "abc123" not in response.text


def test_all_crop_scores_and_saved_prediction(signed_app):
    client, store = signed_app
    buf = BytesIO()
    Image.new("RGB", (120, 90), (50, 120, 90)).save(buf, "PNG")
    files = {"file": ("image.png", buf.getvalue())}
    assert client.post("/api/v1/predict", files=files).status_code == 401
    store.save.assert_not_called()
    for fields in [{}, {"crop": "maize", "zoom": 2.2, "pan_x": 0.15, "pan_y": 0.9}]:
        response = client.post(
            "/api/v1/predict?top_k=7",
            files=files,
            data=fields,
            headers={"Authorization": "Bearer alpha"},
        )
        assert response.status_code == 200
        result = response.json()
        scores = result["crop_scores"]
        assert result["zoom"] == fields.get("zoom", 1.0)
        assert result["pan_x"] == fields.get("pan_x", 0.5)
        assert result["pan_y"] == fields.get("pan_y", 0.5)
        assert len(scores) == 4
        assert sum(s["confidence"] for s in scores) == pytest.approx(1)
        assert scores == sorted(scores, key=lambda s: -s["confidence"])
        assert result["crop"] == fields.get("crop", scores[0]["label"])
        user_id, saved = store.save.call_args.args
        assert user_id == 123
        assert saved.model_dump(mode="json") == result
    assert store.save.call_count == 2

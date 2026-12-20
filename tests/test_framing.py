from io import BytesIO

import pytest
from PIL import Image

from app.core.photo import Framing, read_photo
from app.schemas import Prediction


def test_default_preserves_edges():
    img = Image.new("RGB", (131, 93), "red")
    img.putpixel((130, 92), (20, 40, 60))
    img.putpixel((0, 0), (60, 50, 40))
    photo = BytesIO()
    img.save(photo, "PNG")
    preview = read_photo(photo, 100000)
    assert preview.size == img.size
    assert img.tobytes() == preview.tobytes()


@pytest.mark.parametrize(
    ("x", "y", "box"),
    [
        (0, 0, (0, 0, 50, 30)),
        (0.5, 0.5, (25, 15, 75, 45)),
        (1, 1, (50, 30, 100, 60)),
        (0.2, 0.9, (10, 27, 60, 57)),
    ],
)
def test_crop_travel(x, y, box):
    assert Framing(zoom=2, pan_x=x, pan_y=y).box((100, 60)) == box


def test_legacy_history_defaults_to_center():
    result = Prediction.model_validate(
        dict(
            zoom=1.5,
            crop="maize",
            crop_source="user",
            crop_confidence=None,
            crop_scores=[],
            prediction={"label": "healthy", "confidence": 0.95},
            alternatives=[],
        )
    )
    assert result.zoom == 1.5
    assert result.pan_x == result.pan_y == 0.5

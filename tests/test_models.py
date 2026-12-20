from io import BytesIO

import pytest
import torch
from PIL import Image

from app.core.config import Settings
from app.ml.preprocessing import preprocess
from app.ml.registry import ModelRegistry


def test_preprocessing_channel_order_and_scale():
    data = BytesIO()
    Image.new("RGB", (96, 128), (255, 0, 128)).save(data, "PNG")
    batch = preprocess(data, 100_000)
    assert batch.shape == (1, 3, 224, 224)
    assert batch.dtype == torch.float32
    assert batch[0, :, 0, 0].tolist() == pytest.approx(
        [(1 - 0.485) / 0.229, -0.456 / 0.224, (128 / 255 - 0.406) / 0.225]
    )


def test_bad_weights_fail_startup(tmp_path):
    manifest = Settings().weights_dir / "manifest.json"
    (tmp_path / manifest.name).write_bytes(manifest.read_bytes())
    (tmp_path / "crop_router_model.pth").write_bytes(b"not the trained weights")
    with pytest.raises(ValueError, match="checksum mismatch"):
        ModelRegistry.load(tmp_path)


@torch.inference_mode()
def test_logits_match_training_architecture():
    # Reference logits computed with the original notebook classes and shipped weights.
    # A real state_dict can still load if the forward pass was accidentally changed.
    expected = {
        "cashew": [2.296576, -6.340985, 3.210828, -0.112209, -4.057309],
        "cassava": [0.737534, -4.089138, -0.435973, 6.692841, -1.444963],
        "maize": [-2.977803, -2.326245, 4.031007, 3.689211, -1.949066, 3.148603, -3.971407],
        "tomato": [-1.636033, 3.832564, -6.428745, -0.425147, 3.458607],
    }
    registry = ModelRegistry.load(Settings().weights_dir)
    batch = torch.linspace(-1, 1, 3 * 224 * 224).reshape(1, 3, 224, 224)
    for crop, model in registry.classifiers.items():
        torch.testing.assert_close(
            model(batch)[0], torch.tensor(expected[crop]), rtol=1e-4, atol=1e-4
        )


def test_center_crop_after_exif_orientation():
    from PIL import ImageOps

    from app.core.photo import Framing, read_photo

    data = BytesIO()
    img = Image.new("RGB", (90, 60))
    for x in range(90):
        for y in range(60):
            img.putpixel((x, y), (x, y, 0))
    exif = Image.Exif()
    exif[274] = 6
    img.save(data, "PNG", exif=exif)
    data.seek(0)
    frame = Framing(zoom=1.5)
    preview = read_photo(data, 10000, frame)
    assert preview.size == (40, 60)
    data.seek(0)
    expected = ImageOps.exif_transpose(Image.open(data)).crop((10, 15, 50, 75))
    assert preview.tobytes() == expected.tobytes()
    data.seek(0)
    tensor = preprocess(data, 10000, frame)
    assert tensor[0, 0, 0, 0].item() == pytest.approx((15 / 255 - 0.485) / 0.229)

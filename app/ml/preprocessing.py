from typing import BinaryIO

import cv2
import numpy as np
import torch

from app.core.photo import FULL_FRAME, Framing, read_photo
from app.ml.mobileplant import IMAGE_SIZE

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255
INV_STD = 1 / (np.array([0.229, 0.224, 0.225], dtype=np.float32) * 255)


def preprocess(source: BinaryIO, max_pixels: int, framing: Framing = FULL_FRAME) -> torch.Tensor:
    """Decode a single phone photo and reproduce the notebooks' eval transforms."""
    rgb = np.asarray(read_photo(source, max_pixels, framing))

    # Albumentations Resize uses OpenCV bilinear interpolation.
    pixels = cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
    normalized = (pixels.astype(np.float32) - MEAN) * INV_STD
    return torch.from_numpy(normalized).permute(2, 0, 1).contiguous().unsqueeze(0)

"""Validate and apply image framing for the inference pipeline."""

from typing import BinaryIO

from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from app.core.errors import ImageError

MAX_ZOOM = 4.0


class Framing(BaseModel):
    """Position is a fraction of the available travel in each dimension."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    zoom: float = Field(default=1.0, ge=1, le=MAX_ZOOM)
    pan_x: float = Field(default=0.5, ge=0, le=1)
    pan_y: float = Field(default=0.5, ge=0, le=1)

    def box(self, size: tuple[int, int]) -> tuple[int, int, int, int]:
        # Half-up rounding matches Math.round in the browser editor.
        width, height = (max(1, int(dim / self.zoom + 0.5)) for dim in size)
        x = int((size[0] - width) * self.pan_x + 0.5)
        y = int((size[1] - height) * self.pan_y + 0.5)
        return x, y, x + width, y + height


FULL_FRAME = Framing()


def read_photo(source: BinaryIO, max_pixels: int, framing: Framing = FULL_FRAME) -> Image.Image:
    try:
        with Image.open(source, formats=("JPEG", "PNG", "WEBP")) as image:
            if image.width * image.height > max_pixels:
                raise ImageError(413, f"Image exceeds {max_pixels} pixels.")
            if getattr(image, "is_animated", False):
                raise ImageError(415, "Upload a single still image.")
            ImageOps.exif_transpose(image, in_place=True)
            if framing.zoom == 1:
                return image.convert("RGB")
            return image.crop(framing.box(image.size)).convert("RGB")
    except Image.DecompressionBombError as exc:
        raise ImageError(413, "Image dimensions are too large.") from exc
    except UnidentifiedImageError as exc:
        raise ImageError(415, "Expected a JPEG, PNG or WebP image.") from exc
    except ImageError:
        raise
    except (OSError, SyntaxError, ValueError, OverflowError) as exc:
        raise ImageError(400, "The image is damaged or incomplete.") from exc

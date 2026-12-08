from io import BytesIO

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


MAX_IMAGE_PIXELS = 25_000_000


class InvalidMaskError(ValueError):
    """The uploaded bytes cannot be used as a vessel mask."""


def decode_mask(content: bytes) -> np.ndarray:
    try:
        with Image.open(BytesIO(content), formats=("PNG",)) as image:
            width, height = image.size
            if width * height > MAX_IMAGE_PIXELS:
                raise InvalidMaskError("Image dimensions are too large.")
            if image.mode not in {"1", "L"} or image.is_animated:
                raise InvalidMaskError("Upload a single grayscale PNG vessel mask.")
    except Image.DecompressionBombError as exc:
        raise InvalidMaskError("Image dimensions are too large.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise InvalidMaskError("Upload a valid PNG vessel mask.") from exc

    encoded_image = np.frombuffer(content, dtype=np.uint8)
    try:
        mask = cv2.imdecode(encoded_image, cv2.IMREAD_GRAYSCALE)
    except cv2.error as exc:
        raise InvalidMaskError("Could not decode uploaded image.") from exc

    if mask is None:
        raise InvalidMaskError("Could not decode uploaded image.")

    if np.any((mask != 0) & (mask != 255)):
        raise InvalidMaskError("Vessel mask must contain only 0 and 255.")

    return mask

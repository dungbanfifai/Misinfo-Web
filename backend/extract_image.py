"""Read the text in an uploaded image with OCR (POST /extract/image).

OCR ("optical character recognition") turns the letters in a picture into text. EasyOCR does it with two
small neural networks (one finds where the text is, one reads it). It runs on PyTorch, which the model
already uses, so nothing else has to be installed on the computer. Its model files (about 100 MB) are
downloaded automatically the first time it is used.
"""

import io
import threading

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from errors import ApiError
from validation import truncate_text

MAX_IMAGE_BYTES = 5_000_000    # 5 MB: screenshots and photos of articles are far smaller
MAX_PIXELS = 25_000_000        # 25 megapixels: stops "decompression bombs" (tiny files that unpack into huge images)
MAX_SIDE = 1500                # bigger images are shrunk first: much faster, and text stays readable
ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP"}
MIN_TEXT_WORDS = 5             # same minimum as POST /predict

_reader = None
_reader_lock = threading.Lock()   # two first requests at the same time must not both load EasyOCR


def _get_reader():
    """Load EasyOCR once, on the first image (it is slow to load), then reuse it."""
    global _reader
    with _reader_lock:
        if _reader is None:
            import easyocr                      # imported here so the server starts even before the first image
            _reader = easyocr.Reader(["en"], gpu=False, verbose=False)   # CPU: the GPU's memory is kept for the RAG LLM
    return _reader


def _open_image(data: bytes) -> np.ndarray:
    """Check the upload is a real PNG/JPEG/WebP image of a safe size; return it as an RGB pixel array."""
    if len(data) > MAX_IMAGE_BYTES:
        raise ApiError(413, "FILE_TOO_LARGE", "The image is too large (over 5 MB).")
    try:
        img = Image.open(io.BytesIO(data))     # reads only the header: format and size, not the pixels yet
    except Image.DecompressionBombError:       # Pillow's own limit for extremely large images
        raise ApiError(413, "FILE_TOO_LARGE", "The image is too large (over 25 megapixels).")
    except (UnidentifiedImageError, OSError):
        raise ApiError(415, "UNSUPPORTED_FILE", "The file is not an image. Upload a PNG, JPEG or WebP image.")
    if img.format not in ALLOWED_FORMATS:      # checked from the file's content, not its name
        raise ApiError(415, "UNSUPPORTED_FILE", "Only PNG, JPEG and WebP images are supported.")
    if img.width * img.height > MAX_PIXELS:
        raise ApiError(413, "FILE_TOO_LARGE", "The image is too large (over 25 megapixels).")
    try:
        img = ImageOps.exif_transpose(img)     # phone photos: turn them the right way up
        img = img.convert("RGBA")              # also decodes the pixels; fails here if the file is damaged
        white = Image.new("RGBA", img.size, "white")
        img = Image.alpha_composite(white, img).convert("RGB")   # transparent parts become white, not black
    except (OSError, ValueError):
        raise ApiError(415, "UNSUPPORTED_FILE", "The image file is damaged and cannot be read.")
    img.thumbnail((MAX_SIDE, MAX_SIDE))        # shrink (keeping the shape) only if a side is over MAX_SIDE
    return np.array(img)


def extract_text(data: bytes, filename: str | None = None) -> dict:
    """Read the text in the image, ready for the user to check and send to POST /predict."""
    pixels = _open_image(data)
    paragraphs = _get_reader().readtext(pixels, detail=0, paragraph=True)   # detail=0: text only, no boxes
    text = "\n".join(p.strip() for p in paragraphs if p.strip())
    if len(text.split()) < MIN_TEXT_WORDS:
        raise ApiError(422, "NO_TEXT_FOUND", "No readable text was found in this image.")
    text, truncated = truncate_text(text)
    return {
        "filename": filename,
        "text": text,
        "truncated": truncated,                # True when the text was cut to fit the 5,000-character limit
    }

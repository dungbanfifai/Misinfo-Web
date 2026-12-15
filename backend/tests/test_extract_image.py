"""Unit tests for extract_image.py: image checks and OCR text handling.

EasyOCR is replaced with a fake reader, so the tests run in seconds, do not need the OCR model, and the
"read" text is always the same. The images are real, made in memory with Pillow.
Run from backend/:  pytest tests/test_extract_image.py -v
"""

import io

import pytest
from PIL import Image

import extract_image
from errors import ApiError

NEWS_TEXT = ["Nvidia CEO Jensen Huang told the Senate committee", "that chips are being smuggled."]


class FakeReader:
    """Stands in for easyocr.Reader: returns fixed text and remembers the image it was given."""

    def __init__(self, paragraphs):
        self.paragraphs = paragraphs
        self.seen = None

    def readtext(self, pixels, detail=0, paragraph=True):
        self.seen = pixels
        return self.paragraphs


@pytest.fixture
def reader(monkeypatch):
    """A fake OCR reader with normal news text; tests can change reader.paragraphs."""
    fake = FakeReader(list(NEWS_TEXT))
    monkeypatch.setattr(extract_image, "_get_reader", lambda: fake)
    return fake


def make_image(fmt="PNG", size=(300, 100), mode="RGB", color="white", exif=None) -> bytes:
    """A real image file in memory."""
    buffer = io.BytesIO()
    image = Image.new(mode, size, color)
    if exif is not None:
        image.save(buffer, fmt, exif=exif)
    else:
        image.save(buffer, fmt)
    return buffer.getvalue()


def error_code(data):
    """Run extract_text and return the ApiError's (status, code)."""
    with pytest.raises(ApiError) as info:
        extract_image.extract_text(data, "test.png")
    return info.value.status, info.value.code


# ---------- valid images ----------

@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_supported_formats_are_read(reader, fmt):
    result = extract_image.extract_text(make_image(fmt), "shot.img")
    assert result == {
        "filename": "shot.img",
        "text": "Nvidia CEO Jensen Huang told the Senate committee\nthat chips are being smuggled.",
        "truncated": False,
    }


def test_format_comes_from_content_not_name(reader):
    # A PNG named .jpg is still read: the check uses the file's content, not its name
    assert extract_image.extract_text(make_image("PNG"), "photo.jpg")["text"]


# ---------- wrong file type ----------

@pytest.mark.parametrize("data", [
    b"",                                       # empty upload
    b"hello, this is a text file",
    b"%PDF-1.7 a pdf file",
])
def test_non_images_are_rejected(reader, data):
    assert error_code(data) == (415, "UNSUPPORTED_FILE")


@pytest.mark.parametrize("fmt", ["GIF", "BMP", "TIFF"])
def test_other_image_formats_are_rejected(reader, fmt):
    assert error_code(make_image(fmt)) == (415, "UNSUPPORTED_FILE")


def test_damaged_image_is_rejected(reader):
    damaged = make_image("PNG")[:60]           # only the start of the file: the header is fine, the pixels are missing
    assert error_code(damaged) == (415, "UNSUPPORTED_FILE")


# ---------- size limits ----------

def test_file_at_size_limit_passes_size_check(reader):
    data = make_image("PNG")
    data += b"\0" * (extract_image.MAX_IMAGE_BYTES - len(data))   # exactly 5 MB (extra bytes after the image are ignored)
    assert len(data) == extract_image.MAX_IMAGE_BYTES
    assert extract_image.extract_text(data)["text"]


def test_file_over_size_limit_is_rejected(reader):
    data = b"\0" * (extract_image.MAX_IMAGE_BYTES + 1)
    assert error_code(data) == (413, "FILE_TOO_LARGE")


def test_too_many_pixels_is_rejected(reader):
    # 6000 x 5000 = 30 megapixels: a small file (one colour compresses well) that would unpack into a huge image
    data = make_image("PNG", size=(6000, 5000))
    assert len(data) < extract_image.MAX_IMAGE_BYTES
    assert error_code(data) == (413, "FILE_TOO_LARGE")


# ---------- image preparation ----------

def test_large_image_is_shrunk(reader):
    side = extract_image.MAX_SIDE
    extract_image.extract_text(make_image("PNG", size=(side * 2, side // 2)))
    height, width, _ = reader.seen.shape
    assert (width, height) == (side, side // 4)   # longest side shrunk to MAX_SIDE, same shape


def test_small_image_is_not_enlarged(reader):
    extract_image.extract_text(make_image("PNG", size=(300, 100)))
    assert reader.seen.shape == (100, 300, 3)


def test_transparent_background_becomes_white(reader):
    extract_image.extract_text(make_image("PNG", mode="RGBA", color=(0, 0, 0, 0)))
    assert reader.seen[0, 0].tolist() == [255, 255, 255]   # not black, so dark text stays readable


def test_rotated_phone_photo_is_turned_upright(reader):
    exif = Image.Exif()
    exif[0x0112] = 6                          # EXIF "orientation 6": the photo must be turned 90 degrees
    extract_image.extract_text(make_image("JPEG", size=(300, 100), exif=exif))
    assert reader.seen.shape[:2] == (300, 100)   # width and height swapped


# ---------- the text that was read ----------

def test_paragraphs_are_cleaned_and_joined(reader):
    reader.paragraphs = ["  First line of the article  ", "", "   ", "second line with more words."]
    assert extract_image.extract_text(make_image())["text"] == \
        "First line of the article\nsecond line with more words."


@pytest.mark.parametrize("paragraphs", [[], ["  "], ["Breaking news today"], ["only", "four", "words", "here"]])
def test_too_little_text_is_rejected(reader, paragraphs):
    reader.paragraphs = paragraphs
    assert error_code(make_image()) == (422, "NO_TEXT_FOUND")


def test_five_words_is_enough(reader):
    reader.paragraphs = ["Five words are enough here"]
    assert extract_image.extract_text(make_image())["text"] == "Five words are enough here"


def test_long_text_is_truncated(reader):
    reader.paragraphs = [f"Sentence number {i} of a very long screenshot of an article." for i in range(200)]
    result = extract_image.extract_text(make_image())
    assert result["truncated"] is True
    assert len(result["text"]) <= 5000

"""Text checks for POST /predict, the same rules as the front end:
5+ words, at most 5,000 characters, English only."""

from langdetect import DetectorFactory, detect, LangDetectException

DetectorFactory.seed = 0      # langdetect is random by default; a fixed seed gives the same answer every time

MIN_WORDS = 5
MAX_CHARS = 5000
MIN_ENGLISH_LETTER_SHARE = 0.95   # at least 80% of the letters must be a-z
LANGDETECT_MIN_WORDS = 20        # langdetect is unreliable on short texts, so only use it for longer ones


def check_text(text: str) -> str:
    """Return the cleaned text, or raise ValueError with a message the user can read."""
    text = text.strip()
    if not text:
        raise ValueError("Please enter a text to check.")
    if len(text) > MAX_CHARS:
        raise ValueError(f"Text must be at most {MAX_CHARS:,} characters (got {len(text):,}).")
    n_words = len(text.split())
    if n_words < MIN_WORDS:
        raise ValueError(f"Text must contain at least {MIN_WORDS} words.")

    # Layer 1: letter-ratio rule (catches other scripts such as Cyrillic, Chinese, Arabic, accented Vietnamese)
    letters = [c for c in text if c.isalpha()]
    english = sum("a" <= c.lower() <= "z" for c in letters)
    if not letters or english / len(letters) < MIN_ENGLISH_LETTER_SHARE:
        raise ValueError("Only English text is supported.")

    # Layer 2: language detection, only for longer texts (catches Spanish, French, ... written in a-z)
    if n_words >= LANGDETECT_MIN_WORDS:
        try:
            if detect(text) != "en":
                raise ValueError("Only English text is supported.")
        except LangDetectException:
            pass      # langdetect could not decide: accept, the letter rule already passed
    return text
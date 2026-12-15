"""Unit tests for validation.py: check_text and truncate_text.

Run from backend/:  pytest tests/test_validation.py -v
"""

import pytest

from validation import MAX_CHARS, check_text, truncate_text

ENGLISH = "The government announced a new plan to improve public health services across the country this year. "


def english_of_length(n: int) -> str:
    """English text of exactly n characters that does not end in a space."""
    text = (ENGLISH * (n // len(ENGLISH) + 1))[:n]
    return text[:-1] + "x" if text.endswith(" ") else text


# ---------- check_text: valid input ----------

def test_valid_text_is_returned():
    text = "Drinking bleach cures the flu and protects you."
    assert check_text(text) == text


def test_surrounding_spaces_are_removed():
    assert check_text("   The minister resigned after the scandal today.  \n") == \
        "The minister resigned after the scandal today."


# ---------- check_text: empty input ----------

@pytest.mark.parametrize("text", ["", "   ", "\n\t "])
def test_empty_text_is_rejected(text):
    with pytest.raises(ValueError, match="Please enter a text"):
        check_text(text)


# ---------- check_text: word count boundary (MIN_WORDS = 5) ----------

def test_four_words_is_rejected():
    with pytest.raises(ValueError, match="at least 5 words"):
        check_text("Vaccines cause serious harm")


def test_five_words_is_accepted():
    assert check_text("Vaccines cause serious harm today")


# ---------- check_text: length boundary (MAX_CHARS = 5000) ----------

def test_max_chars_is_accepted():
    text = english_of_length(MAX_CHARS)
    assert len(text) == MAX_CHARS
    assert check_text(text) == text


def test_max_chars_plus_one_is_rejected():
    with pytest.raises(ValueError, match="at most 5,000 characters"):
        check_text(english_of_length(MAX_CHARS + 1))


def test_spaces_do_not_count_towards_length():
    # 5,000 characters of text plus spaces around it: the spaces are stripped first
    assert check_text("   " + english_of_length(MAX_CHARS) + "   ")


# ---------- check_text: English only, layer 1 (letter share) ----------

@pytest.mark.parametrize("text", [
    "Chính phủ vừa công bố kế hoạch mới cho ngành y tế",     # Vietnamese with accents
    "Правительство объявило новый план для системы здравоохранения",  # Russian
    "政府 宣布 了 一项 新的 医疗 计划",                          # Chinese
])
def test_other_scripts_are_rejected(text):
    with pytest.raises(ValueError, match="Only English"):
        check_text(text)


def test_no_letters_is_rejected():
    with pytest.raises(ValueError, match="Only English"):
        check_text("123 456 789 000 111")


# ---------- check_text: English only, layer 2 (langdetect from 20 words) ----------

SPANISH = ("El gobierno anunció hoy un nuevo plan para mejorar los servicios de salud "
           "en todo el país durante este año y el próximo también")


def test_spanish_with_20_words_is_rejected():
    text = " ".join(SPANISH.split()[:20])
    with pytest.raises(ValueError, match="Only English"):
        check_text(text)


def test_spanish_with_19_words_is_accepted():
    # Known limitation: under 20 words langdetect is not used, and Spanish passes the a-z letter rule
    text = " ".join(SPANISH.split()[:19])
    assert check_text(text)


def test_english_with_20_words_is_accepted():
    text = " ".join((ENGLISH * 2).split()[:20])
    assert check_text(text)


# ---------- truncate_text ----------

def test_short_text_is_not_truncated():
    assert truncate_text("A short article.") == ("A short article.", False)


def test_text_of_exactly_max_is_not_truncated():
    text = english_of_length(MAX_CHARS)
    assert truncate_text(text) == (text, False)


def test_long_text_is_cut_at_sentence_end():
    text = "This is the first sentence of it. Then a second sentence carries on for a while."
    result, truncated = truncate_text(text, max_chars=50)
    assert truncated is True
    assert result == "This is the first sentence of it."


def test_cut_at_space_when_no_sentence_end():
    text = "word " * 30                       # 150 characters, no full stops
    result, truncated = truncate_text(text, max_chars=52)
    assert truncated is True
    assert len(result) <= 52
    assert not result.endswith(" ") and result.split()[-1] == "word"   # no word cut in half


def test_truncated_text_is_never_longer_than_max():
    result, truncated = truncate_text(english_of_length(MAX_CHARS * 2))
    assert truncated is True
    assert len(result) <= MAX_CHARS


def test_text_without_spaces_is_cut_at_limit():
    result, truncated = truncate_text("a" * 100, max_chars=40)
    assert truncated is True
    assert result == "a" * 40
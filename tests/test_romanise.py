from __future__ import annotations

from src.utils.romanise import has_devanagari, has_urdu, to_roman


def test_common_sentence_becomes_readable_roman_urdu():
    assert to_roman("تم کیسے ہو") == "tum kaise ho"


def test_latin_business_terms_pass_through():
    assert to_roman("costing ka version bhej diya hai") == "costing ka version bhej diya hai"


def test_mixed_turn_keeps_english_loanwords():
    assert to_roman("میٹنگ کل ہے") == "meeting kal hai"


def test_urdu_digits_and_punctuation_become_ascii():
    assert to_roman("قیمت ۲۵۰۰۰ ہے؟") == "qeemat 25000 hai?"


def test_unknown_word_gets_an_initial_vowel_not_a_skeleton():
    roman = to_roman("مجموعہ")
    assert roman == "majmua"  # lexicon word
    unknown = to_roman("مبصرت")
    assert any(vowel in unknown[:2] for vowel in "aeiou")
    assert not has_urdu(unknown)


def test_devanagari_is_romanised():
    assert to_roman("तुम कैसे हो") == "tum kaise ho"
    assert has_devanagari("तुम") is True
    assert has_devanagari("tum") is False


def test_empty_and_plain_text_are_unchanged():
    assert to_roman("") == ""
    assert to_roman("hello world") == "hello world"

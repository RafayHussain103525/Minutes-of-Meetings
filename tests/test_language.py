"""The minutes must follow the language of the dialogue, not default to English."""

from __future__ import annotations

from src.utils.language import detect_language, language_instruction, resolve_language

ROMAN_URDU = [
    "phir huye yeh bhi ajapan hogi yeh mamoo aasib to khola gaya hai",
    "kya dekha us din dagaya banje nahi bane ka chaahiye ya tum ke jinde recha",
    "main bhalu raha hoon salatar ageer",
]
URDU_SCRIPT = [
    "تم کیسے ہو، ہم کل ملاقات کریں گے",
    "یہ فائل آفس میں بھیج دیں",
]
ENGLISH = [
    "we need the costing sheet before the dispatch on Friday",
    "the margin looks thin but the ledger is correct",
]


def test_roman_urdu_dialogue_is_detected():
    profile = detect_language(ROMAN_URDU)
    assert profile.code == "roman_ur"
    assert profile.marker_share > 0.03


def test_urdu_script_dialogue_gives_roman_minutes():
    # The transcript is Roman, so Urdu talk must not produce Urdu-script minutes.
    assert detect_language(URDU_SCRIPT).code == "roman_ur"


def test_english_dialogue_is_detected():
    profile = detect_language(ENGLISH)
    assert profile.code == "en"
    assert profile.marker_share == 0.0


def test_empty_dialogue_falls_back_to_english():
    assert detect_language([]).code == "en"


def test_instruction_names_the_target_language():
    assert "Roman Urdu" in language_instruction(detect_language(URDU_SCRIPT))
    assert "Roman Urdu" in language_instruction(detect_language(ROMAN_URDU))
    assert "English" in language_instruction(detect_language(ENGLISH))


def test_override_wins_over_detection():
    assert resolve_language(ENGLISH, "ur").code == "ur"
    assert resolve_language(URDU_SCRIPT, "auto").code == "roman_ur"
    assert "Urdu script" in language_instruction(resolve_language(URDU_SCRIPT, "ur"))

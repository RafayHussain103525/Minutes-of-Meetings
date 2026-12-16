"""Detect the language of the dialogue so the minutes follow it (no model).

The product handles Urdu, English and Hinglish. Whisper writes one of three
scripts for the same meeting: Urdu script (a ``ur`` decode), Devanagari (a
``hi`` decode, which is Hinglish written in Hindi script) or Latin script (an
English decode, or the Roman Urdu that Stage 7 produces). The minutes used to be
pinned to English, so a meeting that was entirely Urdu got an English summary.
This module decides the output language from the text itself:

* ``roman_ur`` non-Latin script dominates -> the talk was Urdu, and both the
  transcript and the minutes are written in Roman Urdu (Latin letters);
* ``roman_ur`` Latin script with Roman Urdu function words -> Roman Urdu/Hinglish;
* ``en``       Latin script without those markers -> English.

Urdu script (``ur``) is only produced by an explicit operator override: the
transcript is always Roman, so the minutes must be readable in the same script.

Detection is a script count plus a fixed list of Roman Urdu function words. It
needs no model, so it works on the rule-based fallback path too.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

_URDU = re.compile(r"[\u0600-\u06ff\u0750-\u077f]")
_DEVA = re.compile(r"[\u0900-\u097f]")
_LATIN = re.compile(r"[A-Za-z]")
_LATIN_WORD = re.compile(r"[A-Za-z']+")

# Function words that English does not use, but Roman Urdu / Roman Hinglish
# almost always does. Only these carry the "is this Roman Urdu?" decision; a
# single English word inside an Urdu turn must not change the answer.
_ROMAN_URDU_MARKERS = frozenset(
    """
    hai hain nahi nahin kya ka ki ke ko se mein hum aap tum yeh ye woh wo aur bhi
    karna karo kar raha rahi rahe theek acha achha bohat bohot tha thi
    gaya gayi gaye hua hui hue matlab kuch abhi phir batao bata batayein
    chahiye chahiyay sakta sakti sakte hota hoti hote lekin agar magar kyun
    kyunki kab kahan kaun kitna kitne kaisa kaise aaj kal yahan wahan apna
    apni apne bhai sahab ji bas ab koi kuch sab har ek do teen
    """.split()
)

# A turn can be short ("theek hai"), so shares are measured over the whole
# transcript, not per turn.
_NON_LATIN_SHARE = 0.20
_MARKER_SHARE = 0.03

_LABELS = {"ur": "Urdu", "roman_ur": "Roman Urdu / Hinglish", "en": "English"}
_IDS = {"ur": 1.0, "roman_ur": 2.0, "en": 3.0}

_INSTRUCTIONS = {
    "ur": (
        "Write every free-text field (title, summary, decisions, actions, figures, "
        "questions) in Urdu script (اردو). Keep English business terms, names, "
        "amounts and product names exactly as spoken."
    ),
    "roman_ur": (
        "Write every free-text field (title, summary, decisions, actions, figures, "
        "questions) in Roman Urdu / Hinglish, the way Pakistani professionals write "
        "it (e.g. \"aap\", \"kya\", \"nahi\", \"kal tak\"). Keep English business "
        "terms, names, amounts and product names exactly as spoken."
    ),
    "en": "Write the minutes in clear English.",
}


@dataclass(frozen=True)
class LanguageProfile:
    """Which language the dialogue is in, with the counts behind the answer."""

    code: str
    urdu_share: float
    devanagari_share: float
    latin_share: float
    marker_share: float

    @property
    def label(self) -> str:
        return _LABELS[self.code]

    @property
    def metric_id(self) -> float:
        return _IDS[self.code]

    def describe(self) -> str:
        return (
            f"{self.urdu_share:.0%} Urdu script, "
            f"{self.devanagari_share:.0%} Devanagari, "
            f"{self.latin_share:.0%} Latin, "
            f"{self.marker_share:.1%} Roman Urdu markers"
        )


def detect_language(texts: Iterable[str]) -> LanguageProfile:
    """Classify the dialogue as Urdu, Roman Urdu/Hinglish or English."""
    urdu = deva = latin = 0
    markers = words = 0
    for text in texts:
        if not text:
            continue
        urdu += len(_URDU.findall(text))
        deva += len(_DEVA.findall(text))
        latin += len(_LATIN.findall(text))
        for word in _LATIN_WORD.findall(text.lower()):
            words += 1
            if word in _ROMAN_URDU_MARKERS:
                markers += 1

    total = urdu + deva + latin
    urdu_share = urdu / total if total else 0.0
    deva_share = deva / total if total else 0.0
    latin_share = latin / total if total else 0.0
    marker_share = markers / words if words else 0.0

    if total == 0:
        code = "en"
    elif urdu_share + deva_share >= _NON_LATIN_SHARE:
        # Urdu or Hindi script: the talk was Urdu, but the reader gets the
        # transcript in Roman letters, so the minutes use Roman Urdu too.
        code = "roman_ur"
    elif marker_share >= _MARKER_SHARE:
        code = "roman_ur"
    else:
        code = "en"
    return LanguageProfile(
        code=code,
        urdu_share=round(urdu_share, 3),
        devanagari_share=round(deva_share, 3),
        latin_share=round(latin_share, 3),
        marker_share=round(marker_share, 3),
    )


def language_instruction(profile: LanguageProfile) -> str:
    """One instruction line for the minutes prompt."""
    return _INSTRUCTIONS[profile.code]


def language_note(profile: LanguageProfile) -> str:
    """Provenance line stored on the artifact."""
    return f"Minutes language: {profile.label} (detected from the dialogue: {profile.describe()})."


def resolve_language(texts: Sequence[str], override: str | None) -> LanguageProfile:
    """Operator override wins (``ur``/``roman_ur``/``en``), else detect."""
    if override and override != "auto":
        return LanguageProfile(
            code=override,
            urdu_share=0.0,
            devanagari_share=0.0,
            latin_share=0.0,
            marker_share=0.0,
        )
    return detect_language(texts)

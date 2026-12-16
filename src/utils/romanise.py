"""Deterministic romanisation of Urdu and Devanagari script (no model, no network).

Stage 7 normally asks the local LLM to romanise, but the LLM is optional: the
CPU stack has to produce a readable transcript when no model server is
reachable. This module is that fallback. It is a rule-based transliterator plus
a small lexicon of very frequent Urdu words (the script writes no short vowels,
so letter mapping alone cannot recover them).

Scope note: this is a readability aid, not a scholarly transliteration. Common
words are right ("تم کیسے ہو" -> "tum kaise ho"); rare words come out as a
consonant skeleton with a helping vowel. Latin-script input (English business
terms) passes through untouched, so mixed Hinglish turns keep their English.
"""

from __future__ import annotations

import re

# Ribbon of characters Urdu uses; ZWNJ/ZWJ and tatweel are formatting only.
_INVISIBLE = "\u200b\u200c\u200d\u0640\ufeff"

_URDU_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

_URDU_PUNCTUATION = str.maketrans(
    {"؟": "?", "۔": ".", "،": ",", "؛": ";", "٪": "%", "।": ".", "॥": "."}
)

# Letters that carry a consonant (or a long vowel) sound.
_URDU_LETTERS: dict[str, str] = {
    "ا": "a",
    "آ": "aa",
    "أ": "a",
    "إ": "i",
    "ب": "b",
    "پ": "p",
    "ت": "t",
    "ٹ": "t",
    "ث": "s",
    "ج": "j",
    "چ": "ch",
    "ح": "h",
    "خ": "kh",
    "د": "d",
    "ڈ": "d",
    "ذ": "z",
    "ر": "r",
    "ڑ": "r",
    "ز": "z",
    "ژ": "zh",
    "س": "s",
    "ش": "sh",
    "ص": "s",
    "ض": "z",
    "ط": "t",
    "ظ": "z",
    "غ": "gh",
    "ف": "f",
    "ق": "q",
    "ک": "k",
    "ك": "k",
    "گ": "g",
    "ل": "l",
    "م": "m",
    "ن": "n",
    "ں": "n",
    "ہ": "h",
    "ی": "i",
    "ے": "e",
    "ۓ": "e",
}

# Letters that mark a vowel or a glottal stop and are handled in context.
_URDU_SPECIAL = set("وھعءئؤ")

# Short vowels, when the text does carry them (Quranic / educational style).
_URDU_DIACRITICS: dict[str, str] = {
    "\u064e": "a",  # fatha
    "\u0650": "i",  # kasra
    "\u064f": "u",  # damma
    "\u064b": "an",
    "\u064d": "in",
    "\u064c": "un",
    "\u0651": "",  # shadda - doubling is not written in Roman Urdu
    "\u0652": "",  # sukun
    "\u0670": "aa",
}

_ASPIRATED = {
    "b": "bh",
    "p": "ph",
    "t": "th",
    "d": "dh",
    "j": "jh",
    "ch": "chh",
    "g": "gh",
    "k": "kh",
    "l": "lh",
    "m": "mh",
    "n": "nh",
    "r": "rh",
    "s": "sh",
}

_URDU_VOWELS = set("aeiou")

# High-frequency words. The script drops short vowels, so the letter map alone
# cannot tell "کیسے" (kaise) from "کیسی" (kaisi); these are the words that carry
# most meeting speech.
_URDU_LEXICON: dict[str, str] = {
    "میں": "mein",
    "ہے": "hai",
    "ہیں": "hain",
    "ہو": "ho",
    "ہوں": "hoon",
    "تھا": "tha",
    "تھی": "thi",
    "تھے": "the",
    "تم": "tum",
    "آپ": "aap",
    "ہم": "hum",
    "وہ": "woh",
    "یہ": "yeh",
    "کا": "ka",
    "کی": "ki",
    "کے": "ke",
    "کو": "ko",
    "سے": "se",
    "تک": "tak",
    "پر": "par",
    "اور": "aur",
    "یا": "ya",
    "لیکن": "lekin",
    "مگر": "magar",
    "اگر": "agar",
    "تو": "to",
    "بھی": "bhi",
    "نہیں": "nahi",
    "نہ": "na",
    "ہاں": "haan",
    "جی": "ji",
    "کیا": "kya",
    "کیوں": "kyun",
    "کیسے": "kaise",
    "کیسا": "kaisa",
    "کیسی": "kaisi",
    "کہاں": "kahan",
    "کب": "kab",
    "کون": "kaun",
    "کتنا": "kitna",
    "کتنے": "kitne",
    "کوئی": "koi",
    "کچھ": "kuch",
    "سب": "sab",
    "ہر": "har",
    "بات": "baat",
    "کام": "kaam",
    "نام": "naam",
    "وقت": "waqt",
    "دن": "din",
    "آج": "aaj",
    "کل": "kal",
    "اب": "ab",
    "پھر": "phir",
    "پہلے": "pehle",
    "بعد": "baad",
    "سال": "saal",
    "ایک": "ek",
    "دو": "do",
    "تین": "teen",
    "چار": "chaar",
    "پانچ": "paanch",
    "دس": "das",
    "سو": "so",
    "ہزار": "hazar",
    "لاکھ": "lakh",
    "ٹھیک": "theek",
    "اچھا": "achha",
    "اچھی": "achhi",
    "بہت": "bohat",
    "زیادہ": "zyada",
    "کم": "kam",
    "ضرورت": "zaroorat",
    "ضروری": "zaroori",
    "مسئلہ": "masla",
    "قیمت": "qeemat",
    "میٹنگ": "meeting",
    "رپورٹ": "report",
    "فیصلہ": "faisla",
    "تاریخ": "tareekh",
    "منصوبہ": "mansooba",
    "تجویز": "tajweez",
    "منظوری": "manzoori",
    "فائل": "file",
    "کمپنی": "company",
    "ٹیم": "team",
    "پروجیکٹ": "project",
    "آفس": "office",
    "دفتر": "daftar",
    "مارکیٹ": "market",
    "آرڈر": "order",
    "بل": "bill",
    "حساب": "hisaab",
    "رقم": "raqam",
    "روپے": "rupees",
    "پیسے": "paise",
    "ڈالر": "dollar",
    "شکریہ": "shukriya",
    "مہربانی": "meherbani",
    "معاف": "maaf",
    "سلام": "salaam",
    "بھائی": "bhai",
    "صاحب": "sahib",
    "جناب": "janab",
    "لوگ": "log",
    "آدمی": "aadmi",
    "بندہ": "banda",
    "گھر": "ghar",
    "شہر": "sheher",
    "پانی": "paani",
    "کھانا": "khana",
    "سمجھ": "samajh",
    "معلوم": "maloom",
    "پتہ": "pata",
    "یاد": "yaad",
    "چاہیے": "chahiye",
    "چاہتا": "chahta",
    "سکتا": "sakta",
    "سکتے": "sakte",
    "سکتی": "sakti",
    "کرنا": "karna",
    "کرتا": "karta",
    "کرتی": "karti",
    "کرتے": "karte",
    "رہا": "raha",
    "رہی": "rahi",
    "رہے": "rahe",
    "ہونا": "hona",
    "ہوگا": "hoga",
    "جواب": "jawab",
    "سوال": "sawal",
    "شروع": "shuru",
    "ختم": "khatam",
    "تیار": "tayyar",
    "مکمل": "mukammal",
    "جاری": "jaari",
    "نیا": "naya",
    "پرانا": "purana",
    "مشکل": "mushkil",
    "آسان": "aasan",
    "ممکن": "mumkin",
    "والا": "wala",
    "والے": "wale",
    "جیسا": "jaisa",
    "ویسا": "waisa",
    "طرح": "tarah",
    "دیا": "diya",
    "لیا": "liya",
    "گیا": "gaya",
    "گئی": "gayi",
    "آیا": "aaya",
    "آئی": "aayi",
    "ہوا": "hua",
    "ہوئی": "hui",
    "ہوئے": "hue",
    "لکھا": "likha",
    "بھیجا": "bheja",
    "منٹ": "minute",
    "گھنٹہ": "ghanta",
    "سیکنڈ": "second",
    "زبان": "zaban",
    "انگریزی": "angrezi",
    "اردو": "urdu",
    "ترجمہ": "tarjuma",
    "مجموعہ": "majmua",
    "صبح": "subah",
    "شام": "shaam",
    "رات": "raat",
    "بہن": "behn",
    "بچہ": "bacha",
    "بھول": "bhool",
    "جگہ": "jagah",
    "طرف": "taraf",
    "ساتھ": "saath",
    "لیے": "liye",
    "لیں": "lein",
    "دیں": "dein",
    "کریں": "karein",
    "ہوتی": "hoti",
    "ہوتا": "hota",
    "ہوتے": "hote",
    "نے": "ne",
    "کہا": "kaha",
    "یہاں": "yahan",
    "وہاں": "wahan",
    "انہیں": "unhein",
    "انہوں": "unhon",
    "ان": "un",
    "اس": "is",
    "لوگوں": "logon",
    "لئے": "liye",
    "دیے": "diye",
    "دیئے": "diye",
    "مل": "mil",
    "ملا": "mila",
    "ملی": "mili",
    "رہ": "rah",
    "چل": "chal",
    "کر": "kar",
    "کہ": "keh",
    "دے": "de",
    "لے": "le",
    "سن": "sun",
    "دیکھ": "dekh",
    "دیکھو": "dekho",
    "دیکھیں": "dekhein",
    "دیکھیا": "dekha",
    "بھیج": "bhej",
    "بھیجیں": "bhejein",
    "پڑے": "pare",
    "پڑا": "para",
    "پڑی": "pari",
    "جاؤں": "jaoon",
    "پہننے": "pehnne",
    "ہوکر": "hokar",
    "ہوگیا": "hogaya",
    "ہوگئی": "hogayi",
    "ہوگئے": "hogaye",
    "ہی": "hi",
    "تھیں": "thin",
    "گا": "ga",
    "گی": "gi",
    "گے": "ge",
    "رکھو": "rakho",
    "رکھیں": "rakhein",
    "لیجیے": "lijiye",
    "بتائیں": "batayein",
    "بتایا": "bataya",
}

# Devanagari (Hindi) - the "hi" decode path writes this script. Same idea:
# consonant map plus vowel signs, with the inherent 'a' dropped word-finally.
_DEVA_CONSONANTS: dict[str, str] = {
    "क": "k",
    "ख": "kh",
    "ग": "g",
    "घ": "gh",
    "ङ": "n",
    "च": "ch",
    "छ": "chh",
    "ज": "j",
    "झ": "jh",
    "ञ": "n",
    "ट": "t",
    "ठ": "th",
    "ड": "d",
    "ढ": "dh",
    "ण": "n",
    "त": "t",
    "थ": "th",
    "द": "d",
    "ध": "dh",
    "न": "n",
    "प": "p",
    "फ": "ph",
    "ब": "b",
    "भ": "bh",
    "म": "m",
    "य": "y",
    "र": "r",
    "ल": "l",
    "व": "v",
    "श": "sh",
    "ष": "sh",
    "स": "s",
    "ह": "h",
    "ळ": "l",
    "क़": "q",
    "ख़": "kh",
    "ग़": "gh",
    "ज़": "z",
    "ड़": "r",
    "ढ़": "rh",
    "फ़": "f",
}

_DEVA_INDEPENDENT: dict[str, str] = {
    "अ": "a",
    "आ": "aa",
    "इ": "i",
    "ई": "i",
    "उ": "u",
    "ऊ": "u",
    "ऋ": "ri",
    "ए": "e",
    "ऐ": "ai",
    "ओ": "o",
    "औ": "au",
    "ऑ": "o",
}

_DEVA_SIGNS: dict[str, str] = {
    "ा": "aa",
    "ि": "i",
    "ी": "i",
    "ु": "u",
    "ू": "u",
    "ृ": "ri",
    "े": "e",
    "ै": "ai",
    "ो": "o",
    "ौ": "au",
    "ॉ": "o",
    "ं": "n",
    "ँ": "n",
    "ः": "h",
    "्": "",
    "़": "",
}

_URDU_WORD = re.compile(r"[\u0600-\u06ff\u0750-\u077f]+")
_DEVA_WORD = re.compile(r"[\u0900-\u097f]+")


def _urdu_word(word: str) -> str:
    """Transliterate one Urdu-script word (no spaces inside)."""
    plain = "".join(ch for ch in word if ch not in _URDU_DIACRITICS)
    known = _URDU_LEXICON.get(plain)
    if known is not None:
        return known

    out: list[str] = []
    index = 0
    length = len(word)
    while index < length:
        ch = word[index]
        nxt = word[index + 1] if index + 1 < length else ""
        at_start = not out
        at_end = index == length - 1

        if ch in _URDU_DIACRITICS:
            out.append(_URDU_DIACRITICS[ch])
        elif ch == "\u06be":  # do-chashmi he marks aspiration of the letter before
            previous = out[-1] if out else ""
            out[-1:] = [_ASPIRATED.get(previous, previous + "h")]
        elif ch == "ع":
            # Ayn: usually a vowel carrier in Urdu. Emit nothing and let the
            # neighbours carry the sound ("معاف" -> "maaf" is in the lexicon).
            pass
        elif ch in "ءئؤ":
            pass
        elif ch == "و":
            if at_start:
                out.append("w")
            elif out and out[-1][-1] in _URDU_VOWELS:
                out.append("w")
            else:
                out.append("o")
        elif ch == "ی":
            if at_end:
                out.append("i")
            elif out and out[-1][-1] in _URDU_VOWELS:
                out.append("y")
            else:
                out.append("i")
        elif ch in _URDU_LETTERS:
            out.append(_URDU_LETTERS[ch])
        else:
            out.append(ch)
        index += 1

    roman = "".join(out)
    # Urdu writes no short vowels: a word that opens with two consonants is
    # unreadable without one, so add a helping "a" ("مجموعہ" -> "majmoh").
    if len(roman) > 2 and roman[0] not in _URDU_VOWELS and roman[1] not in "aeiouhwy":
        roman = roman[0] + "a" + roman[1:]
    return roman


def _deva_word(word: str) -> str:
    out: list[str] = []
    index = 0
    length = len(word)
    while index < length:
        ch = word[index]
        nxt = word[index + 1] if index + 1 < length else ""
        if ch in _DEVA_SIGNS:
            out.append(_DEVA_SIGNS[ch])
        elif ch in _DEVA_INDEPENDENT:
            out.append(_DEVA_INDEPENDENT[ch])
        elif ch in _DEVA_CONSONANTS:
            out.append(_DEVA_CONSONANTS[ch])
            # Inherent "a" unless a vowel sign, virama or word end follows.
            if nxt and nxt not in _DEVA_SIGNS and nxt not in "़":
                out.append("a")
        else:
            out.append(ch)
        index += 1
    return "".join(out)


def to_roman(text: str) -> str:
    """Romanise every Urdu/Devanagari word in ``text``; keep the rest verbatim."""
    if not text:
        return text
    text = text.translate(_URDU_DIGITS).translate(_URDU_PUNCTUATION)
    text = text.replace("\u200c", "").replace("\u200d", "")
    text = _URDU_WORD.sub(lambda match: _urdu_word(match.group(0)), text)
    text = _DEVA_WORD.sub(lambda match: _deva_word(match.group(0)), text)
    for invisible in _INVISIBLE:
        text = text.replace(invisible, "")
    return " ".join(text.split())


def has_urdu(text: str) -> bool:
    return bool(_URDU_WORD.search(text))


def has_devanagari(text: str) -> bool:
    return bool(_DEVA_WORD.search(text))

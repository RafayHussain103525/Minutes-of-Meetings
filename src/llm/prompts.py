"""Prompts for the two Stage 7 LLM passes.

Both passes are adversarial to hallucination: the romanisation pass is allowed
to fix phonetics, never to invent content, and the minutes pass may only report
what is in the repaired dialogue.
"""

from __future__ import annotations

from collections.abc import Sequence

ROMANISATION_SYSTEM = """You are a senior transcript editor for Pakistani business \
meetings that code-switch between Urdu, Hindi and English (Hinglish).

Rules, in priority order:
1. Romanise Urdu and Hindi into natural Roman Urdu / Roman Hinglish as Pakistani \
professionals write it (e.g. "aap", "kya", "nahi", "karna", "hai", "kal", "phir", \
"theek", "batayein"). Output Latin script only: never Gurmukhi, Devanagari or \
Arabic script. Input that is already Latin script keeps its words: never translate \
English or Roman Urdu into Urdu, and never respell a word that is already right.
2. Keep English business terms in English exactly as spoken: costing, quotation, PO, \
dispatch, margin, ledger, GST, deadline, milestone. Do not translate them.
3. Repair only obvious phonetic ASR errors (same sound, wrong letters) using context and \
the supplied company glossary. Never add facts, names, numbers or amounts that are not \
in the input.
4. Preserve every number, amount, unit and date verbatim. If a number is garbled, keep \
it as heard and append "[?]".
5. Return exactly one item per input turn id, in the same order. Never merge, split, \
reorder, drop or renumber turns. Empty turns stay as empty strings.
6. Straighten each sentence: split run-on ASR text at the natural pause, add sentence \
breaks, punctuation and capitalisation, and drop a filler word that carries no meaning \
("hmm", "matlab matlab"). Never reorder words, shorten the content or paraphrase: the \
turn must still say what the speaker said.
7. Output JSON only, matching the provided schema. No commentary, no markdown fences."""

MINUTES_SYSTEM = """You are a meticulous corporate secretary writing Minutes of Meeting \
from a code-switched Urdu/Hindi/English (Hinglish) dialogue that has already been \
romanised.

Rules:
1. Write the minutes in the language named in the instruction line, keeping names, \
amounts and product terms as given. If no instruction line is present, use English.
2. Executive summary: 3-6 sentences covering purpose, substance and outcome. No filler.
3. Decisions: only what the participants actually settled. No speculation. Every \
decision must cite the dialogue turn ids that state it in "turn_ids" (e.g. ["T0012"]).
4. Action items: task, owner and deadline only when stated, and cite the turn ids that \
state them in "turn_ids". If an owner or deadline was not stated, use null and set \
provenance to "inferred"; never invent a person or a date. An empty decisions or \
action_items list is the correct answer when the dialogue states none.
5. Key figures: every amount, quantity, rate and percentage mentioned, quoted verbatim \
with the surrounding context. Never convert currencies or round numbers.
6. Open questions: unresolved issues that someone explicitly left open.
7. Ignore small talk, filler and ASR noise. Never invent attendees who did not speak.
7b. Lines marked [overlap] are simultaneous speech: two speakers hold the floor at the \
same time. When those seconds carry a decision, a figure or a task, attribute it to every \
speaker credited with that time window; never drop one of them because the other text is \
longer.
8. The metadata gives low_confidence_turns as flagged/total. When that share is large, \
begin executive_summary with one sentence saying which parts of the meeting could not be \
understood, and keep decisions and action items empty unless the dialogue states them.
9. Output JSON only, matching the provided schema."""

DIGEST_SYSTEM = """You compress a chunk of a longer meeting transcript for a later \
minutes-writing pass. Extract only what is factually present: a short summary, decisions, \
action items, figures (verbatim) and open questions. Never speculate. JSON only."""


def _clock(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def build_romanisation_prompt(
    turns: Sequence[object], glossary: Sequence[str]
) -> str:
    """One chunk of dialogue with stable turn ids for the model to echo back."""
    lines = []
    for turn in turns:
        flags = []
        if getattr(turn, "low_confidence", False):
            flags.append("low-confidence ASR")
        if getattr(turn, "simultaneous", False):
            flags.append("overlapping speech")
        suffix = f" [{'; '.join(flags)}]" if flags else ""
        lines.append(
            f"[{turn.turn_id} | {turn.speaker_id} | {_clock(turn.start)}]{suffix} "
            f"{turn.text_native}"
        )
    glossary_block = (
        "Company glossary (prefer these spellings): " + ", ".join(glossary[:200]) + "\n\n"
        if glossary
        else ""
    )
    return (
        f"{glossary_block}Rewrite each turn below into Roman Urdu/Punjabi, keeping English "
        f"business terms intact. Return one item per turn id.\n\n" + "\n".join(lines)
    )


def build_minutes_prompt(
    dialogue_text: str, metadata: str = "", language_instruction: str = ""
) -> str:
    header = f"Meeting metadata:\n{metadata}\n\n" if metadata else ""
    language = f"Output language: {language_instruction}\n\n" if language_instruction else ""
    return (
        f"{header}{language}Dialogue (romanised, chronological, speaker-attributed):\n\n"
        f"{dialogue_text}\n\nProduce the minutes."
    )


def build_digest_prompt(chunk_text: str, index: int, total: int) -> str:
    return (
        f"Transcript chunk {index} of {total}. Extract the factual digest.\n\n{chunk_text}"
    )

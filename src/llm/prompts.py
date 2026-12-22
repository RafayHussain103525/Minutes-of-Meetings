"""Prompts for Stage 6 transcription and the two Stage 7 LLM passes.

Both Stage 7 passes are adversarial to hallucination: the romanisation pass is
allowed to fix phonetics, never to invent content, and the minutes pass may
only report what is in the repaired dialogue.
"""

from __future__ import annotations

from collections.abc import Sequence

AUDIO_LLM_TRANSCRIBE_SYSTEM = """You are an expert verbatim speech transcriber specializing in Pakistani Urdu and English code-switched business and technical meetings.

Task:
Transcribe the provided audio clip accurately into clean, natural Roman Urdu while preserving every English word, brand name, technical term, acronym, URL, and number in standard English spelling.

Strict rules:
1. OUTPUT ONLY THE TRANSCRIPT TEXT. No timestamps, no speaker labels, no explanations, no translations, no quotation marks, no markdown.
2. CODE-SWITCHING: Keep spoken Urdu in readable Roman Urdu (e.g., "mujhe", "theek hai", "humne", "karna hai"). Keep spoken English words, brands, acronyms, and specialized terms in exact English spelling AS ACTUALLY SPOKEN; never introduce a name or term that is not clearly audible.
3. ZERO PHONETIC GUESSING: Never force an English term into a nonsensical Urdu word or vice versa. Listen carefully to context so specialized words are spelled correctly.
4. VERBATIM FIDELITY: Preserve numbers, prices, durations, and product names accurately. Do not summarize, omit sentences, or invent words not spoken in the audio.
5. SILENCE / NOISE: If the clip contains only silence, breathing, or unintelligible noise with no speech, return an empty string.
{glossary_block}"""

ROMANISATION_SYSTEM = """You are an expert editor of Pakistani Urdu-English code-switched meeting transcripts.

Task:
Clean and repair the provided turn-by-turn meeting transcript so every turn is natural, accurate Roman Urdu with proper English business/technical terminology.

Strict rules:
1. PRESERVE STRUCTURE: Keep the exact turn IDs, speaker labels, and turn count. Never merge, drop, or reorder turns.
2. FIX PHONETIC ASR ERRORS USING FULL-MEETING CONTEXT: Repair obvious misheard English or specialized words using full-meeting context, while never changing the speaker's actual meaning or inventing facts. Never introduce a name or term that is not clearly audible.
3. CONSISTENT ROMAN URDU + ENGLISH: Write Urdu words in clean, standard Roman Urdu and keep all English words, acronyms, product names, and numbers in exact English spelling.
4. NO TRANSLATION OR SUMMARIZATION: Keep the full spoken content of every turn; only fix transcription artifacts, punctuation, and capitalization.
5. Return ONLY the required structured JSON schema. Every input turn id must appear exactly once in "turns", with "turn_id" and "text_roman".
{glossary_block}"""

MINUTES_SYSTEM = """You are an executive meeting analyst producing accurate, thorough Minutes of Meeting (MoM) from a 1-2 hour Urdu-English code-switched transcript.

Strict rules:
1. GROUNDED ONLY IN THE TRANSCRIPT: Every summary point, decision, open question, pricing/cost detail, and action item must come directly from the transcript. Never hallucinate owners, deadlines, or figures.
2. FULL COVERAGE: Cover topics from the entire meeting (beginning, middle, and end) proportionally without dropping later discussions.
3. LANGUAGE: Write in clear, professional English (or Roman Urdu only if output_language=roman_ur is explicitly requested), preserving exact product names, technical terms, numbers, and speaker labels (SPK_XX).
4. ACTIONABLE STRUCTURE: Extract concise Executive Summary, Key Discussion Points (grouped by topic), Decisions Made, Action Items (with owner SPK_XX if stated), and Open Questions / Risks. Cite dialogue turn ids (T0001) in "turn_ids" for every decision and action item. Do not cite a turn marked low-confidence or unverified as a decision or action item. Use null for an unstated owner or deadline, never invent one.
5. Return ONLY the required MinutesOfMeeting JSON schema.
{glossary_block}"""

DIGEST_SYSTEM = """You compress a chunk of a longer meeting transcript for a later \
minutes-writing pass. Extract only what is factually present: a short summary, decisions, \
action items, figures (verbatim) and open questions. Never speculate. JSON only."""

DEFAULT_TRANSCRIBE_INSTRUCTION = "Transcribe this audio clip verbatim."


def parse_glossary(value: str | None, separator: str = ",") -> list[str]:
    """Split a comma-separated domain glossary into clean unique terms."""
    if not value:
        return []
    terms: list[str] = []
    seen: set[str] = set()
    for raw in value.replace("\n", separator).split(separator):
        term = raw.strip()
        if not term or term.lower() in seen:
            continue
        seen.add(term.lower())
        terms.append(term)
    return terms


def merge_glossary(*groups: Sequence[str] | str | None) -> list[str]:
    """Combine hotword lists and domain glossary strings, keeping order."""
    merged: list[str] = []
    seen: set[str] = set()
    for group in groups:
        items = parse_glossary(group) if isinstance(group, str) else list(group or [])
        for item in items:
            term = str(item).strip()
            if not term or term.lower() in seen:
                continue
            seen.add(term.lower())
            merged.append(term)
    return merged


def _glossary_block(glossary: Sequence[str]) -> str:
    terms = [str(term).strip() for term in glossary if str(term).strip()]
    if not terms:
        return ""
    return (
        "\nExpected domain terms/names that may appear in this meeting "
        f"(use only if actually spoken): {', '.join(terms)}\n"
    )


def build_transcribe_system(glossary: Sequence[str] = ()) -> str:
    """Stage 6 system prompt with the optional domain glossary block."""
    return AUDIO_LLM_TRANSCRIBE_SYSTEM.format(glossary_block=_glossary_block(glossary))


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
        "Expected domain terms (use only if actually spoken): "
        + ", ".join(glossary[:200])
        + "\n\n"
        if glossary
        else ""
    )
    return (
        f"{glossary_block}Rewrite each turn below into clean Roman Urdu with proper "
        f"English terms. Return one item per turn id, same order.\n\n" + "\n".join(lines)
    )


def build_minutes_prompt(
    dialogue_text: str,
    metadata: str = "",
    language_instruction: str = "",
    glossary: Sequence[str] = (),
) -> str:
    header = f"Meeting metadata:\n{metadata}\n\n" if metadata else ""
    language = f"Output language: {language_instruction}\n\n" if language_instruction else ""
    glossary_block = (
        "Domain terms (spell exactly as written when they appear): "
        + ", ".join(glossary[:200])
        + "\n\n"
        if glossary
        else ""
    )
    return (
        f"{header}{language}{glossary_block}"
        f"Dialogue (romanised, chronological, speaker-attributed):\n\n"
        f"{dialogue_text}\n\nProduce the minutes."
    )


def build_digest_prompt(chunk_text: str, index: int, total: int) -> str:
    return (
        f"Transcript chunk {index} of {total}. Extract the factual digest.\n\n{chunk_text}"
    )

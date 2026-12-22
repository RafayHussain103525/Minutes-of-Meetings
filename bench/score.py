#!/usr/bin/env python
"""Score one finished job against the reference facts of the test clip.

    python bench/score.py 4ae5785d0771499ab2cfff3e6468ea9d
    python bench/score.py 4ae5785d... --reference eval/golden_dataset/ptt_2026-12-02.reference.json
    python bench/score.py 4ae5785d... --json
    python bench/score.py 1d9fa5d9... --jobs-dir data-omni-single/jobs
    python bench/score.py --dry-run

This is the shared yardstick for every package: "tests pass" is not proof, the
numbers printed here are. It reads only artifacts already on disk, so it costs
no CPU and can score an old job. Nothing is invented: a metric it cannot read is
reported as ``n/a``, never as a pass.

Hallucination detectors (WP0): words/sec, repeated 3-grams, assistant meta-text,
leaked prompt-example terms in short clips, native-script leakage and the
rule-vs-LLM romanisation count. ``--dry-run`` exits 0 without any weights.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = PROJECT_ROOT / "eval" / "golden_dataset" / "ptt_2026-12-02.reference.json"

# Scripts this product may emit: Arabic/Urdu, Devanagari, Latin.
_ALLOWED = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF\u0900-\u097F\u0041-\u024F]")
_STRIP = re.compile(r"[^\w\u0600-\u06FF\u0900-\u097F\u0041-\u024F\s]", re.UNICODE)
_ARABIC = re.compile(r"[\u0600-\u06FF]")
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_LATIN = re.compile(r"[A-Za-z]")
_NOT_ALLOWED = re.compile(r"[\u0A00-\u0A7F\u0B80-\u0BFF\u0C00-\u0C7F\u0980-\u09FF\u0D00-\u0D7F\u0E00-\u0E7F\u4E00-\u9FFF]")

# Detector thresholds (kept in one place so the report and the code agree).
MAX_WORDS_PER_SECOND = 7.0
MAX_REPETITION_RATIO = 0.6          # share of repeated 3-grams
META_TEXT_RE = re.compile(
    r"(please provide the audio|the audio clip contains|i can help with|"
    r"as an ai\b|i cannot transcribe)",
    re.IGNORECASE,
)
# Terms that used to be hardcoded in the default transcription prompt. They are
# detectors here, never injected into a prompt: seeing one in a sub-3 s clip is
# a prompt leak or a hallucination.
LEAKED_PROMPT_TERMS = (
    "hostinger",
    "vma",
    "virtual scribe",
    "cost effective",
    "optimal solution",
)
GLOSSARY_ECHO_MAX_DURATION_S = 3.0
MIN_CLIP_S = 1.5
SPARSE_MAX_WORDS = 1
SPARSE_MIN_DURATION_S = 3.5
KNOWN_BAD_JOB_ID = "1d9fa5d90c94444e8e4555668209b049"
KNOWN_BAD_SEGMENTS = (
    "SPK_03-llm0000",
    "SPK_04-llm0009",
    "SPK_06-llm0011",
    "SPK_06-llm0000",
    "SPK_04-llm0003",
    "SPK_04-llm0008",
    "SPK_08-llm0009",
    "SPK_01-llm0002",
)


def _words(text: str) -> list[str]:
    return [word for word in re.split(r"\s+", text.strip()) if word]


def word_count(text: str) -> int:
    return len(_words(text))


def words_per_second(text: str, duration_s: float) -> float:
    return word_count(text) / max(float(duration_s), 0.05)


def repetition_ratio(text: str) -> float:
    """Share of repeated 3-grams: 0.0 = all new, 1.0 = one repeated phrase."""
    words = [word.lower() for word in _words(text)]
    if len(words) < 3:
        return 0.0
    grams = [tuple(words[index : index + 3]) for index in range(len(words) - 2)]
    repeated = len(grams) - len(set(grams))
    return repeated / len(grams)


def has_native_script(text: str) -> bool:
    return bool(_ARABIC.search(text) or _DEVANAGARI.search(text))


def detect_reasons(
    text: str, duration_s: float, terms: list[str] | tuple[str, ...] = LEAKED_PROMPT_TERMS
) -> list[str]:
    """Per-segment hallucination reasons (empty list = looks sane)."""
    reasons: list[str] = []
    if META_TEXT_RE.search(text or ""):
        reasons.append("meta_text")
    if repetition_ratio(text or "") > MAX_REPETITION_RATIO:
        reasons.append("repetition")
    if words_per_second(text or "", duration_s) > MAX_WORDS_PER_SECOND:
        reasons.append("words_per_second")
    lowered = (text or "").lower()
    if float(duration_s) < GLOSSARY_ECHO_MAX_DURATION_S:
        for term in terms:
            term_lower = str(term).strip().lower()
            if term_lower and term_lower in lowered:
                reasons.append("glossary_echo")
                break
    if (
        float(duration_s) >= SPARSE_MIN_DURATION_S
        and 0 < word_count(text or "") <= SPARSE_MAX_WORDS
    ):
        reasons.append("sparse_text")
    return reasons


def would_gate(text: str, duration_s: float) -> list[str]:
    """Clips the provider gate would refuse to send (too short or no speech)."""
    reasons: list[str] = []
    if float(duration_s) < MIN_CLIP_S:
        reasons.append("too_short")
    if not (text or "").strip():
        reasons.append("empty")
    return reasons


def _load(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def normalise(text: str) -> str:
    """Casefold, drop punctuation and diacritics, collapse whitespace.

    Arabic diacritics and the Urdu letter variants (ي/ی, ك/ک) are removed,
    because a correct word can be spelled either way and the phrase check must
    not fail on that.
    """
    folded = unicodedata.normalize("NFKC", text).casefold()
    folded = re.sub(r"[\u064B-\u0652\u0670\u0640]", "", folded)
    folded = folded.replace("\u064a", "\u06cc").replace("\u0643", "\u06a9")
    return " ".join(_STRIP.sub(" ", folded).split())


def _compact(text: str) -> str:
    """Normalised text with spaces removed, for character-level phrase search."""
    return normalise(text).replace(" ", "")


def script_garbage_share(texts: list[str]) -> float:
    """Share of segments holding characters outside Arabic/Devanagari/Latin.

    This is the same rule the ASR stage applies, measured on the artifact so an
    old job can be scored too.
    """
    if not texts:
        return 0.0
    bad = 0
    for text in texts:
        remainder = _NOT_ALLOWED.findall(text) or [
            char for char in text if not _ALLOWED.match(char) and not char.isspace() and not char.isdigit() and char not in ",.?!:;'\"()-"
        ]
        if remainder:
            bad += 1
    return bad / len(texts)


def best_match(text: str, phrase: str) -> float:
    """Best character-level similarity of ``phrase`` anywhere inside ``text``.

    Character level, not word level: the decoder writes the same word with a
    different spelling (بھائی / بانیاں) and splits or joins neighbouring words.
    A ratio is reported, so a near miss is visible instead of being rounded to
    "found" or "not found".
    """
    haystack = _compact(text)
    needle = _compact(phrase)
    if not haystack or not needle:
        return 0.0
    if needle in haystack:
        return 1.0
    length = len(needle)
    best = 0.0
    for size in range(max(1, length - 4), length + 13, 2):
        for index in range(0, max(1, len(haystack) - size + 1), 2):
            ratio = SequenceMatcher(None, needle, haystack[index : index + size], autojunk=False).ratio()
            if ratio > best:
                best = ratio
                if best >= 0.999:
                    return best
    return best


def score_phrases(reference: dict, tracks: list[dict]) -> list[dict]:
    """Check each confirmed phrase in Roman script and in native script."""
    results: list[dict] = []
    for phrase in reference.get("phrases", []):
        # Each phrase is known in Roman script plus a transliteration per
        # in-scope script, so an Urdu decode and a Devanagari decode are judged
        # on the same words instead of the Devanagari one scoring zero.
        forms = [
            [part for part in re.split(r"\.\.\.|…", phrase.get(field) or "") if part.strip()]
            for field in ("native", "devanagari")
        ]
        forms = [form for form in forms if form]
        roman_parts = [part for part in re.split(r"\.\.\.|…", phrase.get("roman") or "") if part.strip()]
        per_track: list[dict] = []
        for track in tracks:
            text = " ".join(str(segment.get("text") or "") for segment in track.get("segments") or [])
            latin = " ".join(token for token in text.split() if _LATIN.search(token))
            native = " ".join(token for token in text.split() if _ARABIC.search(token) or _DEVANAGARI.search(token))
            roman_scores = [best_match(latin, part) for part in roman_parts]
            form_scores = [[best_match(native, part) for part in form] for form in forms]
            if not roman_scores and not form_scores:
                continue
            roman_found = bool(roman_scores) and min(roman_scores) >= 0.7
            native_found = any(scores and min(scores) >= 0.7 for scores in form_scores)
            flat = roman_scores + [score for scores in form_scores for score in scores]
            per_track.append(
                {
                    "speaker_id": track.get("speaker_id"),
                    "roman_found": roman_found,
                    "native_found": native_found,
                    "best_ratio": round(max(flat), 3),
                }
            )
        results.append(
            {
                "id": phrase.get("id"),
                "at_s": phrase.get("at_s"),
                "roman": phrase.get("roman"),
                "found": any(item["roman_found"] or item["native_found"] for item in per_track),
                "best_speaker": max(per_track, key=lambda item: item["best_ratio"])["speaker_id"] if per_track else None,
                "best_ratio": max((item["best_ratio"] for item in per_track), default=0.0),
            }
        )
    return results


def score_job(job_id: str, reference: dict | None, jobs_dir: Path) -> dict:
    job = jobs_dir / job_id
    if not job.is_dir():
        raise SystemExit(f"error: no such job directory: {job}")

    diarization = _load(job / "diarization.json") or {}
    separation = _load(job / "separation.json") or {}
    transcript = _load(job / "raw_transcript.json") or {}
    dialogue = _load(job / "dialogue.json") or {}
    mom = _load(job / "mom.json")
    stages = {}
    for path in sorted((job / "stages").glob("*.json")) if (job / "stages").is_dir() else []:
        payload = _load(path) or {}
        stages[payload.get("stage") or path.stem] = {
            "status": payload.get("status"),
            "duration_s": payload.get("duration_s"),
            "metrics": payload.get("metrics") or {},
        }

    tracks = transcript.get("tracks") or []
    segments = [segment for track in tracks for segment in track.get("segments") or []]
    durations = [float(segment.get("end") or 0.0) - float(segment.get("start") or 0.0) for segment in segments]
    flagged = [segment for segment in segments if segment.get("low_confidence")]
    reasons: dict[str, int] = {}
    for segment in flagged:
        reason = segment.get("confidence_reason") or "unknown"
        reasons[reason] = reasons.get(reason, 0) + 1
    if not transcript:
        for turn in dialogue.get("turns") or []:
            if turn.get("low_confidence"):
                flagged.append(turn)
    speech_starts = [float(turn.get("start") or 0.0) for turn in diarization.get("turns") or []]
    speech_ends = [float(turn.get("end") or 0.0) for turn in diarization.get("turns") or []]
    texts = [str(segment.get("text") or "") for segment in segments]

    summary = str((mom or {}).get("executive_summary") or "").strip()
    actions = (mom or {}).get("action_items") or []
    fallback_summary = summary.lower().startswith("the local llm was unavailable")

    # --- hallucination detectors on the saved transcript -------------------
    detector_counts: dict[str, int] = {}
    detector_segments: list[dict] = []
    known_bad: list[dict] = []
    caught_bad = 0
    other_detected: list[str] = []
    for segment in segments:
        segment_id = str(segment.get("segment_id") or "")
        text = str(segment.get("text") or "")
        duration = float(segment.get("end") or 0.0) - float(segment.get("start") or 0.0)
        reasons = detect_reasons(text, duration)
        gate = would_gate(text, duration)
        for reason in reasons:
            detector_counts[reason] = detector_counts.get(reason, 0) + 1
        if reasons or segment.get("low_confidence") or gate:
            detector_segments.append(
                {
                    "segment_id": segment_id,
                    "duration_s": round(duration, 3),
                    "low_confidence": bool(segment.get("low_confidence")),
                    "artifact_reason": segment.get("confidence_reason"),
                    "detector_reasons": reasons,
                    "gate_reasons": gate,
                }
            )
            if segment_id not in KNOWN_BAD_SEGMENTS:
                other_detected.append(segment_id)
        if job_id == KNOWN_BAD_JOB_ID and segment_id in KNOWN_BAD_SEGMENTS:
            caught = bool(reasons) or bool(segment.get("low_confidence")) or bool(gate)
            caught_bad += int(caught)
            known_bad.append(
                {
                    "segment_id": segment_id,
                    "duration_s": round(duration, 3),
                    "caught": caught,
                    "detector_reasons": reasons,
                    "gate_reasons": gate,
                    "low_confidence": bool(segment.get("low_confidence")),
                }
            )
    turns_dialogue = dialogue.get("turns") or []
    native_turns = [
        str(turn.get("turn_id") or "")
        for turn in turns_dialogue
        if has_native_script(str(turn.get("text_roman") or ""))
    ]
    source_counts: dict[str, int] = {}
    for turn in turns_dialogue:
        source = str(turn.get("text_roman_source") or "none")
        source_counts[source] = source_counts.get(source, 0) + 1
    mom_text = json.dumps(mom or {}, ensure_ascii=False).lower()
    transcript_text = " ".join(texts).lower()
    flagged_turns = sum(1 for turn in turns_dialogue if turn.get("low_confidence"))
    simultaneous_turns = sum(1 for turn in turns_dialogue if turn.get("simultaneous"))

    result = {
        "job_id": job_id,
        "speakers_detected": len(diarization.get("speakers") or []) or transcript.get("tracks") and len(tracks) or None,
        "speakers_true": (reference or {}).get("speakers", {}).get("true_count"),
        "overlaps_detected": len(diarization.get("overlaps") or []),
        "overlap_windows_separated": (separation.get("stats") or {}).get("windows_separated"),
        "turns": len(diarization.get("turns") or []),
        "segments": len(segments),
        "flagged_segments": len(flagged),
        "flagged_ratio": round(len(flagged) / len(segments), 3) if segments else None,
        "flagged_reasons": reasons,
        "script_garbage_ratio": round(script_garbage_share(texts), 3) if texts else None,
        "earliest_speech_s": round(min(speech_starts), 2) if speech_starts else None,
        "latest_speech_s": round(max(speech_ends), 2) if speech_ends else None,
        "max_segment_s": round(max(durations), 1) if durations else None,
        "longest_turn_s": round(max((e - s for s, e in zip(speech_starts, speech_ends)), default=0.0), 1) if speech_starts else None,
        "mom_present": bool(mom),
        "mom_summary": summary[:400] or None,
        "mom_summary_is_fallback": fallback_summary,
        "mom_action_items": len(actions),
        "mom_decisions": len((mom or {}).get("decisions") or []),
        "mom_generated_by": (mom or {}).get("generated_by"),
        "asr_language": transcript.get("language") or next((track.get("language") for track in tracks if track.get("language")), None),
        "asr_warnings": transcript.get("warnings") or [],
        "stages": {name: stage["status"] for name, stage in stages.items()},
        "stage_metrics": {name: stage["metrics"] for name, stage in stages.items() if stage["metrics"]},
        # WP0 detector block (before/after yardstick).
        "detector_counts": detector_counts,
        "detected_segments": len(detector_segments),
        "other_segments_detected": other_detected[:20],
        "known_bad_caught": caught_bad,
        "known_bad_total": len(known_bad),
        "known_bad": known_bad,
        "dialogue_turns": len(turns_dialogue),
        "flagged_turns": flagged_turns,
        "overlapping_turns": simultaneous_turns,
        "native_script_turns": native_turns,
        "native_script_turn_count": len(native_turns),
        "romanisation_sources": source_counts,
        "hostinger_mentions_transcript": transcript_text.count("hostinger"),
        "hostinger_mentions_mom": mom_text.count("hostinger"),
    }
    if reference:
        result["phrases"] = score_phrases(reference, tracks)
        result["phrases_found"] = sum(1 for phrase in result["phrases"] if phrase["found"])
        result["phrases_total"] = len(result["phrases"])
    longest_turn = result["longest_turn_s"] or 0.0
    if result["max_segment_s"] is not None:
        result["max_segment_ok"] = result["max_segment_s"] <= longest_turn + 1.0
    result["transcript_head"] = [
        f"{float(segment.get('start') or 0.0):7.2f} "
        f"{(segment.get('segment_id') or '').split('-')[0] or track.get('speaker_id', '?')}: "
        f"{str(segment.get('text') or '')[:90]}"
        for track in tracks
        for segment in track.get("segments") or []
    ][:10]
    return result


def render(result: dict, reference: dict | None) -> str:
    lines = [f"# score — job {result['job_id']}", ""]
    lines.append("| metric | value | target |")
    lines.append("| --- | --- | --- |")
    lines.append(f"| speakers detected | {result['speakers_detected']} | {result['speakers_true'] or 'n/a'} |")
    lines.append(f"| overlaps detected | {result['overlaps_detected']} | > 0 stated honestly |")
    lines.append(f"| overlap windows separated | {result['overlap_windows_separated']} | n/a |")
    lines.append(f"| diarization turns | {result['turns']} | n/a |")
    lines.append(
        f"| flagged segments | {result['flagged_segments']}/{result['segments']} "
        f"({result['flagged_ratio']}) | every visibly wrong segment |"
    )
    lines.append(f"| flag reasons | {result['flagged_reasons'] or '{}'} | n/a |")
    lines.append(f"| segments with a foreign script | {result['script_garbage_ratio']} | 0.0 |")
    lines.append(f"| speech span | {result['earliest_speech_s']} s → {result['latest_speech_s']} s | n/a |")
    lines.append(f"| longest segment | {result['max_segment_s']} s | ≤ {result['longest_turn_s']} s + 1 s |")
    lines.append(f"| mom.json | {'yes' if result['mom_present'] else 'no'} | yes |")
    lines.append(f"| summary | {result['mom_summary']!r} | real, not invented |")
    lines.append(f"| summary is the LLM-unavailable fallback | {result['mom_summary_is_fallback']} | n/a |")
    lines.append(f"| action items | {result['mom_action_items']} | n/a |")
    lines.append(f"| decisions | {result['mom_decisions']} | n/a |")
    lines.append(f"| asr language | {result['asr_language']} | ur/hi/auto (never pa) |")
    lines.append(f"| flagged turns (dialogue) | {result['flagged_turns']}/{result['dialogue_turns']} | every visibly wrong turn |")
    lines.append(f"| overlapping turns | {result['overlapping_turns']} | reported honestly |")
    lines.append(f"| native-script turns in dialogue | {result['native_script_turn_count']} {result['native_script_turns']} | 0 |")
    lines.append(f"| romanisation sources | {result['romanisation_sources']} | rule never worse than baseline |")
    lines.append(f"| Hostinger mentions: transcript / mom.json | {result['hostinger_mentions_transcript']} / {result['hostinger_mentions_mom']} | 0 / 0 |")
    lines.append(f"| detector matches | {result['detected_segments']} {result['detector_counts']} | every known-bad segment |")
    lines.append(
        f"| known-bad segments caught | {result['known_bad_caught']}/{result['known_bad_total']} "
        "| 8/8 on baseline job |"
    )
    if reference:
        lines.append(f"| reference phrases found | {result['phrases_found']}/{result['phrases_total']} | 4/4 |")
    lines.append("")
    if reference:
        lines.append("## reference phrases")
        lines.append("")
        lines.append("| id | at | phrase | found | best ratio | speaker |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for phrase in result.get("phrases", []):
            lines.append(
                f"| {phrase['id']} | {phrase['at_s']} s | {phrase['roman']} | "
                f"{'yes' if phrase['found'] else 'no'} | {phrase['best_ratio']} | {phrase['best_speaker']} |"
            )
        lines.append("")
    if result.get("known_bad"):
        lines.append("## known-bad replay")
        lines.append("")
        lines.append("| segment | duration s | caught | detector reasons | gate reasons |")
        lines.append("| --- | --- | --- | --- | --- |")
        for item in result["known_bad"]:
            lines.append(
                f"| {item['segment_id']} | {item['duration_s']} | "
                f"{'yes' if item['caught'] else 'NO'} | "
                f"{', '.join(item['detector_reasons']) or '-'} | "
                f"{', '.join(item['gate_reasons']) or '-'} |"
            )
        lines.append("")
    lines.append("## stages")
    lines.append("")
    lines.append(f"- status: {result['stages']}")
    for name, metrics in result["stage_metrics"].items():
        lines.append(f"- {name}: {metrics}")
    if result["asr_warnings"]:
        lines.append(f"- asr warnings: {result['asr_warnings']}")
    lines.append("")
    lines.append("## first 10 transcript lines")
    lines.append("")
    lines.append("```")
    lines.extend(result["transcript_head"] or ["(no transcript artifact)"])
    lines.append("```")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job_id", nargs="?")
    parser.add_argument("--jobs-dir", type=Path, default=PROJECT_ROOT / "data" / "jobs")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print detector thresholds and exit 0 without loading weights or a job",
    )
    args = parser.parse_args(argv)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "max_words_per_second": MAX_WORDS_PER_SECOND,
                    "max_repetition_ratio": MAX_REPETITION_RATIO,
                    "meta_text": META_TEXT_RE.pattern,
                    "leaked_prompt_terms": list(LEAKED_PROMPT_TERMS),
                    "glossary_echo_max_duration_s": GLOSSARY_ECHO_MAX_DURATION_S,
                    "min_clip_s": MIN_CLIP_S,
                    "sparse_min_duration_s": SPARSE_MIN_DURATION_S,
                    "sparse_max_words": SPARSE_MAX_WORDS,
                    "known_bad_job_id": KNOWN_BAD_JOB_ID,
                    "known_bad_segments": list(KNOWN_BAD_SEGMENTS),
                },
                indent=2,
            )
        )
        return 0
    if not args.job_id:
        parser.error("job_id is required unless --dry-run is used")

    reference = _load(args.reference) if args.reference.is_file() else None
    if reference is None:
        print(f"note: no reference at {args.reference}; phrase scoring skipped", file=sys.stderr)
    result = score_job(args.job_id, reference, args.jobs_dir)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(render(result, reference))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

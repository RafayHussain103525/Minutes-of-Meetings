#!/usr/bin/env python
"""Compare ASR language settings on one clip and write a report.

    python bench/eval_language.py --dry-run            # no weights, no model
    python bench/eval_language.py                      # runs ur, hi and auto-detect
    python bench/eval_language.py --languages ur auto  # a subset

The product scope is Urdu, English and Hinglish only, so ``pa`` is no longer a
comparison candidate: it left the scope with pseudo-Gurmukhi text.

Nothing here changes the pipeline's default language (``AI_ASR__LANGUAGE``): the
script reports which setting wins on the clip and why, and the operator decides.

Scoring: if ``eval/golden_dataset/`` holds a reference transcript (any ``*.txt``
or a ``*.json`` with a ``text``/``transcript``/``reference`` field), each run is
scored by multiset word recall against it. Without a reference the transcripts
are printed side by side and the report says explicitly that no score exists.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIO = PROJECT_ROOT / "data" / "uploads" / "4ae5785d0771499ab2cfff3e6468ea9d.ogg"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import ASRSettings  # noqa: E402
from src.stages.transcribe import build_segments  # noqa: E402
DEFAULT_REPORT = PROJECT_ROOT / "bench" / "language_report.md"
DEFAULT_GOLDEN = PROJECT_ROOT / "eval" / "golden_dataset"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "whisper"
LANGUAGE_CHOICES = ("ur", "hi", "auto")

_PUNCTUATION = re.compile(r"[^\w\u0900-\u097F\u0A00-\u0A7F\s]", re.UNICODE)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score faster-whisper language settings against a reference transcript.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "language 'auto' means the pipeline default (let Whisper detect).\n"
            "The script never edits .env or the pipeline default."
        ),
    )
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO, help="clip to transcribe")
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["ur", "hi", "auto"],
        choices=LANGUAGE_CHOICES,
        help="language pins to compare (default: ur hi auto)",
    )
    parser.add_argument("--model", default="large-v3", help="faster-whisper model size or path")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="local weights")
    parser.add_argument("--compute-type", default="int8", help="int8 on CPU, float16 on GPU")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--golden-dir", type=Path, default=DEFAULT_GOLDEN, help="reference text")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="markdown output")
    parser.add_argument(
        "--dry-run", action="store_true", help="print the plan and exit without loading a model"
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# reference handling and scoring (pure, unit-testable, no model needed)
# ---------------------------------------------------------------------------
def normalise_words(text: str) -> list[str]:
    """Lowercase, strip punctuation and collapse whitespace; keep native script."""
    folded = unicodedata.normalize("NFKC", text).lower()
    return _PUNCTUATION.sub(" ", folded).split()


def word_recall(reference: str, hypothesis: str) -> float:
    """Share of the reference's words (with repeats) that the hypothesis contains."""
    reference_words = normalise_words(reference)
    if not reference_words:
        return 0.0
    hypothesis_counts = Counter(normalise_words(hypothesis))
    matched = 0
    for word, count in Counter(reference_words).items():
        matched += min(count, hypothesis_counts.get(word, 0))
    return matched / len(reference_words)


def sequence_similarity(reference: str, hypothesis: str) -> float:
    """Order-aware similarity in 0..1, tolerant of insertion and reordering."""
    reference_words = normalise_words(reference)
    hypothesis_words = normalise_words(hypothesis)
    if not reference_words or not hypothesis_words:
        return 0.0
    return SequenceMatcher(None, reference_words, hypothesis_words, autojunk=False).ratio()


def load_reference(golden_dir: Path) -> tuple[str | None, Path | None]:
    """Concatenate the reference transcript in ``golden_dir``, if there is one."""
    if not golden_dir.is_dir():
        return None, None
    parts: list[str] = []
    source: Path | None = None
    for path in sorted(golden_dir.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.suffix.lower() == ".json":
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict) and payload.get("phrases"):
                # The partial ground truth on disk lists confirmed phrases only.
                parts.append(
                    " ".join(
                        " ".join(
                            str(phrase.get(field) or "")
                            for field in ("roman", "native", "devanagari")
                        ).strip()
                        for phrase in payload["phrases"]
                        if isinstance(phrase, dict)
                    )
                )
                source = source or path
                continue
            for key in ("text", "transcript", "reference"):
                value = payload.get(key) if isinstance(payload, dict) else None
                if isinstance(value, str) and value.strip():
                    parts.append(value)
                    source = source or path
                    break
        elif path.suffix.lower() in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                parts.append(text)
                source = source or path
    joined = "\n".join(parts).strip()
    return (joined or None), source


# ---------------------------------------------------------------------------
# transcription
# ---------------------------------------------------------------------------
def transcribe(audio: Path, language: str | None, args: argparse.Namespace) -> dict[str, object]:
    """Run one language setting with the production decode settings."""
    from faster_whisper import WhisperModel  # imported here so --dry-run needs no weights

    cfg = ASRSettings()
    model = WhisperModel(
        args.model,
        device=args.device,
        compute_type=args.compute_type,
        download_root=str(args.model_dir),
        local_files_only=True,
    )
    kwargs: dict[str, object] = {
        "beam_size": cfg.beam_size,
        "word_timestamps": True,
        "vad_filter": True,
        "condition_on_previous_text": False,
        # Match the pipeline exactly, including the anti-loop guard and the
        # single decode attempt. Without temperature=0.0 this benchmark walked
        # the whole retry ladder and stopped measuring what production runs.
        "temperature": cfg.temperature,
        "no_repeat_ngram_size": cfg.no_repeat_ngram_size,
        "repetition_penalty": cfg.repetition_penalty,
        "no_speech_threshold": cfg.no_speech_threshold,
        "log_prob_threshold": cfg.log_prob_threshold,
        "compression_ratio_threshold": cfg.compression_ratio_threshold,
    }
    if language:
        kwargs["language"] = language
    raw_segments, info = model.transcribe(str(audio), **kwargs)
    segments = list(raw_segments)
    text = " ".join(str(getattr(segment, "text", "") or "").strip() for segment in segments).strip()
    # Same four-signal flag the pipeline uses; a bare -1.0 threshold reported
    # "0 flagged" for visibly wrong output and hid the failure in this report.
    flagged = sum(
        1
        for segment in build_segments(
            segments,
            low_confidence_logprob=cfg.low_confidence_logprob,
            no_speech_threshold=cfg.low_confidence_no_speech_prob,
            mean_word_prob=cfg.low_confidence_mean_word_prob,
            word_prob=cfg.low_confidence_word_prob,
            word_share=cfg.low_confidence_word_share,
        )
        if segment.low_confidence
    )
    return {
        "requested": language or "auto",
        "detected": str(getattr(info, "language", "") or ""),
        "segments": len(segments),
        "flagged": flagged,
        "seconds": round(sum(float(getattr(s, "end", 0.0)) - float(getattr(s, "start", 0.0)) for s in segments), 1),
        "text": text,
    }


def render_report(rows: list[dict[str, object]], reference: str | None, source: Path | None,
                  args: argparse.Namespace) -> str:
    lines = [
        "# ASR language comparison",
        "",
        f"- generated: {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"- clip: `{args.audio}`",
        f"- model: `{args.model}` ({args.compute_type}, {args.device})",
        f"- reference: `{source}`" if reference else "- reference: **none found** — no score",
        "",
    ]
    if reference:
        lines += [
            "| language | detected | segments | flagged | speech s | word recall | order match |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for row in rows:
            lines.append(
                f"| {row['requested']} | {row['detected']} | {row['segments']} | {row['flagged']} "
                f"| {row['seconds']} | {row['recall']:.1%} | {row['similarity']:.1%} |"
            )
        best = max(rows, key=lambda row: (row["recall"], row["similarity"]))
        lines += ["", f"**Winner on this clip: `{best['requested']}`.**"]
    else:
        lines += [
            "No ground-truth transcript was found, so no accuracy score is claimed. The",
            "transcripts are below for side-by-side reading; a language that loops or",
            "emits invented vocabulary is visible without a score.",
            "",
        ]
        for row in rows:
            lines += [
                f"## {row['requested']} (detected {row['detected']}, "
                f"{row['segments']} segments, {row['flagged']} flagged)",
                "",
                f"```\n{row['text']}\n```",
                "",
            ]
    lines += ["", f"Pipeline default language was **not** changed by this run."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    reference, source = load_reference(args.golden_dir)

    if args.dry_run:
        print("dry run: nothing was transcribed")
        print(f"  audio      : {args.audio} ({'found' if args.audio.is_file() else 'MISSING'})")
        print(f"  model      : {args.model} from {args.model_dir}")
        print(f"  languages  : {', '.join(args.languages)}")
        print(f"  reference  : {source if source else 'none — transcripts printed side by side'}")
        print(f"  report     : {args.report}")
        print("  checks     : language pin is reported only; the pipeline default is untouched")
        return 0

    if not args.audio.is_file():
        print(f"error: clip not found: {args.audio}", file=sys.stderr)
        return 2

    rows: list[dict[str, object]] = []
    for language in args.languages:
        print(f"transcribing with language={language} ...", flush=True)
        result = transcribe(args.audio, None if language == "auto" else language, args)
        if reference:
            result["recall"] = word_recall(reference, str(result["text"]))
            result["similarity"] = sequence_similarity(reference, str(result["text"]))
        else:
            result["recall"] = 0.0
            result["similarity"] = 0.0
        rows.append(result)

    report = render_report(rows, reference, source, args)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    print(report)
    print(f"written: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

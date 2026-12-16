"""Offline quality gates: diarization DER and speaker-attributed cpWER.

Golden case layout::

    eval/golden_dataset/<case>/diarization.json   {"turns": [...]}  (reference)
    eval/golden_dataset/<case>/transcript.json    {"turns": [...]}  (reference)
    eval/golden_dataset/<case>/audio.wav          (kept for manual listening)

Prediction layout: a job directory produced by the pipeline, i.e. containing
``diarization.json`` and ``dialogue.json``.

Usage::

    python eval/evaluate.py --golden eval/golden_dataset \
        --predictions data/jobs --output eval/report.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# Support both `python eval/evaluate.py ...` and `python -m eval.evaluate`: when
# run as a script, sys.path[0] is eval/, not the repository root.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.schemas.diarization import DiarizationTurn  # noqa: E402
from src.schemas.transcript import MergedDialogue  # noqa: E402
from src.utils.io import read_json, write_json  # noqa: E402
from src.utils.matching import assign  # noqa: E402

COLLAR_S = 0.25


def load_turns(payload: Any) -> list[DiarizationTurn]:
    """Accept ``{"turns": [...]}``, a bare list, or pipeline artifacts."""
    if isinstance(payload, dict):
        raw = payload.get("turns") or payload.get("segments") or []
    else:
        raw = payload
    turns: list[DiarizationTurn] = []
    for item in raw:
        start = float(item.get("start", 0.0))
        end = float(item.get("end", start))
        speaker = item.get("speaker_id") or item.get("speaker")
        if end <= start or not speaker:
            continue
        turns.append(DiarizationTurn(start=start, end=end, speaker_id=str(speaker)))
    return turns


def speaker_overlap_matrix(
    reference: list[DiarizationTurn], hypothesis: list[DiarizationTurn]
) -> tuple[list[str], list[str], list[list[float]]]:
    """Seconds of temporal overlap for every (reference, hypothesis) pair."""
    ref_speakers = sorted({turn.speaker_id for turn in reference})
    hyp_speakers = sorted({turn.speaker_id for turn in hypothesis})
    matrix = [[0.0 for _ in hyp_speakers] for _ in ref_speakers]
    hyp_index = {speaker: index for index, speaker in enumerate(hyp_speakers)}
    for ref_turn in reference:
        row = ref_speakers.index(ref_turn.speaker_id)
        for hyp_turn in hypothesis:
            overlap = min(ref_turn.end, hyp_turn.end) - max(ref_turn.start, hyp_turn.start)
            if overlap > 0:
                matrix[row][hyp_index[hyp_turn.speaker_id]] += overlap
    return ref_speakers, hyp_speakers, matrix


def map_speakers(
    reference: list[DiarizationTurn], hypothesis: list[DiarizationTurn]
) -> dict[str, str]:
    """reference speaker -> hypothesis speaker, by maximum temporal overlap."""
    ref_speakers, hyp_speakers, matrix = speaker_overlap_matrix(reference, hypothesis)
    if not ref_speakers or not hyp_speakers:
        return {}
    return {
        ref_speakers[row]: hyp_speakers[col]
        for row, col, _score in assign(matrix, threshold=0.0)
    }


def compute_der(
    reference: list[DiarizationTurn], hypothesis: list[DiarizationTurn], collar: float = COLLAR_S
) -> float:
    from pyannote.core import Annotation, Segment
    from pyannote.metrics.diarization import DiarizationErrorRate

    ref = Annotation()
    hyp = Annotation()
    for index, turn in enumerate(reference):
        ref[Segment(turn.start, turn.end), f"ref-{index}"] = turn.speaker_id
    for index, turn in enumerate(hypothesis):
        hyp[Segment(turn.start, turn.end), f"hyp-{index}"] = turn.speaker_id
    metric = DiarizationErrorRate(collar=collar, skip_overlap=False)
    return abs(float(metric(ref, hyp)))


def text_by_speaker(turns: list[Any]) -> dict[str, str]:
    """Concatenate each speaker's turns in chronological order."""
    grouped: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for turn in turns:
        text = getattr(turn, "text_roman", None) or getattr(turn, "text", "")
        if text:
            grouped[turn.speaker_id].append((turn.start, text.strip()))
    return {
        speaker: " ".join(text for _, text in sorted(items))
        for speaker, items in grouped.items()
    }


def compute_cpwer(
    reference: list[DiarizationTurn],
    reference_turns: list[Any],
    hypothesis_turns: list[Any],
) -> float:
    from meeteval.wer.wer.cpwer import cpWER

    hyp_text = text_by_speaker(hypothesis_turns)
    ref_text = text_by_speaker(reference_turns)
    mapping = map_speakers(reference, [turn for turn in hypothesis_turns])
    hypothesis = {
        speaker: hyp_text.get(mapped, "") for speaker, mapped in mapping.items()
    }
    result = cpWER(ref_text, hypothesis)
    return abs(float(result.error_rate))


def evaluate_case(golden_dir: Path, prediction_dir: Path) -> dict[str, Any]:
    reference_diarization = golden_dir / "diarization.json"
    if not reference_diarization.is_file():
        raise FileNotFoundError(f"missing reference diarization: {reference_diarization}")
    reference = load_turns(read_json(reference_diarization))

    predicted_diarization = prediction_dir / "diarization.json"
    if not predicted_diarization.is_file():
        raise FileNotFoundError(f"missing predicted diarization: {predicted_diarization}")
    hypothesis = load_turns(read_json(predicted_diarization))

    try:
        der = compute_der(reference, hypothesis)
        der_error = None
    except ImportError as exc:  # pragma: no cover - dependency guard
        der, der_error = None, str(exc)

    cpwer = None
    cpwer_error = None
    reference_transcript = golden_dir / "transcript.json"
    dialogue_path = prediction_dir / "dialogue.json"
    if reference_transcript.is_file() and dialogue_path.is_file():
        try:
            ref_payload = read_json(reference_transcript)
            ref_turns = ref_payload.get("turns", ref_payload) if isinstance(ref_payload, dict) else ref_payload
            dialogue = MergedDialogue.model_validate_json(dialogue_path.read_text(encoding="utf-8"))
            cpwer = compute_cpwer(reference, ref_turns, dialogue.turns)
        except ImportError as exc:  # pragma: no cover
            cpwer_error = str(exc)
        except Exception as exc:  # noqa: BLE001 - report, never crash the suite
            cpwer_error = f"{type(exc).__name__}: {exc}"

    return {
        "case": golden_dir.name,
        "der": der,
        "der_error": der_error,
        "cpwer": cpwer,
        "cpwer_error": cpwer_error,
        "reference_speakers": len({turn.speaker_id for turn in reference}),
        "predicted_speakers": len({turn.speaker_id for turn in hypothesis}),
        "reference_duration_s": round(
            sum(turn.duration_s for turn in reference), 2
        ),
    }


def evaluate(
    golden_root: Path,
    predictions_root: Path,
    cases: list[str] | None = None,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for golden_dir in sorted(path for path in golden_root.iterdir() if path.is_dir()):
        if cases and golden_dir.name not in cases:
            continue
        prediction_dir = predictions_root / golden_dir.name
        if not (prediction_dir / "diarization.json").is_file():
            results.append(
                {"case": golden_dir.name, "skipped": f"no prediction at {prediction_dir}"}
            )
            continue
        results.append(evaluate_case(golden_dir, prediction_dir))

    scored = [item for item in results if item.get("der") is not None]
    ders = [item["der"] for item in scored]
    cpwers = [item["cpwer"] for item in scored if item.get("cpwer") is not None]
    return {
        "cases": results,
        "summary": {
            "cases_scored": len(scored),
            "mean_der": round(statistics.fmean(ders), 4) if ders else None,
            "mean_cpwer": round(statistics.fmean(cpwers), 4) if cpwers else None,
            "collar_s": COLLAR_S,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", default="eval/golden_dataset")
    parser.add_argument("--predictions", default="data/jobs")
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--output", default=None, help="write the report here")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    golden_root = Path(args.golden)
    if not golden_root.is_dir():
        print(f"golden dataset not found: {golden_root}", file=sys.stderr)
        return 2

    report = evaluate(golden_root, Path(args.predictions), args.cases)
    if args.output:
        write_json(Path(args.output), report)
    print(json.dumps(report["summary"], indent=2))
    return 0 if report["summary"]["cases_scored"] else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

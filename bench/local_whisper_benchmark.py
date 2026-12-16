"""Benchmark local faster-whisper models on one recording, offline.

This is the local reference comparison used when no cloud ASR credentials are
available: it runs the same audio through several Whisper sizes and reports
WER/CER between them plus throughput, so the quality/speed trade-off is
measured rather than assumed.

    python bench/local_whisper_benchmark.py \
        --audio data/jobs/<job>/work/normalized.wav \
        --models small large-v3 --output data/bench/whisper.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_PUNCT = re.compile(r"[^\w\s\u0600-\u06FF\u0750-\u077F]", re.UNICODE)


def normalise(text: str) -> str:
    return " ".join(_PUNCT.sub(" ", text.lower()).split())


def _edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, start=1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, start=1):
            cost = 0 if ref_item == hyp_item else 1
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            )
        previous = current
    return previous[-1]


def wer(reference: str, hypothesis: str) -> float:
    ref_tokens = normalise(reference).split()
    hyp_tokens = normalise(hypothesis).split()
    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0
    return _edit_distance(ref_tokens, hyp_tokens) / len(ref_tokens)


def cer(reference: str, hypothesis: str) -> float:
    ref_chars = list(normalise(reference).replace(" ", ""))
    hyp_chars = list(normalise(hypothesis).replace(" ", ""))
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    return _edit_distance(ref_chars, hyp_chars) / len(ref_chars)


def ensure_canonical(path: Path, work_dir: Path) -> Path:
    """Normalise to 16 kHz mono PCM16 unless the input already is."""
    from config.settings import get_settings
    from src.utils import audio

    settings = get_settings().audio
    info = audio.probe_media(path, settings)
    if (
        info.sample_rate == settings.target_sample_rate
        and info.channels == settings.target_channels
        and info.codec == "pcm_s16le"
    ):
        return path
    destination = work_dir / "bench_normalized.wav"
    audio.standardise_audio(path, destination, settings)
    return destination


def transcribe(model_size: str, audio_path: Path, args) -> dict[str, object]:
    from faster_whisper import WhisperModel

    started = time.perf_counter()
    model = WhisperModel(
        model_size,
        device="cpu",
        compute_type=args.compute_type,
        cpu_threads=args.threads,
        download_root=args.model_dir,
    )
    load_s = time.perf_counter() - started

    started = time.perf_counter()
    segments, info = model.transcribe(
        str(audio_path),
        language=args.language,
        task="transcribe",
        beam_size=args.beam_size,
        vad_filter=True,
        condition_on_previous_text=False,
        word_timestamps=False,
        log_prob_threshold=None,
    )
    collected = list(segments)
    elapsed = time.perf_counter() - started
    text = " ".join(segment.text.strip() for segment in collected).strip()
    return {
        "model": model_size,
        "text": text,
        "segments": len(collected),
        "duration_s": round(float(info.duration), 2),
        "language": info.language,
        "language_probability": round(float(info.language_probability), 3),
        "load_s": round(load_s, 1),
        "transcribe_s": round(elapsed, 1),
        "realtime_factor": round(elapsed / max(float(info.duration), 0.001), 2),
        "words": len(text.split()),
        "mean_logprob": round(
            sum(float(segment.avg_logprob) for segment in collected) / max(len(collected), 1), 3
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--models", nargs="+", default=["small", "large-v3"])
    parser.add_argument("--language", default=None, help="e.g. ur; default: auto-detect")
    parser.add_argument("--reference-model", default=None)
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    source = Path(args.audio)
    if not source.is_file():
        print(f"audio not found: {source}", file=sys.stderr)
        return 2
    work_dir = Path(args.output).parent if args.output else source.parent
    work_dir.mkdir(parents=True, exist_ok=True)
    canonical = ensure_canonical(source, work_dir)
    print(f"input: {canonical}")

    results: list[dict[str, object]] = []
    for model_size in args.models:
        print(f"\n=== {model_size} ===", flush=True)
        try:
            result = transcribe(model_size, canonical, args)
        except Exception as exc:  # noqa: BLE001 - report and continue with others
            results.append({"model": model_size, "error": f"{type(exc).__name__}: {exc}"})
            print(f"failed: {exc}", file=sys.stderr)
            continue
        results.append(result)
        print(
            f"{result['segments']} segments, {result['words']} words, "
            f"{result['transcribe_s']}s ({result['realtime_factor']}x realtime), "
            f"lang={result['language']}"
        )
        print(result["text"][:600])

    scored = [item for item in results if "text" in item]
    reference_model = args.reference_model or (scored[0]["model"] if scored else None)
    reference = next((item for item in scored if item["model"] == reference_model), None)
    if reference:
        for item in scored:
            item["wer_vs_reference"] = round(wer(str(reference["text"]), str(item["text"])), 4)
            item["cer_vs_reference"] = round(cer(str(reference["text"]), str(item["text"])), 4)
        print(f"\nreference model: {reference_model}")
        for item in scored:
            print(
                f"{item['model']:<10} wer={item['wer_vs_reference']:.2%} "
                f"cer={item['cer_vs_reference']:.2%} rtf={item['realtime_factor']}x"
            )

    payload = {
        "audio": str(canonical),
        "reference_model": reference_model,
        "results": results,
    }
    if args.output:
        Path(args.output).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\nreport: {args.output}")
    return 0 if scored else 1


if __name__ == "__main__":
    sys.exit(main())

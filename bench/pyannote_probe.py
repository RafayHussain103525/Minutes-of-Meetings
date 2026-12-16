"""WP2: does pyannote community-1 label the same audio coherently?

Runs the configured pipeline on the pre-denoise and post-denoise audio of one
job, then measures voiceprint cohesion of the resulting labels with the
WeSpeaker ONNX encoder. If denoised is incoherent and normalized is coherent,
Stage 2 (MossFormer2) is what destroys speaker identity for Stage 3.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.runtime.features import fbank
from src.runtime.ort_session import create_cpu_session
from src.utils import audio
from src.utils.matching import cosine, l2_normalize

RATE = 16_000
MELS = 80


def cohesion_of_labels(rows: list[dict], samples: np.ndarray, session: object, name: str) -> None:
    by_speaker: dict[str, list[list[float]]] = defaultdict(list)
    for row in rows:
        start, end = float(row["start"]), float(row["end"])
        if end - start < 1.0:
            continue
        clip = audio.slice_samples(samples, RATE, start, end)
        features = fbank(
            clip * 32768.0, RATE, n_mels=MELS, frame_len=400,
            frame_shift=160, n_fft=512, window="hamming", preemphasis=0.97,
        )
        features = features - features.mean(axis=0, keepdims=True)
        raw = session.run(None, {name: features[None].astype(np.float32)})[0]
        by_speaker[row["speaker"]].append(
            l2_normalize(np.asarray(raw, dtype=np.float32).reshape(-1).tolist())
        )
    for speaker, vectors in sorted(by_speaker.items()):
        sims = [
            cosine(vectors[i], vectors[j])
            for i in range(len(vectors))
            for j in range(i + 1, len(vectors))
        ]
        mean = sum(sims) / len(sims) if sims else float("nan")
        print(f"   {speaker}: {len(vectors)} windows, mean cosine {mean:.3f}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--data-dir", default="/data")
    parser.add_argument("--models", default="/app/models")
    parser.add_argument("--sources", default="normalized,denoised")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--min-speakers", type=int, default=None)
    parser.add_argument("--max-speakers", type=int, default=None)
    args = parser.parse_args()
    models = Path(args.models)
    job_dir = Path(args.data_dir) / "jobs" / args.job

    import pyannote.audio  # noqa: F401
    import torch

    torch.set_num_threads(args.threads)
    pipeline = pyannote.audio.Pipeline.from_pretrained(
        str(models / "diarize" / "pyannote-community-1")
    )
    session = create_cpu_session(str(models / "onnx" / "wespeaker_resnet34.onnx"))
    name = session.get_inputs()[0].name

    for source in args.sources.split(","):
        path = job_dir / "work" / f"{source}.wav"
        if not path.is_file():
            print(f"{source}: missing")
            continue
        bounds = {}
        if args.min_speakers is not None:
            bounds["min_speakers"] = args.min_speakers
        if args.max_speakers is not None:
            bounds["max_speakers"] = args.max_speakers
        output = pipeline(str(path), **bounds)
        annotation = getattr(output, "speaker_diarization", output)
        rows = [
            {"start": float(segment.start), "end": float(segment.end), "speaker": str(label)}
            for segment, _track, label in annotation.itertracks(yield_label=True)
        ]
        labels = sorted({row["speaker"] for row in rows})
        print(f"{source}: {len(rows)} turns, {len(labels)} speakers {labels}")
        samples, rate = audio.read_wav(path)
        if rate != RATE:
            samples = audio.resample_audio(samples, rate, RATE)
        cohesion_of_labels(rows, samples, session, name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

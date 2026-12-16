"""WP2 diagnostic v4: cosine matrix over clean turns plus half-turn splits.

Two guaranteed same-speaker pairs (a long clean turn split in half) are placed
next to same-label and other-label turns. If the matrix shows no block
structure even for the halves of one turn, the encoder is broken; if it does,
the diarizer's labels are the problem.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.runtime.features import fbank
from src.runtime.ort_session import create_cpu_session
from src.utils import audio
from src.utils.matching import cosine, l2_normalize

RATE = 16_000
MELS = 80


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--data-dir", default="/data")
    parser.add_argument("--models", default="/app/models")
    args = parser.parse_args()
    models = Path(args.models)
    job_dir = Path(args.data_dir) / "jobs" / args.job
    meta = json.loads((job_dir / "diarization.json").read_text(encoding="utf-8"))

    clean = [t for t in meta["turns"] if not t.get("overlap") and t["end"] - t["start"] >= 1.0]
    by_speaker: dict[str, list[dict]] = {}
    for turn in clean:
        by_speaker.setdefault(turn["speaker_id"], []).append(turn)
    speakers = sorted(by_speaker, key=lambda spk: -len(by_speaker[spk]))
    longest = max(by_speaker[speakers[0]], key=lambda t: t["end"] - t["start"])
    mid = (longest["start"] + longest["end"]) / 2

    spans = [
        (longest["start"], mid),
        (mid, longest["end"]),
    ]
    labels = ["A1(split)", "A2(split)"]
    for speaker in speakers[:2]:
        turns = sorted(by_speaker[speaker], key=lambda t: -(t["end"] - t["start"]))
        for turn in turns[:3]:
            spans.append((turn["start"], turn["end"]))
            labels.append(f"{speaker}@{turn['start']:.0f}s")

    samples, rate = audio.read_wav(job_dir / "work" / "denoised.wav")
    if rate != RATE:
        samples = audio.resample_audio(samples, rate, RATE)
    print("abs max:", float(np.abs(samples).max()))

    session = create_cpu_session(str(models / "onnx" / "wespeaker_resnet34.onnx"))
    name = session.get_inputs()[0].name

    def embed(clip: np.ndarray) -> list[float]:
        features = fbank(
            clip * 32768.0, RATE, n_mels=MELS, frame_len=400,
            frame_shift=160, n_fft=512, window="hamming", preemphasis=0.97,
        )
        features = features - features.mean(axis=0, keepdims=True)
        raw = session.run(None, {name: features[None].astype(np.float32)})[0]
        return l2_normalize(np.asarray(raw, dtype=np.float32).reshape(-1).tolist())

    vectors = [embed(audio.slice_samples(samples, RATE, s, e)) for s, e in spans]
    header = "            " + "".join(f"{i:>8d}" for i in range(len(vectors)))
    print(header)
    for i, left in enumerate(vectors):
        row = "".join(f"{cosine(left, right):8.2f}" for right in vectors)
        print(f"{labels[i]:12s}{row}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

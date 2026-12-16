"""WP2: same-voice vs different-voice cosine, measured on real turns.

Within one diarizer turn the voice is (almost always) one person; across turns
of two different labels it is not. Sliding 1.6 s / 0.8 s windows inside each
turn give many pairs. If within-turn pairs are clearly above cross-turn pairs,
the WeSpeaker embeddings carry speaker identity and the clustering is what is
wrong; if not, the encoder is the suspect.

Usage: python bench/turn_cohesion.py --job <job_id>
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

from src.runtime.features import fbank
from src.runtime.ort_session import create_cpu_session
from src.utils import audio
from src.utils.matching import cosine, l2_normalize

RATE = 16_000
MELS = 80
WINDOW_S = 1.6
HOP_S = 0.8


def embed(clip: np.ndarray, session: object, name: str) -> list[float]:
    features = fbank(
        clip * 32768.0, RATE, n_mels=MELS, frame_len=400,
        frame_shift=160, n_fft=512, window="hamming", preemphasis=0.97,
    )
    features = features - features.mean(axis=0, keepdims=True)
    raw = session.run(None, {name: features[None].astype(np.float32)})[0]
    return l2_normalize(np.asarray(raw, dtype=np.float32).reshape(-1).tolist())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--data-dir", default="/data")
    parser.add_argument("--models", default="/app/models")
    args = parser.parse_args()
    job_dir = Path(args.data_dir) / "jobs" / args.job
    meta = json.loads((job_dir / "diarization.json").read_text(encoding="utf-8"))

    samples, rate = audio.read_wav(job_dir / "work" / "denoised.wav")
    if rate != RATE:
        samples = audio.resample_audio(samples, rate, RATE)
    session = create_cpu_session(str(Path(args.models) / "onnx" / "wespeaker_resnet34.onnx"))
    name = session.get_inputs()[0].name

    per_turn: list[tuple[str, list[list[float]]]] = []
    for turn in meta["turns"]:
        if turn.get("overlap"):
            continue
        start, end = float(turn["start"]), float(turn["end"])
        if end - start < WINDOW_S:
            continue
        vectors = []
        cursor = start
        while cursor + WINDOW_S <= end + 1e-6:
            vectors.append(embed(audio.slice_samples(samples, RATE, cursor, cursor + WINDOW_S), session, name))
            cursor += HOP_S
        if len(vectors) >= 2:
            per_turn.append((turn["speaker_id"], vectors))

    within: list[float] = []
    per_turn_means: list[float] = []
    for _speaker, vectors in per_turn:
        sims = [
            cosine(vectors[i], vectors[j])
            for i in range(len(vectors))
            for j in range(i + 1, len(vectors))
        ]
        within.extend(sims)
        per_turn_means.append(sum(sims) / len(sims))

    cross: list[float] = []
    for i, (speaker_a, vectors_a) in enumerate(per_turn):
        for speaker_b, vectors_b in per_turn[i + 1 :]:
            if speaker_a == speaker_b:
                continue
            cross.append(cosine(vectors_a[0], vectors_b[0]))

    print(f"clean turns with >=2 windows: {len(per_turn)}")
    print(
        f"per-turn cohesion: median {statistics.median(per_turn_means):.3f}, "
        f"min {min(per_turn_means):.3f}, max {max(per_turn_means):.3f}"
    )
    print(f"within-turn pairs: n={len(within)} mean {sum(within) / len(within):.3f}")
    print(f"cross-turn pairs (different labels): n={len(cross)} mean {sum(cross) / len(cross):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

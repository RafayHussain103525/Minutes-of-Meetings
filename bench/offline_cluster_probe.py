"""WP2: how many speakers does clustering on the WeSpeaker embeddings find?

This is the ``vad_ecapa`` path's algorithm (1.6 s windows, 0.8 s hop,
average-linkage on cosine distance, small-cluster merge), run on the denoised
audio of a job with the configured threshold. It answers the only question the
speaker count needs: does clustering of sane embeddings agree with pyannote's
two speakers, or does it find more?

Usage: python bench/offline_cluster_probe.py --job <job_id> [--threshold 0.5]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from config.settings import get_settings
from src.runtime.features import fbank
from src.runtime.ort_session import create_cpu_session
from src.stages.diarize import cluster_embeddings, merge_small_clusters, window_spans
from src.utils import audio, intervals
from src.utils.matching import cosine, l2_normalize

RATE = 16_000
MELS = 80


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--data-dir", default="/data")
    parser.add_argument("--models", default="/app/models")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cfg = get_settings().diarization
    job_dir = Path(args.data_dir) / "jobs" / args.job
    meta = json.loads((job_dir / "diarization.json").read_text(encoding="utf-8"))

    samples, rate = audio.read_wav(job_dir / "work" / "denoised.wav")
    if rate != RATE:
        samples = audio.resample_audio(samples, rate, RATE)

    import silero_vad

    model = silero_vad.load_silero_vad()
    timestamps = silero_vad.get_speech_timestamps(
        torch.from_numpy(samples), model, sampling_rate=RATE,
        threshold=cfg.vad_threshold,
        min_speech_duration_ms=cfg.vad_min_speech_ms,
        min_silence_duration_ms=cfg.vad_min_silence_ms,
        return_seconds=True,
    )
    speech = intervals.merge([(float(t["start"]), float(t["end"])) for t in timestamps])
    spans = window_spans(speech, cfg.fallback_window_s, cfg.fallback_hop_s, cfg.fallback_min_window_s)
    print(f"speech regions {len(speech)}, windows {len(spans)}")

    session = create_cpu_session(str(Path(args.models) / "onnx" / "wespeaker_resnet34.onnx"))
    name = session.get_inputs()[0].name
    vectors: list[list[float]] = []
    for start, end in spans:
        clip = audio.slice_samples(samples, RATE, start, end)
        features = fbank(
            clip * 32768.0, RATE, n_mels=MELS, frame_len=400,
            frame_shift=160, n_fft=512, window="hamming", preemphasis=0.97,
        )
        features = features - features.mean(axis=0, keepdims=True)
        raw = session.run(None, {name: features[None].astype(np.float32)})[0]
        vectors.append(l2_normalize(np.asarray(raw, dtype=np.float32).reshape(-1).tolist()))

    raw_labels = cluster_embeddings(vectors, args.threshold, cfg.fallback_max_speakers)
    labels, merges = merge_small_clusters(
        vectors, raw_labels, [e - s for s, e in spans], cfg.fallback_merge_min_speech_s
    )
    grouped: dict[int, list[list[float]]] = defaultdict(list)
    for label, vector in zip(labels, vectors, strict=True):
        grouped[label].append(vector)
    print(f"threshold {args.threshold}: {len(set(raw_labels))} clusters, "
          f"{len(grouped)} after merge ({len(merges)} merged)")
    for label, members in sorted(grouped.items()):
        sims = [
            cosine(members[i], members[j])
            for i in range(len(members))
            for j in range(i + 1, len(members))
        ]
        mean = sum(sims) / len(sims) if sims else float("nan")
        print(f"  cluster {label}: {len(members)} windows, cohesion {mean:.3f}")
    # Same comparison the pipeline uses: how similar are cluster centroids?
    centroids = [
        l2_normalize([sum(c) / len(m) for c in zip(*m, strict=True)]) for m in grouped.values()
    ]
    if len(centroids) > 1:
        off = [
            cosine(centroids[i], centroids[j])
            for i in range(len(centroids))
            for j in range(i + 1, len(centroids))
        ]
        print(f"  centroid cross-similarity mean {sum(off) / len(off):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

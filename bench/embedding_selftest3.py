"""WP2 diagnostic v3: which link in the chain loses speaker identity?

Clips come from NON-overlapping diarized turns only (overlap turns carry two
voices and make any same-speaker test meaningless):

    A1, A2 = two separate turns of the speaker with the most clean turns
    B      = a clean turn of the other speaker

Each clip is embedded from two audio sources (before and after denoise) with
two encoders (WeSpeaker ONNX, speechbrain ECAPA). If ECAPA also fails, the
clips are the problem; if only one source fails, the audio path is the problem.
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


def clean_turns(meta: dict) -> tuple[list[dict], list[str]]:
    by_speaker: dict[str, list[dict]] = {}
    for turn in meta["turns"]:
        if turn.get("overlap"):
            continue
        if turn["end"] - turn["start"] < 1.0:
            continue
        by_speaker.setdefault(turn["speaker_id"], []).append(turn)
    speakers = sorted(by_speaker, key=lambda spk: -len(by_speaker[spk]))
    return by_speaker, speakers


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--data-dir", default="/data")
    parser.add_argument("--models", default="/app/models")
    parser.add_argument("--ecapa", default="/tmp/ecapa")
    args = parser.parse_args()
    models = Path(args.models)
    job_dir = Path(args.data_dir) / "jobs" / args.job

    meta = json.loads((job_dir / "diarization.json").read_text(encoding="utf-8"))
    by_speaker, speakers = clean_turns(meta)
    print("clean turns per speaker:", {k: len(v) for k, v in by_speaker.items()})
    if len(speakers) < 2:
        raise SystemExit("need two speakers with clean turns")
    a_turns = sorted(by_speaker[speakers[0]], key=lambda t: -(t["end"] - t["start"]))
    b_turns = sorted(by_speaker[speakers[1]], key=lambda t: -(t["end"] - t["start"]))
    chosen = [a_turns[0], a_turns[1], b_turns[0]]
    spans = [(t["start"], t["end"]) for t in chosen]
    print("A1", spans[0], "A2", spans[1], "B", spans[2], "speakers", speakers[0], speakers[1])

    session = create_cpu_session(str(models / "onnx" / "wespeaker_resnet34.onnx"))
    name = session.get_inputs()[0].name

    def wespeaker(clip: np.ndarray) -> list[float]:
        features = fbank(
            clip * 32768.0, RATE, n_mels=MELS, frame_len=400,
            frame_shift=160, n_fft=512, window="hamming", preemphasis=0.97,
        )
        features = features - features.mean(axis=0, keepdims=True)
        raw = session.run(None, {name: features[None].astype(np.float32)})[0]
        return l2_normalize(np.asarray(raw, dtype=np.float32).reshape(-1).tolist())

    ecapa_fn = None
    ecapa_dir = Path(args.ecapa)
    if ecapa_dir.is_dir():
        import torch
        from speechbrain.inference.speaker import EncoderClassifier

        run_dir = Path("/tmp/ecapa_run")
        run_dir.mkdir(parents=True, exist_ok=True)
        ecapa = EncoderClassifier.from_hparams(
            source=str(ecapa_dir), savedir=str(run_dir), run_opts={"device": "cpu"}
        )
        print("ecapa loaded")

        def ecapa_fn(clip: np.ndarray) -> list[float]:
            with torch.inference_mode():
                out = ecapa.encode_batch(torch.from_numpy(clip)[None])
            return l2_normalize(out.reshape(-1).numpy().tolist())

    sources = {
        "normalized": job_dir / "work" / "normalized.wav",
        "denoised": job_dir / "work" / "denoised.wav",
    }
    ingest = json.loads((job_dir / "ingest.json").read_text(encoding="utf-8"))
    raw_path = Path(ingest.get("audio_path", ""))
    if raw_path.is_file():
        sources["upload"] = raw_path

    for label, path in sources.items():
        if not path.is_file():
            print(f"{label}: missing {path}")
            continue
        samples, rate = audio.read_wav(path)
        if rate != RATE:
            samples = audio.resample_audio(samples, rate, RATE)
        clips = [audio.slice_samples(samples, RATE, s, e) for s, e in spans]
        for encoder, fn in (("wespeaker", wespeaker), ("ecapa", ecapa_fn)):
            if fn is None:
                continue
            vectors = [fn(clip) for clip in clips]
            same = cosine(vectors[0], vectors[1])
            cross = cosine(vectors[0], vectors[2])
            print(
                f"{label:11s} {encoder:10s} same={same:6.3f} cross={cross:6.3f} "
                f"margin={same - cross:6.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

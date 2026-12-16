"""WP2 diagnostic v2: is the WeSpeaker graph itself sane?

v1 showed low same-speaker similarity for BOTH the numpy fbank and pyannote's
own compute_fbank, so the feature path is not the first suspect. This script
checks the graph and its weights:

1. the checkpoint's key names, and whether ``load_state_dict(strict=True)``
   accepts them (``strict=False`` in the exporter can hide a hen-and-egg
   mismatch and leave random weights);
2. ONNX output vs the PyTorch resnet on the same features;
3. same-speaker similarity from ONE turn split in half (no reliance on the
   diarizer's labels), against a turn of another speaker;
4. full pyannote ``WeSpeakerResNet34.forward(waveform)`` as the reference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.runtime.features import fbank
from src.runtime.ort_session import create_cpu_session
from src.utils import audio
from src.utils.matching import cosine, l2_normalize

RATE = 16_000
MELS = 80


def clips_from_job(job_dir: Path, samples: np.ndarray) -> tuple[list[np.ndarray], list[str]]:
    data = json.loads((job_dir / "diarization.json").read_text(encoding="utf-8"))
    by_speaker: dict[str, list[dict]] = {}
    for turn in data["turns"]:
        by_speaker.setdefault(turn["speaker_id"], []).append(turn)
    speakers = sorted(by_speaker, key=lambda spk: -len(by_speaker[spk]))
    longest = max(by_speaker[speakers[0]], key=lambda t: t["end"] - t["start"])
    middle = (longest["start"] + longest["end"]) / 2
    first = audio.slice_samples(samples, RATE, longest["start"], middle)
    second = audio.slice_samples(samples, RATE, middle, longest["end"])
    other_turn = max(by_speaker[speakers[1]], key=lambda t: t["end"] - t["start"])
    other = audio.slice_samples(samples, RATE, other_turn["start"], other_turn["end"])
    print(
        "same turn",
        (round(longest["start"], 2), round(longest["end"], 2)),
        "other turn",
        (round(other_turn["start"], 2), round(other_turn["end"], 2)),
        speakers,
    )
    return [first, second, other], ["A1", "A2", "B"]


def numpy_features(clip: np.ndarray) -> np.ndarray:
    features = fbank(
        clip * 32768.0,
        RATE,
        n_mels=MELS,
        frame_len=400,
        frame_shift=160,
        n_fft=512,
        window="hamming",
        preemphasis=0.97,
    )
    return features - features.mean(axis=0, keepdims=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--data-dir", default="/data")
    parser.add_argument("--models", default="/app/models")
    args = parser.parse_args()
    models = Path(args.models)

    job_dir = Path(args.data_dir) / "jobs" / args.job
    samples, rate = audio.read_wav(job_dir / "work" / "denoised.wav")
    if rate != RATE:
        samples = audio.resample_audio(samples, rate, RATE)
    clips, labels = clips_from_job(job_dir, samples)

    weights = models / "embeddings" / "wespeaker-resnet34" / "pytorch_model.bin"
    state = torch.load(str(weights), map_location="cpu", weights_only=False)
    state = state.get("state_dict", state)
    keys = list(state)
    print("checkpoint keys:", len(keys), keys[:3], "...")
    print("resnet keys:", sum(1 for k in keys if k.startswith("resnet.")))

    from pyannote.audio.models.embedding import WeSpeakerResNet34

    model = WeSpeakerResNet34(sample_rate=RATE, num_channels=1, num_mel_bins=MELS)
    report = model.load_state_dict(state, strict=False)
    print("missing:", len(report.missing_keys), report.missing_keys[:4])
    print("unexpected:", len(report.unexpected_keys), report.unexpected_keys[:4])
    model.eval()

    session = create_cpu_session(str(models / "onnx" / "wespeaker_resnet34.onnx"))
    name = session.get_inputs()[0].name
    print("graph input", name, session.get_inputs()[0].shape)

    def onnx(features: np.ndarray) -> list[float]:
        raw = session.run(None, {name: features[None].astype(np.float32)})[0]
        vector = np.asarray(raw, dtype=np.float32).reshape(-1)
        print("   onnx output dim", vector.shape, "norm", round(float(np.linalg.norm(vector)), 3))
        return l2_normalize(vector.tolist())

    results: dict[str, list[list[float]]] = {"numpy": [], "pyannote_fbank": [], "torch_forward": []}
    for clip in clips:
        feats = numpy_features(clip)
        results["numpy"].append(onnx(feats))
        with torch.no_grad():
            torch_features = model.compute_fbank(
                torch.from_numpy(clip.astype(np.float32))[None, None]
            ).reshape(1, -1, MELS)
            torch_embedding = model.resnet(torch_features)[1].reshape(-1).numpy()
            forward_embedding = model(torch.from_numpy(clip.astype(np.float32))[None, None])
        print(
            "   torch resnet vs onnx(features) cosine:",
            round(cosine(l2_normalize(torch_embedding.tolist()), results["numpy"][-1]), 4),
        )
        results["pyannote_fbank"].append(onnx(torch_features[0].numpy()))
        results["torch_forward"].append(l2_normalize(forward_embedding.reshape(-1).tolist()))

    print(f"{'path':16s} {'same(A1,A2)':>12s} {'cross(A1,B)':>12s} {'margin':>8s}")
    for label, vectors in results.items():
        same = cosine(vectors[0], vectors[1])
        cross = cosine(vectors[0], vectors[2])
        print(f"{label:16s} {same:12.4f} {cross:12.4f} {same - cross:8.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""WP2 diagnostic: are the WeSpeaker embeddings sane?

Cuts clips from one real job's diarized turns (two from one speaker, one from
another), encodes each clip three ways, and prints same-speaker vs
cross-speaker cosine similarity for each path:

1. ``numpy``      - src.runtime.features.fbank (what the pipeline feeds today)
2. ``pyannote``   - pyannote WeSpeakerResNet34.compute_fbank (the checkpoint's
                    own Kaldi fbank), same ONNX graph
3. ``ecapa``      - speechbrain ECAPA cache in models/ecapa, if present

Usage (inside the worker, /data is the job data mount):

    python bench/embedding_selftest.py --job <job_id>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from config.settings import get_settings
from src.runtime.features import fbank
from src.runtime.ort_session import create_cpu_session
from src.utils import audio
from src.utils.matching import cosine, l2_normalize

RATE = 16_000
MELS = 80


def pick_clips(job_dir: Path) -> tuple[list[tuple[float, float]], list[str]]:
    data = json.loads((job_dir / "diarization.json").read_text(encoding="utf-8"))
    turns = data["turns"]
    by_speaker: dict[str, list[dict]] = {}
    for turn in turns:
        by_speaker.setdefault(turn["speaker_id"], []).append(turn)
    speakers = sorted(by_speaker, key=lambda spk: -len(by_speaker[spk]))
    if len(speakers) < 2:
        raise SystemExit(f"need two speakers, job has {speakers}")
    same = sorted(by_speaker[speakers[0]], key=lambda t: -(t["end"] - t["start"]))[:2]
    other = sorted(by_speaker[speakers[1]], key=lambda t: -(t["end"] - t["start"]))[:1]
    spans = [(float(t["start"]), float(t["end"])) for t in same + other]
    labels = [speakers[0], speakers[0], speakers[1]]
    return spans, labels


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


def pyannote_features(model: object, clip: np.ndarray) -> np.ndarray:
    import torch

    waveform = torch.from_numpy(clip.astype(np.float32))[None, None]
    with torch.no_grad():
        features = model.compute_fbank(waveform).numpy()
    # vmap keeps the channel axis: [batch, 1, frames, mels] -> [frames, mels]
    return features.reshape(features.shape[-2], features.shape[-1])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--data-dir", default="/data")
    parser.add_argument("--models", default="/app/models")
    args = parser.parse_args()

    settings = get_settings()
    job_dir = Path(args.data_dir) / "jobs" / args.job
    wav = job_dir / "work" / "denoised.wav"
    samples, rate = audio.read_wav(wav)
    if rate != RATE:
        samples = audio.resample_audio(samples, rate, RATE)
    spans, labels = pick_clips(job_dir)
    clips = [audio.slice_samples(samples, RATE, start, end) for start, end in spans]
    print("clips:", [(round(s, 2), round(e, 2)) for s, e in spans], labels)

    graph = Path(args.models) / "onnx" / "wespeaker_resnet34.onnx"
    session = create_cpu_session(str(graph))
    name = session.get_inputs()[0].name

    def onnx(features: np.ndarray) -> list[float]:
        raw = session.run(None, {name: features[None].astype(np.float32)})[0]
        return l2_normalize(np.asarray(raw, dtype=np.float32).reshape(-1).tolist())

    from pyannote.audio.models.embedding import WeSpeakerResNet34
    import torch

    model = WeSpeakerResNet34(sample_rate=RATE, num_channels=1, num_mel_bins=MELS)
    state = torch.load(
        str(Path(args.models) / "embeddings" / "wespeaker-resnet34" / "pytorch_model.bin"),
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(state.get("state_dict", state), strict=False)
    model.eval()

    results: dict[str, list[list[float]]] = {"numpy": [], "pyannote": []}
    for clip in clips:
        results["numpy"].append(onnx(numpy_features(clip)))
        results["pyannote"].append(onnx(pyannote_features(model, clip)))

    ecapa_dir = Path(args.models) / "ecapa"
    if ecapa_dir.is_dir():
        from speechbrain.inference.speaker import EncoderClassifier

        classifier = EncoderClassifier.from_hparams(
            source=str(ecapa_dir), savedir=str(ecapa_dir), run_opts={"device": "cpu"}
        )
        results["ecapa"] = []
        for clip in clips:
            with torch.inference_mode():
                emb = classifier.encode_batch(torch.from_numpy(clip)[None])
            results["ecapa"].append(l2_normalize(emb.reshape(-1).numpy().tolist()))

    print(f"{'path':10s} {'same(C1,C2)':>12s} {'cross(C1,C3)':>13s} {'margin':>8s}")
    for label, vectors in results.items():
        same = cosine(vectors[0], vectors[1])
        cross = cosine(vectors[0], vectors[2])
        print(f"{label:10s} {same:12.4f} {cross:13.4f} {same - cross:8.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

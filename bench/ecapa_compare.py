"""WP2: same-voice vs different-voice cosine, WeSpeaker ONNX vs cached ECAPA."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

from src.runtime.features import fbank
from src.runtime.ort_session import create_cpu_session
from src.utils import audio
from src.utils.matching import cosine, l2_normalize

RATE, MELS = 16000, 80

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--data-dir", default="/data")
    ap.add_argument("--models", default="/app/models")
    ap.add_argument("--ecapa", default="/tmp/ecapa")
    a = ap.parse_args()
    job = Path(a.data_dir) / "jobs" / a.job
    samples, rate = audio.read_wav(job / "work" / "denoised.wav")
    if rate != RATE:
        samples = audio.resample_audio(samples, rate, RATE)
    # 131.0-133.7 and 42.5-46.6 are the same voice (cosine 0.75 with WeSpeaker);
    # 98.7-101.3 is a turn of the other speaker.
    spans = [(131.03, 133.73), (42.5, 46.6), (98.665, 101.281)]
    clips = [audio.slice_samples(samples, RATE, s, e) for s, e in spans]

    session = create_cpu_session(str(Path(a.models) / "onnx" / "wespeaker_resnet34.onnx"))
    name = session.get_inputs()[0].name
    def wsp(clip):
        f = fbank(clip * 32768.0, RATE, n_mels=MELS, frame_len=400, frame_shift=160,
                  n_fft=512, window="hamming", preemphasis=0.97)
        f = f - f.mean(axis=0, keepdims=True)
        raw = session.run(None, {name: f[None].astype(np.float32)})[0]
        return l2_normalize(np.asarray(raw, dtype=np.float32).reshape(-1).tolist())

    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    run_dir = Path("/tmp/ecapa_run"); run_dir.mkdir(parents=True, exist_ok=True)
    clf = EncoderClassifier.from_hparams(source=a.ecapa, savedir=str(run_dir), run_opts={"device": "cpu"})
    def ecapa(clip):
        with torch.inference_mode():
            out = clf.encode_batch(torch.from_numpy(clip)[None])
        return l2_normalize(out.reshape(-1).numpy().tolist())

    for label, fn in (("wespeaker_onnx", wsp), ("ecapa", ecapa)):
        v = [fn(c) for c in clips]
        same, cross = cosine(v[0], v[1]), cosine(v[1], v[2])
        print(f"{label:15s} same={same:6.3f} cross={cross:6.3f} margin={same-cross:6.3f}")
    return 0

raise SystemExit(main())

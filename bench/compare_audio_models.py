"""Compare Whisper and an audio model on the same clip (used for one check)."""

from __future__ import annotations

import base64
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402

JOB = ROOT / "data" / "jobs" / "2695580da997410088a6e3f98c5ae5ca"
MODEL_DIR = Path("D:/models/onnx/faster-whisper-large-v3-urdu-int8")
CLIPS = [("SPK_02", 3.65, 18.89), ("SPK_01", 19.85, 33.25)]


def main() -> int:
    from faster_whisper import WhisperModel

    from src.utils import audio

    whisper = WhisperModel(
        str(MODEL_DIR), device="cpu", compute_type="int8", cpu_threads=12, local_files_only=True
    )
    for speaker, start, end in CLIPS:
        samples, rate = audio.read_wav(JOB / "tracks" / f"{speaker}.wav")
        clip = audio.slice_samples(samples, rate, start, end)
        path = ROOT / "data" / "regen" / f"cmp_{speaker}_{int(start)}.wav"
        audio.write_wav(path, clip, rate)
        started = time.perf_counter()
        segments, info = whisper.transcribe(
            str(path), language="ur", beam_size=5, temperature=0.0, vad_filter=True
        )
        text = " ".join(segment.text.strip() for segment in segments)
        whisper_s = round(time.perf_counter() - started, 1)

        started = time.perf_counter()
        encoded = base64.b64encode(path.read_bytes()).decode()
        response = httpx.post(
            "http://127.0.0.1:11434/v1/chat/completions",
            json={
                "model": "gemma4:e4b",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "Transcribe this speech in Roman Urdu (Urdu written in "
                                    "English letters). Only output the transcription."
                                ),
                            },
                            {
                                "type": "input_audio",
                                "input_audio": {"data": encoded, "format": "wav"},
                            },
                        ],
                    }
                ],
                "stream": False,
            },
            timeout=600.0,
        )
        chat_s = round(time.perf_counter() - started, 1)
        if response.status_code >= 400:
            chat = f"HTTP {response.status_code}: {response.text[:200]}"
        else:
            chat = response.json()["choices"][0]["message"]["content"].strip()
        print(f"--- {speaker} {start}-{end} ({len(clip)/rate:.1f}s)")
        print(f"whisper ({whisper_s}s): {text}")
        print(f"gemma4 chat ({chat_s}s): {chat}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

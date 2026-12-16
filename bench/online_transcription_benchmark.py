"""Benchmark an online (hosted) transcription model on one recording.

Complements bench/local_whisper_benchmark.py: that one runs faster-whisper
locally; this one calls a hosted ASR endpoint so the two can be compared
(WER/CER) on identical audio.

Supported providers (OpenAI-compatible /v1/audio/transcriptions):
  - OpenAI Whisper  (OPENAI_API_KEY, base URL https://api.openai.com/v1)
  - Groq Whisper    (GROQ_API_KEY,   base URL https://api.groq.com/openai/v1)
  - Any OpenAI-compatible endpoint via --base-url / --api-key-env

Usage:
    OPENAI_API_KEY=sk-... python bench/online_transcription_benchmark.py \\
        --audio "data/jobs/<job>/work/normalized.wav" \\
        --provider openai --model whisper-1 \\
        --output data/bench/online_whisper.json

Compare against the local run with:
    python -c "import json; ..."  (or diff the two JSON text fields)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROVIDERS = {
    "openai": ("OPENAI_API_KEY", "https://api.openai.com/v1", "whisper-1"),
    "groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1", "whisper-large-v3"),
}


def transcribe_openai_compat(audio_path: Path, base_url: str, api_key: str, model: str, language: str | None) -> dict:
    url = base_url.rstrip("/") + "/audio/transcriptions"
    boundary = "----benchboundary"
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()

    parts = []
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{audio_path.name}\"\r\nContent-Type: audio/mpeg\r\n\r\n".encode())
    parts.append(audio_bytes)
    parts.append(f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n".encode())
    if language:
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n{language}\r\n".encode())
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\ntext\r\n".encode())
    parts.append(f"--{boundary}--\r\n".encode())
    body = b"".join(parts)

    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
    )
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        text = resp.read().decode("utf-8").strip()
    elapsed = time.perf_counter() - started
    return {
        "provider": "openai-compat",
        "base_url": base_url,
        "model": model,
        "text": text,
        "transcribe_s": round(elapsed, 1),
        "words": len(text.split()),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--provider", choices=list(PROVIDERS), default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--language", default=None, help="ISO code, e.g. ur")
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    source = Path(args.audio)
    if not source.is_file():
        print(f"audio not found: {source}", file=sys.stderr)
        return 2

    if args.provider:
        env_name, default_base, default_model = PROVIDERS[args.provider]
        base_url = args.base_url or default_base
        api_key_env = args.api_key_env or env_name
        model = args.model or default_model
    else:
        if not (args.base_url and args.api_key_env and args.model):
            print("provide --provider OR (--base-url --api-key-env --model)", file=sys.stderr)
            return 2
        base_url = args.base_url
        api_key_env = args.api_key_env
        model = args.model

    api_key = os.environ.get(api_key_env)
    if not api_key:
        print(f"missing env var {api_key_env}", file=sys.stderr)
        return 2

    print(f"provider base: {base_url} model: {model}")
    try:
        result = transcribe_openai_compat(source, base_url, api_key, model, args.language)
    except Exception as exc:
        print(f"failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(f"{result['transcribe_s']}s, {result['words']} words")
    print(result["text"][:800])

    payload = {"audio": str(source), "result": result}
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"report: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

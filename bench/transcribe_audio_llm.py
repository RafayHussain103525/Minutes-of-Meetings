"""Transcribe a finished job's speaker tracks with an audio model.

Stage 6 alternative (``AI_ASR__PROVIDER=audio_llm``) run against the artifacts
of an existing job, so a model can be measured without re-running denoise,
diarization and separation:

    python bench/transcribe_audio_llm.py --job 2695... --model gemma4:e4b

It uses the same functions as the stage (:func:`speaker_ranges` and
:func:`transcribe_ranges`), so what it prints is what the stage would produce.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import Settings  # noqa: E402
from src.runtime.audio_llm import AudioLLMTranscriber, transcribe_ranges  # noqa: E402
from src.schemas.diarization import DiarizationResult  # noqa: E402
from src.schemas.media import TrackManifest  # noqa: E402
from src.stages.transcribe import speaker_ranges  # noqa: E402


def host_path(container_path: str) -> Path:
    """Map an artifact path written inside the container (/data/...) to the host."""
    if container_path.startswith("/data/"):
        return ROOT / "data" / container_path[len("/data/") :]
    return Path(container_path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--language", default="ur")
    parser.add_argument("--mode", default="chat", choices=("chat", "transcriptions"))
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--max-clip-s", type=float, default=30.0)
    parser.add_argument("--out", default=None, help="write the transcript JSON here")
    parser.add_argument("--limit", type=int, default=0, help="only the first N clips")
    args = parser.parse_args()

    job_dir = ROOT / "data" / "jobs" / args.job
    manifest = TrackManifest.model_validate(
        json.loads((job_dir / "tracks.json").read_text(encoding="utf-8"))
    )
    diarization = DiarizationResult.model_validate(
        json.loads((job_dir / "diarization.json").read_text(encoding="utf-8"))
    )
    settings = Settings(
        data_dir=ROOT / "data",
        models_root=ROOT / "models",
        asr={
            "provider": "audio_llm",
            "audio_llm_base_url": args.base_url,
            "audio_llm_model": args.model,
            "audio_llm_language": args.language or None,
            "audio_llm_max_clip_s": args.max_clip_s,
            "audio_llm_mode": args.mode,
        },
    )
    cfg = settings.asr
    transcriber = AudioLLMTranscriber(
        cfg.audio_llm_base_url,
        cfg.audio_llm_model,
        language=cfg.audio_llm_language,
        mode=cfg.audio_llm_mode,
        prompt=cfg.audio_llm_prompt or None,
        timeout_s=cfg.audio_llm_timeout_s,
    )
    work = ROOT / "data" / "regen" / f"audio_llm_{args.job[-8:]}"
    payload: dict[str, object] = {
        "job": args.job,
        "model": args.model,
        "language": args.language,
        "tracks": [],
    }
    started = time.perf_counter()
    for track in manifest.tracks:
        ranges = speaker_ranges(
            diarization.turns,
            track.speaker_id,
            manifest.duration_s,
            pad_s=cfg.range_pad_s,
            min_range_s=cfg.min_range_s,
            merge_gap_s=cfg.audio_llm_merge_gap_s,
        )
        if args.limit:
            ranges = ranges[: args.limit]
        segments, sent = transcribe_ranges(
            host_path(track.path),
            ranges,
            transcriber,
            segment_prefix=f"{track.speaker_id}-llm",
            max_clip_s=cfg.audio_llm_max_clip_s,
            min_range_s=cfg.min_range_s,
            work_dir=work / "clips",
        )
        print(f"{track.speaker_id}: clips={sent} segments={len(segments)}")
        for segment in segments:
            print(f"  [{segment.start:7.2f}-{segment.end:7.2f}] {segment.text}")
        payload["tracks"].append(
            {
                "speaker_id": track.speaker_id,
                "clips": sent,
                "segments": [segment.model_dump() for segment in segments],
            }
        )
    elapsed = round(time.perf_counter() - started, 1)
    payload["elapsed_s"] = elapsed
    payload["audio_s"] = round(transcriber.stats["audio_s"], 1)
    payload["real_time_factor"] = (
        round(transcriber.stats["audio_s"] / elapsed, 2) if elapsed > 0 else 0.0
    )
    print(
        f"model={args.model} clips={int(transcriber.stats['clips'])} "
        f"audio_s={payload['audio_s']} elapsed_s={elapsed} "
        f"rtf={payload['real_time_factor']}"
    )
    target = Path(args.out) if args.out else work / "transcript.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written={target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

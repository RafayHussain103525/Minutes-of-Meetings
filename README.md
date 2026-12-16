# Multilingual Audio Intelligence (100% on-premise)

Meeting recordings from noisy offices with heavy Urdu / English / Hinglish
code-switching and overlapping speech, turned into a Roman Urdu transcript and
structured Minutes of Meeting — with no external API calls.

## Pipeline (7 stages, 12 CPU cores, one model in RAM at a time)

| # | Stage | Module | Model family |
|---|-------|--------|--------------|
| 1 | Ingestion & standardisation | `src/stages/ingest.py` | FFmpeg `dynaudnorm` + EBU R128, 48 kHz mono |
| 2 | Speech enhancement | `src/stages/denoise.py` | MossFormer2_SE_48K on ONNX Runtime (INT8) |
| 3 | Global diarization + voiceprints | `src/stages/diarize.py` | Silero VAD, pyannote community-1, WeSpeaker ResNet34 ONNX |
| 4 | Selective separation | `src/stages/separate.py` | TIGER-speech ONNX + WeSpeaker ONNX match |
| 5 | Per-speaker tracks | `src/stages/assemble.py` | numpy timeline overlay |
| 6 | Multilingual ASR | `src/stages/transcribe.py` | whisper-large-v3-urdu (CT2 INT8) + large-v3 rescue |
| 7 | Merge, romanise, minutes | `src/stages/llm_postprocess.py` | Qwen3-32B on Ollama or `onnxruntime-genai` (+ rule romaniser) |

Design decisions that are not negotiable in this codebase:

* **Separation is selective.** Stage 4 slices clean, single-speaker audio
  directly from the cleaned WAV. Only `OverlapWindow`s from Stage 3 touch the
  separator, which is what prevents the global speaker-permutation failures of
  whole-file separation.
* **Native script first.** Whisper writes Urdu/Punjabi in native script (with
  English business terms in Latin). Romanisation and phonetic repair happen
  only in Stage 7, after the text is final.
* **One heavy model at a time.** `src/pipeline/vram.py` leases the device (GPU
  VRAM or CPU RAM) to a single stage. Stages 2, 3, 4 and 6 release the first
  model before loading the second (`unload_model`), and a lease that ends with a
  model still registered raises `VRAMError` instead of leaking into the next
  stage. On the CPU stack this is what leaves >= 24 GB free for Qwen3-32B.
* **Contracts, not dicts.** Every hand-off is a Pydantic model in
  `src/schemas/` with `extra="forbid"`, so a stage cannot silently change shape.
* **Romanisation never needs a model.** `src/utils/romanise.py` is a
  deterministic Urdu/Devanagari-to-Latin transliterator with a lexicon of
  frequent words. Stage 7 always fills `text_roman` with it first, then the
  local LLM may replace that text. Each turn records who wrote it in
  `text_roman_source` (`rule` or `llm`), and the transcript stays readable when
  no model server is reachable.
* **Nothing is silently dropped.** Low-confidence ASR is flagged on four
  signals (log-probability, `no_speech_prob`, mean word probability, share of
  words decoded below a coin flip) and `confidence_reason` names the one that
  failed; unmatched separated streams keep their audio and are counted, and a
  missing LLM degrades Stage 7 to the native-script transcript.

Model inventory and data flow: `ARCHITECTURE.md`.

Artifacts per job (`data/jobs/<job_id>/`):
`ingest.json`, `denoise.json`, `diarization.json`, `separation.json`,
`tracks.json`, `raw_transcript.json`, `dialogue.json`, `mom.json`,
`stages/*.json`, plus `work/`, `segments/`, `tracks/`.

## Quick start (Docker, GPU host)

```bash
cp .env.example .env            # set HF token once if weights are not cached yet
mkdir -p data models
docker compose build
docker compose up -d postgres redis minio minio-init api worker
docker compose --profile llm up -d vllm      # Stage 7 needs a local LLM server

open http://127.0.0.1:8000/                  # upload dashboard (jobs, transcript, minutes)
curl -F "file=@meeting.m4a" http://127.0.0.1:8000/api/v1/jobs
curl -X POST http://127.0.0.1:8000/api/v1/jobs/from-url \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://us02web.zoom.us/rec/download/....mp4","filename":"sync.mp4"}'
curl http://127.0.0.1:8000/api/v1/jobs/<job_id>
curl http://127.0.0.1:8000/api/v1/jobs/<job_id>/transcript
curl http://127.0.0.1:8000/api/v1/jobs/<job_id>/mom
curl -o SPK_01.wav http://127.0.0.1:8000/api/v1/jobs/<job_id>/tracks/SPK_01
```

## CPU-only hosts (12 cores / 32 GB)

No GPU (or no NVIDIA driver) needed. The CPU stack uses the newer local models
on ONNX Runtime, not the old Demucs / DeepFilterNet3 / ECAPA / SepFormer set:

```bash
# 1. Export the CPU artifacts once (writable mount; inference mounts read-only).
docker run --rm -v D:/models:/app/models audio-intelligence:cpu \
    python scripts/export_models_onnx.py --model all

# 2. Start the stack.
docker compose -f docker-compose.cpu.yml up -d --build
```

`AI_MODELS_HOST` (default `D:/models`) is the host folder mounted at
`/app/models`. The compose file sets `AI_CPU_THREADS=12`,
`OMP/MKL/OPENBLAS_NUM_THREADS=12`, `HF_HUB_OFFLINE=1`, Whisper `int8`,
`AI_DENOISE__BACKEND=mossformer2_onnx`, `AI_DIARIZATION__BACKEND=pyannote_community1`,
`AI_SEPARATION__BACKEND=tiger` and `AI_LLM__MODEL=qwen3:32b`.

The export script is idempotent and verifies each artifact on
`CPUExecutionProvider` with 12 intra-op threads. Exit code `2` means some model
was skipped; the reason is printed. MossFormer2 and TIGER-speech need their
upstream model code on `PYTHONPATH` to trace, and pyannote segmentation may stay
on PyTorch (the documented fallback).

The CPU image installs nothing through apt: ffmpeg and ffprobe are copied as
static binaries. The public MinIO images are no longer served, so this stack
keeps `AI_STORAGE__BACKEND=local`: artifacts stay under `data/jobs/<id>`.

### Qwen3-32B on the host

Ollama binds `127.0.0.1` by default, which a container cannot reach. Run it with
all 12 cores, flash attention and a quantized KV cache, then pull the model:

```bash
OLLAMA_HOST=0.0.0.0:11434 OLLAMA_FLASH_ATTENTION=1 \
OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_NUM_PARALLEL=1 ollama serve
ollama pull qwen3:32b        # Q4_K_M, about 20 GB
```

Stage 7 sends `options: {num_thread: 12, num_ctx: 8192}` and waits up to 900 s
(`AI_LLM__TIMEOUT_SECONDS`). If Ollama is unreachable, keep
`AI_LLM__SKIP_ON_UNAVAILABLE=true` and regenerate the minutes later from the
same artifacts:

```bash
python -m src.pipeline.runner --audio data/bench/ptt.ogg --work-dir data/jobs/<id> \
    --no-resume --only-stage llm_postprocess
```

For a pure ONNX path with no server, set `AI_LLM__BACKEND=ort_genai` and export
`qwen3-32b-int4-cpu` (`scripts/export_models_onnx.py --model qwen3`).

Local model comparison (quality/speed trade-off without any cloud call):

```bash
python bench/local_whisper_benchmark.py --audio data/jobs/<id>/work/normalized.wav \
    --models small large-v3 --output data/bench/whisper.json
```

## One-off run without the queue

```bash
python -m src.pipeline.runner --audio meeting.mp4 --work-dir data/jobs/demo
```

Resumable by design: existing artifacts are skipped (`--no-resume` to force a
full re-run).

## Models and offline operation

1. Populate `/app/models` once on a connected machine, then set
   `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` (already in the CPU compose
   file).
2. pyannote community-1 is loaded from a local directory, so no Hugging Face
   token is needed at run time.
3. Export the ONNX artifacts with `scripts/export_models_onnx.py`. The script
   skips existing files unless `--force` is passed, and prints the exact missing
   package for every model it cannot export.
4. Whisper reads `AI_ASR__MODEL_DIR` (Urdu) and `AI_ASR__RESCUE_MODEL_DIR`
   (English rescue). The ONNX artifacts live under `AI_ONNX_DIR`
   (default `<models_root>/onnx`).

## API

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/api/v1/jobs` | multipart upload, returns `202` + job id |
| GET | `/api/v1/jobs` | recent jobs |
| GET | `/api/v1/jobs/{id}` | status, stage reports, artifact paths |
| GET | `/api/v1/jobs/{id}/transcript` | merged dialogue (native + Roman) |
| GET | `/api/v1/jobs/{id}/transcript/raw` | raw per-track ASR with confidences |
| GET | `/api/v1/jobs/{id}/mom` | structured Minutes of Meeting |
| GET | `/api/v1/jobs/{id}/diarization` | turns, overlaps, voiceprints |
| GET | `/api/v1/jobs/{id}/tracks/{SPK_XX}` | isolated speaker WAV |
| GET | `/healthz` | liveness |

## Evaluation

```bash
python eval/evaluate.py --golden eval/golden_dataset --predictions data/jobs \
    --output eval/report.json
```

Writes DER (pyannote.metrics, 0.25 s collar) and cpWER (meeteval) per case plus
macro averages. Golden cases are `<case>/diarization.json` and
`<case>/transcript.json` — see `eval/golden_dataset/manifest.example.json`.

## Tests

```bash
pip install -e '.[dev]'
pytest                 # unit tests: intervals, matching, contracts, stages (mocked)
pytest -m gpu          # integration tests that need weights and a GPU
```

## Operational notes

* One Celery worker, `--concurrency=1`, `--max-tasks-per-child=1`; the CPU and
  the RAM budget are single resources, and the lease assumes serial stages.
* On 32 GB, Qwen3-32B at 4-bit (~20 GB) fits only after Stages 2-6 have released
  their models. The worker is capped at `mem_limit: 30g`; Ollama runs on the
  host, outside that cap.
* Stage 7 degrades instead of failing when the LLM is down only if
  `AI_LLM__SKIP_ON_UNAVAILABLE=true`; the transcript is always preserved.
* Everything is CPU-testable except the model calls: the pure helpers in each
  stage (overlap maths, clip planning, matching, merge, chunking) are covered
  by the default test suite.

# Architecture and model inventory (12-core CPU / 32 GB)

This document says which models the pipeline uses and how one recording moves
through it. It describes the code in this repository as it runs on the CPU stack
(`docker-compose.cpu.yml`): 12 cores, 32 GB RAM, ONNX Runtime, one model in RAM
at a time.

For the measured history and the reason for each tuning value, see
`RUN_LOG.md`. For how to start the stack, see `README.md`.

## 1. Models in use

| Stage | Purpose | Model | Runtime |
|-------|---------|-------|---------|
| 1. Ingest | Decode, level, normalise, resample | No model. FFmpeg `dynaudnorm` + EBU R128 `loudnorm` | CPU |
| 2. Denoise | Remove room noise, hum, echo | **MossFormer2_SE_48K** (`alibabasglab/MossFormer2_SE_48K`) | ONNX Runtime INT8 |
| 3. Diarize | Speech regions | Silero VAD 5.1 | CPU (torch) |
| 3. Diarize | Who spoke when, overlaps | **pyannote/speaker-diarization-community-1** | pyannote.audio 4.x, CPU, 12 threads |
| 3. Diarize | Voiceprints | **WeSpeaker ResNet34-LM** (`pyannote/wespeaker-voxceleb-resnet34-LM`) | ONNX Runtime FP32 |
| 4. Separate | Split overlapping speech | **TIGER-speech** (`JusperLee/TIGER-speech`, <1M params) | ONNX Runtime |
| 4. Separate | Re-identify the split streams | WeSpeaker ResNet34-LM (same artifact as Stage 3) | ONNX Runtime FP32 |
| 5. Assemble | Build one WAV per speaker | No model. numpy overlay | CPU |
| 6. Transcribe | Speech to text (default provider) | **whisper-large-v3-urdu** (`kingabzpro/whisper-large-v3-urdu`) | CTranslate2 INT8 or ONNX |
| 6. Transcribe | Optional audio-LLM provider, readable Roman Urdu direct from audio | **gemma4:e4b** (`gemma4:e4b`, 7.5B, Q4_K_M, audio capability) | Host Ollama `/v1/chat/completions` (`input_audio`) |
| 6. Transcribe | Rescue of flagged segments (Whisper path only) | **faster-whisper-large-v3** (`Systran/faster-whisper-large-v3`) | CTranslate2 INT8 |
| 7. Post-process | Romanise text, write minutes | **qwen2.5:32b** (`qwen2.5:32b`, Q4_K_M, 19 GB) on Ollama | Host Ollama `/api/chat`, CPU |
| 7. Post-process | Romanise text without a model | `src/utils/romanise.py` rule transliterator | CPU |

The rule transliterator is not a model. It is a letter table plus a lexicon of
about 200 frequent Urdu words. It always runs first, so the transcript has Latin
text even when the LLM is unreachable.

Demucs, DeepFilterNet3, ECAPA-TDNN and SepFormer are **not** in the meeting
path. Demucs remains behind `AI_DENOISE__ENABLE_DEMUCS=false` for the
movie/music-bed case; the other three are legacy code paths that the CPU compose
file never selects.

### Weights on disk

`D:/models` on the host, `/app/models` in the container (read-only at
inference). Nothing downloads at run time when `HF_HUB_OFFLINE=1` and
`AI_ASR__LOCAL_FILES_ONLY=true`.

```
models/denoise/MossFormer2_SE_48K/last_best_checkpoint.pt
models/diarize/pyannote-community-1/{config.yaml,segmentation,embedding,plda}
models/embeddings/wespeaker-resnet34/{config.yaml,pytorch_model.bin}
models/separate/TIGER-speech/{config.json,model.safetensors}
models/asr/whisper-large-v3-urdu/            (safetensors + tokenizer)
models/asr/faster-whisper-large-v3/          (CT2 model.bin + tokenizer.json)
models/onnx/                                 (exported CPU artifacts, see below)
```

Ollama keeps its own store outside the project folders: `D:\ollama-models`
("Ollama Models" in the Windows environment). The server must be started with
that folder: `OLLAMA_MODELS="D:/ollama-models" ollama serve`. The Ollama
desktop app starts with the default folder and shows an empty model list, so
check `/api/tags` before a job. Models in the store on 2026-12-15:

```
gemma4:e4b       5.5 GB / 6.6 GB listed   audio model (Stage 6 audio_llm)
qwen2.5:32b     19 GB                    Stage 7 romanise + minutes
qwen2.5-coder:14b                        older Stage 7 try (poor prose, not used)
lfm3-audio:2b    1.7 GB                  tried, unusable on Urdu
```

### Exported CPU artifacts

`scripts/export_models_onnx.py` writes these under `<models_root>/onnx`:

| Artifact | Input | Output | Quantization |
|----------|-------|--------|--------------|
| `mossformer2_se_48k.onnx` | `fbanks` `[1,T,180]` float32 | `mask` `[1,T,961]` float32 | FP32: dynamic INT8 drifts (cosine 0.55), so the exporter keeps FP32 and only writes an `.int8.onnx` file when it passes the 0.99 cosine check |
| `wespeaker_resnet34.onnx` | `features` `[1,T,80]` Kaldi fbank | `embedding` `[1,256]` | FP32: dynamic INT8 emits `ConvInteger`, which ORT's CPU provider cannot run. `pyannote`'s own fbank uses `torch.vmap`, which does not trace, so the stage computes the fbank and the graph starts at the resnet |
| `tiger_speech.onnx` | `spec` `[1,2,321,400]` complex spectrum, 4 s block | `estimates` `[1,2,2,321,400]` per-source complex masks | FP32. ONNX cannot export `aten::stft`/`aten::istft`, so the stage does STFT and iSTFT with `stft_centered`/`istft_centered` and feeds 400-frame blocks that crossfade |
| `pyannote_community1_seg.onnx` | `waveform` `[1,1,samples]` | powerset scores | FP32, optional |
| `whisper_urdu_encoder.int8.onnx` | `input_features` `[1,80,3000]` | encoder states | dynamic INT8 |
| `whisper_urdu_decoder_merged.int8.onnx` | decoder inputs | logits | dynamic INT8 |
| `faster-whisper-large-v3-urdu-int8/` | — | CTranslate2 model | INT8 |
| `qwen3-32b-int4-cpu/` | — | ort-genai model | INT4 |

The script is idempotent (`--force` to redo), verifies every artifact by loading
it through `create_cpu_session` (CPU provider, 12 intra-op threads), and exits
`2` when a model was skipped. A skipped model is not a success.

**pyannote segmentation fallback.** The community-1 segmentation checkpoint has
no standalone graph. If it does not trace cleanly, Stage 3 runs pyannote.audio
4.x on the CPU for segmentation (`torch.set_num_threads(12)`) and still uses the
ONNX WeSpeaker model for embeddings. The stage records which path it took.

## 2. Threads and memory

### Threads

`AI_CPU_THREADS=12` is the master switch. `src/runtime/ort_session.py` applies
it to every ONNX session:

```python
intra_op_num_threads = 12      # all cores on one operator stream
inter_op_num_threads = 1
execution_mode = ORT_SEQUENTIAL
graph_optimization_level = ORT_ENABLE_ALL
enable_mem_reuse = True
enable_cpu_mem_arena = True
providers = ["CPUExecutionProvider"]
```

`OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` are set to 12 in
the image and the compose file, so NumPy, FFmpeg and the PyTorch fallback ops do
not spawn a second pool. Celery runs `--concurrency=1 --max-tasks-per-child=1`:
one job, one process, no two models competing for the same cores.

### One model in RAM

`src/pipeline/vram.py` is the lease. Every stage runs inside
`vram.lease(stage, models)`; every model is registered when loaded. On lease end
the manager drops the reference, runs `gc.collect()`, empties the CUDA cache (GPU
profile) and calls `malloc_trim(0)` on Linux. A lease that ends with a model
still registered raises `VRAMError` instead of leaking into the next stage.

Stages 2-6 therefore release 100% of their audio models before Stage 7 starts.
The stage report carries `rss_mb` after release, so the budget is auditable per
job.

| Phase | Resident models | Approx. RAM |
|-------|-----------------|-------------|
| Stage 1 | none | < 1 GB |
| Stage 2 | MossFormer2_SE_48K INT8 | ~1-2 GB |
| Stage 3 | pyannote community-1 (then unloaded), WeSpeaker FP32 | ~2-3 GB |
| Stage 4 | TIGER (then unloaded), WeSpeaker FP32 | < 1 GB |
| Stage 5 | none | < 1 GB |
| Stage 6 | one Whisper large-v3 INT8 at a time, OR host gemma4:e4b (outside container, ~6 GB) | ~2-3 GB in container |
| Stage 7 | qwen2.5:32b Q4_K_M on host Ollama | ~19-22 GB on host |

The Stage 7 figure is why the lease exists: a 32B model at 4-bit fits in 32 GB
only when nothing else is resident. The numbers above are size estimates from
the checkpoints, not measurements of this stack; the measured run in section 7
is from the previous model set.

## 3. Services

```
            upload / link                       queue                worker
  browser ───────────────► FastAPI (api) ──────────────► Redis ──────────────► Celery (worker)
                              │                                              │
                              │ job rows                                     │ runs the 7 stages
                              ▼                                              ▼
                          Postgres                                    data/jobs/<job_id>/
                                                                       (JSON artifacts + WAV)
```

| Service | Image | Role |
|---------|-------|------|
| `api` | `audio-intelligence:cpu` | Upload, link import, job list, job detail, artifact download, static dashboard at `/` |
| `worker` | `audio-intelligence:cpu` | Celery worker, queue `gpu`, `--concurrency=1`, `--max-tasks-per-child=1`, `cpus: "12"`, `mem_limit: 30g` |
| `redis` | `redis:7.4-alpine` | Broker and result backend |
| `postgres` | `postgres:16.4-alpine` | Job rows: status, stage, progress, artifact paths, stage reports |

Ollama runs on the host, outside the 30 GB container limit, and is reached at
`http://host.docker.internal:11434`.

## 4. Request flow

1. `POST /api/v1/jobs` (multipart `file`) or `POST /api/v1/jobs/from-url`
   (`url`, optional `filename`, `access_token`).
2. The API checks the suffix, streams the body to `data/uploads/<job_id>.<ext>`
   with a size limit, and writes a `JobRecord` row.
3. The API dispatches `src.workers.tasks.run_pipeline_job` to Redis. A broker
   failure marks the row `failed` and returns 503.
4. The worker calls `run_job()` with a progress callback. The callback writes
   `current_stage` and `progress` to Postgres after each stage.
5. `run_pipeline()` runs the seven stages in order. Each stage writes one JSON
   artifact.
6. On success the worker writes the artifact map and the stage reports to
   Postgres. The dashboard and the API read them from there and from
   `data/jobs/<job_id>/`.

The link import is an import, not a live recorder. It fetches a Zoom cloud
recording or a Drive file that already exists.

## 5. Stage graph

```
ingest.json ──► denoise.json ──► diarization.json ──► separation.json ──► tracks.json
                                          │                                  │
                                          └──────────────┬───────────────────┘
                                                         ▼
                                              raw_transcript.json
                                                         │
                                                         ▼
                                          dialogue.json + mom.json
```

A stage is skipped when its artifact already exists and `AI_RESUME_JOBS=true`,
so a crashed job restarts at the first missing artifact.

| # | Stage | Models | Reads | Writes |
|---|-------|--------|-------|--------|
| 1 | `ingest` | none | source file | `ingest.json`, `work/normalized.wav` (48 kHz) |
| 2 | `denoise` | MossFormer2_SE_48K ONNX | `ingest.json` | `denoise.json`, `work/enhanced_48k.wav`, `work/denoised.wav` (16 kHz) |
| 3 | `diarize` | Silero VAD, pyannote community-1, WeSpeaker ONNX | `denoise.json` | `diarization.json` |
| 4 | `separate` | TIGER ONNX, WeSpeaker ONNX | `diarization.json`, `denoise.json` | `separation.json`, `segments/*.wav` |
| 5 | `assemble` | none | `separation.json`, `diarization.json` | `tracks.json`, `tracks/SPK_XX.wav` |
| 6 | `transcribe` | whisper-large-v3-urdu + rescue, OR gemma4:e4b (`AI_ASR__PROVIDER=audio_llm`) | `tracks.json`, `diarization.json` | `raw_transcript.json` |
| 7 | `llm_postprocess` | qwen2.5:32b on Ollama, or rule transliterator | `raw_transcript.json` | `dialogue.json`, `mom.json` |

## 6. Stage detail

### Stage 1 — Ingest (`src/stages/ingest.py`)

Any container in, one asset out: **48 kHz, mono, 16-bit PCM WAV**, gently
levelled then normalised.

* `dynaudnorm=f=150:g=15:p=0.9:m=10` runs **before** `loudnorm`. Far-field
  speakers across a meeting table are 10-15 dB quieter than the laptop that
  joins the Meet call; leveling lifts them before one programme level is set.
* `loudnorm` targets -16 LUFS with a -1.5 dBTP ceiling. Two-pass when the
  measurement parses, one-pass otherwise.
* 48 kHz is deliberate: Stage 2 needs full-band input. Stage 2 resamples to
  16 kHz for every later model.

### Stage 2 — Denoise (`src/stages/denoise.py`)

One model, one pass, vectorised:

1. Read the 48 kHz asset.
2. Chop it into 4.0 s windows with 0.25 s overlap (192,000 samples).
3. Per window: Kaldi 60-bin fbank + delta + delta-delta → `fbanks [1,T,180]`;
   ONNX mask inference → `mask [1,T,961]`; apply the mask to the window's own
   STFT (`win_len=1920, win_inc=384, fft_len=1920`); iSTFT.
4. Overlap-add the windows with linear crossfades.
5. Resample to 16 kHz mono PCM16 → `work/denoised.wav`.

A failed window keeps its original audio and adds a warning; the file is never
lost. A missing ONNX artifact is a `StageDependencyError` that names the export
command. With `AI_ALLOW_DEGRADED_STAGES=true` the stage degrades to the
normalised audio, still resampled to 16 kHz.

### Stage 3 — Diarization (`src/stages/diarize.py`)

1. **Silero VAD** gives the speech regions. Turns are trimmed to these regions,
   and a VAD gap inside a turn splits it.
2. **pyannote community-1** runs from the local directory
   (`Pipeline.from_pretrained(<dir>)`, no token, no hub call) with
   `torch.set_num_threads(12)`. It returns two annotations:
   `speaker_diarization` (may overlap) and `exclusive_speaker_diarization` (one
   speaker per second). Both are stored; the exclusive view is what Stage 6 can
   use to align a word to one speaker.
3. The pyannote model is **unloaded** before embeddings load.
4. **WeSpeaker ResNet34-LM on ONNX** builds voiceprints from the longest clean,
   non-overlapping turns per speaker (up to 12 segments, 45 s total). Log-mel
   80 bins, 25 ms frame, 10 ms shift, hamming. A low centroid cohesion is
   reported, because it means two voices were merged into one label.
5. **Overlap windows** are computed from the turn table, minimum 0.25 s.

`vad_ecapa` (Silero + ECAPA windows + clustering) remains as a single-stream
fallback for hosts without the pyannote weights. It cannot detect overlaps and
is not selected by the CPU compose file.

### Stage 4 — Selective separation (`src/stages/separate.py`)

Only overlap windows touch the separator. All other audio is sliced straight
from the cleaned WAV, so clean speech is never degraded and no global speaker
permutation can appear.

1. Plan clean clips: each speaker's turns minus the overlap windows, merged
   across gaps up to 0.4 s.
2. For each overlap window, cut crops (0.4-12 s, 0.15 s context pad) and run
   **TIGER-speech** on ONNX Runtime. Streams shorter than 0.25 s are dropped.
3. Unload TIGER, then load **WeSpeaker ONNX** and match each stream to the
   speakers active in that window. The match is one-to-one (Hungarian) on cosine
   score. A stream below 0.55 is still attributed to its best speaker, because
   the audio is real, but it is counted in `unmatched_streams`.
4. If separation fails for a window, the window audio is kept under the
   dominant speaker and the stage warns. It never loses audio.

### Stage 5 — Assemble (`src/stages/assemble.py`)

Each clip is summed onto a silent canvas the length of the meeting, at its
absolute start time. One WAV per speaker results. The canvas is dropped and the
heap trimmed after every track, because it is the largest object this stage
holds. There is no model here.

### Stage 6 — ASR (`src/stages/transcribe.py`)

Two providers, chosen by `AI_ASR__PROVIDER`:

* `whisper` (default in `config/settings.py`) — faster-whisper / CTranslate2
  INT8, `cpu_threads=12`, `num_workers=1`, with the ONNX runtime as an
  experimental alternative (`AI_ASR__RUNTIME=onnx`).
* `audio_llm` (set in the live `.env`) — each speaker's merged turn windows go
  to a local audio model through Ollama. Code: `src/runtime/audio_llm.py` and
  `TranscribeStage._audio_llm_transcript`. No word times and no confidence
  score; the diarized range is the timestamp. Live values: `gemma4:e4b`,
  mode `chat` (`/v1/chat/completions` with `input_audio` and a Roman-Urdu
  prompt), language hint `ur`, `audio_llm_merge_gap_s=6.0`,
  `audio_llm_max_clip_s=30.0` (Gemma 4 audio input limit), timeout 600 s.
  The other route, `transcriptions` (`/v1/audio/transcriptions`), returns
  native Urdu script.

The Whisper provider:

Decoding rules:

* **Primary model** `whisper-large-v3-urdu`, **rescue model**
  `faster-whisper-large-v3`.
* **Language per turn block.** One pinned language for every turn produced
  26/26 flagged segments. Language is auto-detected per speaker track over
  several speech windows and constrained to `{"ur", "hi", "en"}`
  (`AI_ASR__LANGUAGE=""`, `AI_ASR__LANGUAGE_CANDIDATES`). "hi" is needed for
  the Punjabi/Hinglish parts of the clip; an out-of-scope language cannot win.
  A set `AI_ASR__LANGUAGE` pins every meeting.
* **Turn ranges only.** A speaker track is mostly silence, so only that
  speaker's padded turn ranges are decoded. The ranges are spliced into one
  short signal (`condense`) and every returned time is mapped back onto the
  meeting timeline (`shift_segments`).
* **Anti-loop guards.** One temperature attempt (`temperature=0.0`),
  `no_repeat_ngram_size=3`, `repetition_penalty=1.05`,
  `compression_ratio_threshold=2.4`.
* **Four-signal confidence flag.** A segment is flagged, never dropped, when any
  of these fails: `avg_logprob < -0.60`, `no_speech_prob > 0.60`, mean word
  probability `< 0.50`, or at least half the words below 0.50. A decode in a
  script outside Urdu / Devanagari / Latin is flagged with `reason="script"`.
* **Batched rescue.** After the primary model is **unloaded**, every flagged
  segment is decoded again with the English rescue model. The higher-confidence
  text wins; the original stays in the job log. Metrics: `rescue_attempted`,
  `rescue_kept`.

### Stage 7 — Merge, romanise, minutes (`src/stages/llm_postprocess.py`)

1. **Merge (deterministic Python).** All per-track segments go into one
   chronological list with turn ids `T0001…`. Turns that share audio are marked
   `simultaneous`. The LLM never decides who spoke when.
2. **Rule romanisation (no model).** `to_roman()` converts Urdu and Devanagari
   to Latin letters and writes `text_roman` with `text_roman_source="rule"`.
   This happens before any network call.
3. **`dialogue.json` is saved** before the LLM call. An LLM failure still leaves
   a valid transcript.
4. **LLM pass 1 — romanisation.** `ROMANISATION_SYSTEM` repairs context and
   writes Roman Urdu, keeping English business terms and every number.
5. **LLM pass 2 — minutes.** `MINUTES_SYSTEM` returns a `MinutesOfMeeting`.
   Long meetings are map-reduced: one digest per chunk, then one minutes call
   over the digests. Thinking is off (`AI_LLM__MINUTES_THINK=false`).
6. **Language of the minutes follows the dialogue.** `AI_LLM__OUTPUT_LANGUAGE=auto`
   calls `src/utils/language.py` (no model): Urdu script -> `ur`, Latin with
   Roman-Urdu function words -> `roman_ur`, else `en`. Urdu talk gives Roman
   Urdu minutes. `ur` is reachable only by explicit override.
7. **Degraded path.** If the server is unreachable and
   `AI_LLM__SKIP_ON_UNAVAILABLE=true`, the stage keeps the rule-romanised
   `dialogue.json` and writes a `mom.json` that says no summary was generated.

Backends, selected by `AI_LLM__BACKEND`:

* `ollama` (live) — `http://host.docker.internal:11434`, model `qwen2.5:32b`
  (Q4_K_M GGUF, 19 GB), `num_thread=12`, `num_ctx=8192`. Measured on CPU:
  0.75 tok/s, 352 s model load when cold (RUN_LOG D32).
* `ort_genai` — in-process `onnxruntime_genai.Model` on an INT4 CPU folder,
  12 threads. No server and no GGUF.

The HTTP read timeout is **1800 s** (`AI_LLM__TIMEOUT_SECONDS`). At 0.75-1.7
 tok/s on 12 cores a shorter timeout reports `llm_used=0` while the model is
still generating.

## 7. Measured runs (current stack)

The clip is `data/uploads/cd6d5e0cab5546ec92477df3a465cc32.ogg`, 157.6 s, two
speakers, Urdu/Punjabi/Hinglish talk with a music bed. Both jobs ran on the
12-core CPU stack.

| Job | Stage 6 provider | Transcribe | Stage 7 |
|-----|------------------|------------|---------|
| `2695580da997410088a6e3f98c5ae5ca` | whisper-large-v3 (auto language -> `hi`, Devanagari out) | succeeded, 18 segments | Roman Urdu, qwen2.5:32b: 174 tokens, 0.75 tok/s, 762.8 s (cold load 352 s) |
| `cd6d5e0cab5546ec92477df3a465cc32` | `audio_llm` gemma4:e4b, chat, ur | succeeded, 15 clips, 173.4 s audio, 130.9 s, rtf 1.34 | Roman Urdu, qwen2.5:32b: 973 tokens, 0.79 tok/s, 1233.4 s |
| `baf59974ce0a4732b2e6d1fa01dce9fd` | `audio_llm` gemma4:e4b, chat, ur | succeeded, 15 clips, 173.4 s audio, 195.1 s, rtf 0.89 | started after the transcript |

Whisper output is native Devanagari (`hi`) for this clip; Stage 7 romanises it.
Gemma 4 E4B returns Roman Urdu directly, but several turns are garbled. The
side-by-side comparison is in `RUN_LOG.md` D35.

## 8. Known limits

* **Export is a separate step.** Stages 2 and 4 need their ONNX artifacts. Until
  they exist, those stages fail with the export command in the error (or degrade
  when `AI_ALLOW_DEGRADED_STAGES=true`).
* **pyannote segmentation may stay on PyTorch.** The community-1 segmentation
  graph is optional; the stage falls back to pyannote.audio 4.x on the CPU.
* **ONNX ASR is experimental.** No word timestamps and no log-probabilities, so
  the confidence flag is weaker than on the CTranslate2 path.
* **Audio-LLM provider is rough on fast Urdu/Punjabi speech.** `gemma4:e4b`
  returns readable Roman Urdu directly, but several turns are garbled. It has
  no word timestamps, no confidence score, and a 30 s clip limit. Whisper
  large-v3 is more accurate but writes native script; Stage 7 romanises it.
* **Stage 7 is slow on CPU.** `qwen2.5:32b` runs 0.75 tok/s with ~6-20 min per
  job. Cold model load from `D:` alone was 352 s.
* **Rule romanisation is approximate.** Urdu writes no short vowels, so rare
  words come out as consonant skeletons. A connected LLM removes this limit.
* **The minutes need a model server.** Without one, the artifact says no minutes
  were generated. It does not invent a summary.
* **No live meeting capture.** Meet and Zoom arrive as a link to a finished
  recording.
* **Fallback minutes title.** It reads `Meeting SPK_01`, built from the first
  track path. This is cosmetic and not fixed.

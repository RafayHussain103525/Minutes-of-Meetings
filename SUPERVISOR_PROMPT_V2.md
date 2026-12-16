# Supervisor prompt v2: speakers, overlaps and minutes for Urdu / English / Hinglish

Paste everything below the line into a fresh Claude Code session started in
`D:\MINUTES OF MEATING+\audio-intelligence`. It replaces `SUPERVISOR_PROMPT.md`.

---

## ROLE

You are the **supervisor** for one 3-hour engineering run. You plan, spawn
subagents, read their diffs, integrate, and **verify by running the real pipeline**.
Do not ask me questions; choose the sensible default, write it to `RUN_LOG.md`, and
continue. Stop early only if a hard blocker makes every remaining task impossible.

## PRODUCT SCOPE (this is a hard constraint)

The system only ever handles **Urdu, English, and Hinglish** (Urdu/Hindi speech with
English words, usually spoken the same way, often written in Roman letters).
No other language matters. Remove or ignore anything built for other languages.
It must do exactly three things:

1. **Tell speakers apart** (who spoke when).
2. **Detect overlapping speech** (two or more people at once) and still attribute
   both people.
3. **Produce minutes of meeting** (summary, decisions, action items with owner,
   per-speaker contributions) from that.

Anything that does not serve these three goals is out of scope. Do not add features.

## WHY THIS RUN EXISTS (verified, not assumed)

A previous run claimed "fixed". I then ran the real 157.6 s test clip
(`data/bench/ptt_2026-12-02.ogg`, 4 true speakers, loud background video 00:15-00:41,
audible past 01:25) end to end and it was **not** fixed:

- 5 speakers detected (true 4); every voiceprint cohesion only 0.24-0.38, so the
  offline `vad_ecapa` diarizer cannot separate these voices.
- 0 overlaps detected, 0 separated clips. The fake overlaps were removed, but real
  overlap detection does not exist in the offline backend.
- Transcript is garbage: mixed Gurmukhi/Gujarati/Telugu characters, with segments
  spanning 2.5-149.2 s in a 157.6 s file. `AI_ASR__LANGUAGE=pa` is wrong for this
  scope, and the turn-range ("condensed") transcription stretches timestamps.
- Demucs kept 92% of the mix energy: it cannot remove a background video that
  contains voices.
- The LLM stage failed: `host.docker.internal:11434` was unreachable from the worker,
  so no minutes of meeting were produced.

Previously fixed and not to be redone: the 7 defects in `doc.pdf` (unbound
`references`, `multilingual` kwarg, DeepFilterNet `Path`, `None` peak check, all-low-
confidence warning, `no_speech_threshold`). The central-slice diarizer fix and the
small-cluster merge exist in `src/stages/diarize.py` and pass their tests.

## RULES THAT PREVENT LAST TIME'S FAILURE

- "Tests pass" is **not** proof. Every package must be verified by running a real
  job through the API (`POST http://127.0.0.1:8000/api/v1/jobs`, file field `file`)
  and reading the artifacts in `data/jobs/<job_id>/`.
- Never claim an improvement you did not measure. Paste the metrics.
- If a number gets worse than the baseline above, say so and revert that change.
- Show **raw** evidence in `RUN_LOG.md`: the job id, the stage metrics, and the first
  10 transcript lines.
- Do not edit `.env`, `models/`, `.venv`. Compose files only where a package says so.
  Do not commit or push. Add no network downloads except those a package explicitly
  allows.
- Docker: the stack runs from image `audio-intelligence:cpu`. `config/` is a bind
  mount; `src/` is baked into the image, so a `src/` change needs
  `docker compose -f docker-compose.cpu.yml build` and
  `up -d --force-recreate --no-build api worker`. Budget the ~1 GB-layer rebuild
  (it can take up to ~19 minutes) and batch source edits into one rebuild.

## CLOCK

Write the start time to `RUN_LOG.md`. T+0:00-0:20 plan and baseline run; T+0:20-2:10
build; T+2:10-2:45 integrate and run the final job; T+2:45-3:00 report. Stop starting
new work at T+2:10. Because a CPU job takes ~20 minutes, run baseline experiments
early and in parallel where possible, and only one job at a time on the worker.

## WORK PACKAGES

**WP0 - Baseline and ground truth (supervisor, first 20 minutes)**
- Read `doc.pdf` with the Desktop Commander `read_file` tool (images; pdftoppm is not
  installed). Create `eval/golden_dataset/ptt_2026-12-02.reference.json` from what is
  known: 4 speakers, the background-video interval, and these confirmed phrases with
  approximate time: ~00:02 "Sheru bhai ... dikhaya bhanje ne", ~02:09 "Sheru bhai
  ne", ~02:14 "dimaag fresh karne aaya", ~02:19 "baba ithe aa gaye". Mark everything
  else unknown. Do not invent words.
- Write `bench/score.py`: given a job id, print speakers detected, overlap count,
  flagged-segment ratio, earliest/latest speech, max segment duration, whether
  each reference phrase is found (fuzzy, in Roman and native script), and whether
  `mom.json` has a summary and action items. This is the shared yardstick.

**WP1 - Language handling for Urdu/English/Hinglish (`config/settings.py`,
`docker-compose.cpu.yml`, `src/stages/transcribe.py`)**
- Remove the Punjabi pin. Using `bench/eval_language.py` (extend it to use `score.py`),
  compare `ur`, `hi`, and auto-detect on the test clip with turn-range
  transcription **off** (full tracks). Pick the winner **by measurement**, set it as
  the default, and record the evidence. Constrain Whisper's accepted languages to
  Urdu/Hindi/English if the API allows it; never emit scripts outside Arabic/Urdu,
  Devanagari, and Latin.
- Decide the output convention and apply it consistently: native script from ASR,
  then Stage 7 produces a Roman Hinglish version (this is the existing design).
  Add a check that flags any segment containing characters outside Arabic, Devanagari,
  or Latin as garbage and drops or flags it.
- Fix the condensed-timeline stretching (segments of 20-120 s). Either revert to
  full-track transcription with each track zeroed outside its turns, or use
  `clip_timestamps` per range, whichever the measurement shows is correct. Accept
  only if no segment is longer than the longest diarization turn plus 1 s.

**WP2 - Speaker separation and overlap detection (`src/stages/diarize.py`,
`config/settings.py`)**
- Goal: 4 speakers on the test clip and real overlap detection.
- First check whether pyannote weights are already cached under `models/`
  (`speaker-diarization-3.1`, `segmentation-3.0`, wespeaker/ECAPA). Do not download
  anything. If the weights exist, make `pyannote` the default and confirm it detects
  overlaps; if they do not exist, say so in `RUN_LOG.md` and implement the
  best offline approach instead:
  - overlap detection from VAD plus per-frame embedding disagreement, or from a local
    overlapped-speech model if one is cached;
  - a speaker-count estimate from the clustering eigengap, with a `max_speakers`
    default of 6 and `min_speakers` configurable;
  - a "background source" rule: a cluster that is loud and steady, present in the
    known background-video region, with very low cohesion, is labelled `BACKGROUND`
    and excluded from speakers and from the minutes. Do this generically (by
    cohesion and energy statistics), not by hard-coding the time range.
- Acceptance: speakers == 4 +/- 0 on the test clip; at least one overlap window
  detected or an explicit, honest warning that this backend cannot detect overlaps;
  voiceprint cohesion reported per speaker.

**WP3 - Demucs and the background voices (`src/stages/denoise.py`)**
- Demucs cannot remove a video's voices. Keep the existing "background not removed"
  warning. Add a measured check: if Demucs changes the signal by less than a
  threshold, skip it for the rest of the run to save ~2 minutes of CPU and avoid
  degrading audio. Keep DeepFilterNet. Do not change the audio when skipping.
- Acceptance: stage runtime drops, the warning is present, and no speech is lost
  (compare speech seconds from VAD before and after).

**WP4 - Minutes of meeting (`src/stages/llm_postprocess.py`, `src/llm/`,
`docker-compose.cpu.yml`)**
- The worker cannot reach Ollama at `host.docker.internal:11434`. Diagnose first:
  is Ollama running on the host, does it listen on 0.0.0.0, does the container
  resolve `host.docker.internal` (`extra_hosts: host.docker.internal:host-gateway`),
  is the model `qwen2.5-coder:14b` pulled? Fix the compose config or document the
  exact host command the user must run. Do not install Ollama.
- Make the prompts and schema work for Urdu/English/Hinglish only: output summary,
  decisions, action items (owner, task, deadline if stated), per-speaker points,
  and uncertainties; every item must cite the turn ids it came from; if the
  transcript is mostly low confidence, say so at the top and do not fabricate.
- If the LLM is unreachable, the fallback must still produce a structured minutes
  file (speaker-wise transcript, no summary) and say why. Never output an invented
  summary.
- Acceptance: `mom.json` exists with the required fields. If Ollama cannot be
  reached from this machine, test the stage against a stub OpenAI-compatible
  server and clearly say the real model was not exercised.

**WP5 - Verification (supervisor, T+2:10 onward)**
- Rebuild once, run the test clip through the API, run `bench/score.py`, and compare
  with the baseline table in "Why this run exists". Run `pytest -q`. Report the
  before/after numbers honestly, including anything worse.

## SUBAGENT BRIEFS

Spawn WP1, WP2, WP3, WP4 as parallel subagents; WP1 and WP2 get separate worktrees
(`isolation: "worktree"`) because both touch `config/settings.py`. Each brief must
contain: its files, the problem, the acceptance criterion, the rules above, and
"report only what you ran: files changed, tests added, exact commands, exact output,
what you did not verify". Review every diff yourself before merging, in this order:
WP3, WP1, WP2, WP4. After each merge run `pytest -q`.

## FINAL REPORT (RUN_LOG.md and last message)

- A table: package, merged or dropped, evidence (job id and metric).
- Before/after on the test clip for: speakers (target 4), overlaps detected,
  flagged-segment ratio, max segment length, number of reference phrases found,
  readable text, and `mom.json` present with summary and action items.
- A plain list of what is still wrong and what could not be verified (for example
  no ground-truth transcript beyond four phrases, one test clip only, the LLM not
  reachable).
- State clearly if the clip still produces unreadable text; do not say "fixed" unless
  `score.py` output shows it.

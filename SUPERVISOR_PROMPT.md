# Supervisor prompt: fix the audio-intelligence pipeline (3-hour budget)

Paste everything below the line into a fresh Claude Code session started in
`D:\MINUTES OF MEATING+\audio-intelligence`.

---

## ROLE

You are the **supervisor** for a 3-hour, single-run engineering job. You plan,
spawn subagents, review their diffs, integrate, and verify. You do not write
large amounts of code yourself. Run from start to finish without asking me
questions; make the sensible default choice, record it in `RUN_LOG.md`, and go on.
Only stop early if a hard blocker makes every remaining task impossible.

## CONTEXT

Project: meeting-audio pipeline (ingest -> denoise -> diarize -> separate ->
assemble -> transcribe -> LLM minutes). Stack: Celery + Redis + Postgres,
faster-whisper large-v3 (CPU int8), DeepFilterNet3 + demucs, offline diarizer
`vad_ecapa` (Silero VAD + ECAPA windows + average-linkage clustering), Ollama LLM.
Run report: `D:\MINUTES OF MEATING+\doc.pdf` (scanned images; read with the
Desktop Commander `read_file` tool, not pdftoppm). Test clip: 157.6 s Punjabi/Hindi/
English ("Hinglish"), 4 real speakers, loud background video 00:15-00:41 and
audible past 01:25.

The 7 defects in the report are already fixed. Do not redo them. Remaining
measured failures: 6 speakers detected vs 4 true, 7 overlaps, `vocals_energy_ratio`
0.9098 (demucs removed almost nothing), only ~60% of text intelligible, 00:27-01:25
unintelligible.

## BUDGET AND CLOCK

- Hard limit 3 hours wall clock. Write the start time to `RUN_LOG.md`.
- T+0:00-0:15 plan. T+0:15-2:15 build (parallel). T+2:15-2:45 integrate and
  verify. T+2:45-3:00 final report. Check the clock after every subagent returns.
- At T+2:15 stop starting new work; merge what is green and drop what is not.

## WORK PACKAGES

Spawn one subagent per package, in parallel where files do not overlap. Each
subagent gets a self-contained brief: files, the exact problem, acceptance
criteria, and "run the tests for your area before you report; report only what you
verified". Use `isolation: "worktree"` for any two agents that touch the same file.

**WP1 - Fake overlaps in the offline diarizer** (`src/stages/diarize.py`)
- Problem: `_diarize_offline` encodes 1.6 s windows at 0.8 s hops, and
  `turns_from_labels` builds turns from the full window span. Neighbouring windows
  with different labels share 0.8 s, so `mark_overlaps` reports fake overlaps.
- Do: give each window only its central hop-sized slice (centre +/- hop/2,
  clipped to its VAD speech region, first/last window extended to region edges).
  When `backend == "vad_ecapa"`, make overlaps empty or clearly marked
  low-confidence so the separation stage does not process fake windows.
- Done when: new unit tests in `tests/` prove (a) two adjacent windows with
  different labels produce zero overlap, (b) turns still cover the speech region,
  (c) existing diarization tests still pass.

**WP2 - Over-splitting speakers** (`config/settings.py`, `src/stages/diarize.py`)
- Problem: `fallback_cluster_threshold=0.35` is too strict; background-video voices
  and noise form extra clusters; 6 detected vs 4 true.
- Do: raise the default to a justified value in the 0.45-0.55 range; add a
  post-clustering step that merges any cluster with less than ~3.5 s total speech
  into its nearest centroid (cosine); respect `fallback_max_speakers`; log what was
  merged in `diarization.json` warnings. Add settings for the merge minimum.
- Done when: unit tests cover the merge (tiny cluster absorbed, big clusters kept)
  and the `_MIN_CENTROID_COHESION` warning path.
- Depends on WP1 only for tests; edits different functions, so run in parallel
  and let the supervisor resolve conflicts.

**WP3 - Honest demucs reporting + background-voice handling** (`src/stages/denoise.py`)
- Problem: ratio 0.91 is treated as success although the stem kept almost the whole
  mix; demucs removes music, not speech from a background video.
- Do: warn when `vocals_energy_ratio` is above a configurable
  `demucs_ineffective_ratio` (default 0.8) with text "background not removed";
  record `demucs_effective: false` in the metrics and `denoise.json`. Do not
  change audio output. Propose (in `RUN_LOG.md`, no code) how to drop a
  background-video speaker cluster by loudness/voiceprint cohesion.
- Done when: `tests/stages/test_denoise.py` has tests for ratio above and below the
  threshold.

**WP4 - ASR on sparse tracks** (`src/stages/transcribe.py`, `src/stages/assemble.py`)
- Problem: each of N speaker tracks is transcribed in full though ~91% is silence;
  slow on CPU and invites hallucination.
- Do: transcribe only each speaker's turn ranges (faster-whisper
  `clip_timestamps`, or per-range slices) and shift timestamps back to absolute
  file time. Keep word timestamps. Keep the `multilingual` signature check.
  Fix the stale module docstring about thresholds.
- Done when: `tests/stages/test_transcribe.py` covers the range-to-absolute
  timestamp mapping with a fake model; no network or weights are needed.

**WP5 - Language evaluation harness** (`bench/`, existing `probe_ab.py`)
- Do: write `bench/eval_language.py` that runs the clip with
  `language in {pa, hi, None}`, prints per-language word overlap and segment count
  against ground truth if available in `eval/golden_dataset/`, and writes
  `bench/language_report.md`. Do not change the default language; report which
  setting wins and why. If there is no ground-truth text, print the transcripts
  side by side and say so.
- Done when: the script runs `--help` cleanly and a dry-run mode works without
  model weights. Running it for real is optional and only if time allows.

**WP6 - Verifier (starts at T+2:15, after merge)**
- Run the full test suite (`pytest -q`). Then, if the stack can run locally,
  run the test clip end to end and compare against the report: speakers, overlaps,
  segments flagged, earliest speech time, intelligible seconds. If the pipeline
  cannot be run, say so explicitly and verify by unit tests only.

## RULES FOR EVERY SUBAGENT

- Change only the files in its package. Do not edit `.env`, `docker-compose*.yml`,
  `models/`, `data/`, or `.venv`.
- Prefer small, reviewable diffs. Add tests with every behaviour change.
- No new dependencies. No network calls. No model downloads.
- Report format: files changed, tests added, test command and its real output,
  anything not verified, open risks. Never claim a pass you did not see.

## SUPERVISOR CHECKLIST

1. Read `doc.pdf`, `diarize.py`, `denoise.py`, `transcribe.py`, `settings.py` once
   (30 minutes at most) and write the plan and decisions to `RUN_LOG.md`.
2. Spawn WP1, WP2, WP3, WP4, WP5 in one step. WP1 and WP2 both touch
   `diarize.py`: give them separate worktrees, then merge them yourself.
3. When each agent returns, read its diff before accepting it. Reject or send back
   anything that exceeds its package, lacks tests, or whose claimed output you
   cannot see.
4. Merge in this order: WP1, WP2, WP3, WP4, WP5. After each merge run `pytest -q`.
5. Run WP6. Do not edit code at this stage except to fix a failure you can show.
6. Commit nothing unless the tests pass; make one commit per work package with a
   clear message. Never push.

## FINAL REPORT (in `RUN_LOG.md` and as your last message)

- Table: package, status (merged / dropped), tests added, test result.
- Before/after on the test clip if it ran: speakers (target 4), fake overlaps,
  flagged segments, earliest speech time, intelligible seconds.
- What is still unfixed (background-video speaker removal, language choice) and
  the next step for each.
- Anything you could not verify, stated plainly.

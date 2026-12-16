# Supervisor prompt v4: get the LLM working, then fix speakers and overlaps

Paste everything below the line into a fresh session started in
`D:\MINUTES OF MEATING+\audio-intelligence`.

---

## ROLE AND SCOPE

You supervise one engineering run. You may use subagents; you read every diff and
verify by running the real pipeline. Do not ask me questions: choose the sensible
default, write the reason to `RUN_LOG.md`, continue.

The product handles **Urdu, English and Hinglish only** and does three things:
tell speakers apart, detect overlapping speech, produce minutes of meeting.
Nothing else is in scope.

## HARD RULES

1. No `sleep` / `Start-Sleep` / `timeout` waits. Poll with a bounded number of real
   status checks.
2. "Tests pass" is not proof. Verify with a real job
   (`POST http://127.0.0.1:8000/api/v1/jobs`, multipart field `file`) and read the
   artifacts in `data/jobs/<job_id>/`.
3. Never claim an improvement you did not measure. Give job id and numbers. If a
   number gets worse, say so and revert.
4. Do not edit `models/` or `.venv`. No model downloads or `ollama pull`. Do not
   commit or push. Do not change `OLLAMA_HOST` or expose Ollama to the network.
5. In `.env` you may only add or change `OLLAMA_MODEL` (needed for WP1).

## VERIFIED FACTS (checked 2026-12-14; re-check, do not contradict without evidence)

- Ollama **is installed on this host** and listens on `127.0.0.1:11434`. Earlier
  `RUN_LOG.md` entries (D14, D22, "Ollama is not on this host") are wrong.
- The worker **can reach it** at `http://host.docker.internal:11434`
  (`/api/tags` answered from inside the container). No networking change needed.
- Only one model is pulled: `qwen2.5-coder:14b` (9 GB). A chat call to it from
  the worker returned "OK" (47 s of that was model load).
- `docker-compose.cpu.yml` sets `AI_LLM__MODEL: ${OLLAMA_MODEL:-qwen3:32b}` and
  `OLLAMA_MODEL` is not set. The worker therefore asks for `qwen3:32b`, and
  Ollama answers **404 model not found**. This alone blocks the minutes today.
- The `[Errno 101] Network is unreachable` in job
  `d444095f856541d4816611ec622ec6be` is misleading. Any closed port on
  `host.docker.internal` gives that message from the worker, because the name has
  an IPv6 address the container cannot route, and that last error hides the IPv4
  "connection refused". It means **nothing was listening**, most likely because
  Ollama was not running at that time.
- Host RAM is 31.8 GB; Docker has about 15.5 GB. `qwen3:32b` is not a realistic
  choice here.
- Job `6765c43315cd45f8826021ce348e18a1` (157.6 s test clip,
  `data/bench/ptt_2026-12-02.ogg`, 4 true speakers): **2 speakers** (42.8 s and
  33.4 s of speech), 6 overlap windows, voiceprint cohesion **0.17 / 0.13**.
- Job `d444095f856541d4816611ec622ec6be` (59.7 s mp3): readable transcript,
  1 speaker, 0 overlaps, no minutes. The true speaker count of this file is
  unknown; do not assume it.

## WP1 - Make the LLM work (do this first)

- Default the model to `qwen2.5-coder:14b` in `docker-compose.cpu.yml` (and set
  `OLLAMA_MODEL` in `.env` if it overrides). Recreate without rebuilding:
  `docker compose -f docker-compose.cpu.yml up -d --force-recreate --no-build api worker`
- At the start of Stage 7, call `/api/tags` and report precisely which case it is:
  server not running, or model not pulled (name the requested and the available
  models). In the LLM client, do not let the IPv6 error hide the IPv4 error
  (resolve IPv4 first).
- CPU generation may exceed the 900 s timeout with `max_tokens=4096`. Measure
  tokens per second, then size chunks and timeout from that number.
- Unload the model after the stage (`keep_alive: 0`) so it does not hold RAM
  during the next job's ASR.
- Add a way to regenerate minutes for an existing job from `dialogue.json`, so
  LLM work does not need a 20-minute rerun.
- **Done when:** `mom.json` for a real job has `generated_by` naming the model, a
  summary, and decisions/action items that each cite turn ids (empty lists are
  fine if the audio has none). Check every item against the transcript and remove
  anything invented. Note that this is a coding model; report quality honestly.

## WP2 - Speakers (the biggest open defect)

- Cohesion of 0.13-0.17 means segments assigned to the *same* speaker barely
  resemble each other. Suspect the embedding path before tuning any threshold
  (hypothesis, not proven): features fed to the WeSpeaker ONNX graph in
  `src/stages/diarize.py` around line 670 (scaling, mean normalisation, frame
  layout, input axis order), and the clustering input.
- Test it directly: cut two clean clips from one speaker and one from another.
  Same-speaker cosine must be clearly higher than cross-speaker cosine. Compare
  the WeSpeaker ONNX path with the cached ECAPA model in `models/ecapa`.
- Only after embeddings are sane, tune the speaker count.
- **Done when:** the same/different test passes with numbers shown, and the test
  clip gives 4 speakers. If it does not, report the number you got and why.

## WP3 - Overlaps

- After WP2, check each overlap window on the test clip: do both speakers appear
  in `dialogue.json` for that time? Mark overlapping turns so the minutes
  attribute both. Report windows found, windows with both speakers transcribed,
  and windows where separation failed. Do not claim accuracy: there is no overlap
  ground truth.

## FINAL REPORT (RUN_LOG.md and last message)

- Correct the wrong "Ollama is not on this host" entries.
- Table per work package: done or not, job id, before and after numbers.
- What is still wrong and what you could not verify. There is one test clip and
  only four known phrases, so no word-error rate can be computed.

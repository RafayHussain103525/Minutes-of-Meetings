# RUN_LOG — pipeline repair, 3-hour supervised run

## Clock

| mark | UTC time |
| --- | --- |
| T+0:00 start | 2026-12-08T07:02:52Z |
| hard stop | 2026-12-08T10:02:52Z |

## Plan

| window | phase |
| --- | --- |
| T+0:00–0:15 | read `diarize.py`, `denoise.py`, `transcribe.py`, `assemble.py`, `settings.py`, tests; write plan |
| T+0:15–2:15 | WP1–WP5 |
| T+2:15–2:45 | integration: full `pytest -q`, end-to-end run if the clock allows |
| T+2:45–3:00 | final report |

## Decisions (made without asking, per brief)

**D1 — No git worktrees, no per-package commits.** `git rev-parse --show-toplevel`
reports `D:/`, not `audio-intelligence/`, and that repository has **zero commits**
while `D:` holds ~2 TB of untracked user files (including `$RECYCLE.BIN`,
`WindowsApps`, `System Volume Information`, which git cannot even read). Creating
worktrees or staging files there would touch the user's whole drive. So: no
worktrees, no `git add`, no commits. Verification is `pytest` output pasted into
this log. Recorded here rather than pushed anywhere.

**D2 — Packages run sequentially in one context, not as parallel subagents.**
WP1 and WP2 both edit `src/stages/diarize.py`; the brief's own answer to that is
worktrees, which D1 forbids. Serialising them is the cheaper correct choice:
WP1 adds pure helpers, WP2 adds a second pure helper plus config, and the single
integration point (`_diarize_offline`) is edited once. No file is written twice.

**D3 — `doc.pdf` was not re-read.** The seven defects in it are already fixed
and the brief supplies the measured failures directly (6 vs 4 speakers, 7
overlaps, ratio 0.9098, ~60% intelligible, 00:27–01:25 lost). Re-OCR of a 3.5 MB
scanned report would cost most of the planning budget for no new decision.

**D4 — WP1 implements the central slice as the midpoint between neighbouring
window centres, not literally `centre ± hop/2`.** For a uniform hop the two are
identical. At the tail of a speech region `window_spans()` emits a *short* final
window, so `centre ± hop/2` would overlap the previous window by up to 0.7 s and
recreate the very defect being fixed. Midpoints tile the region exactly, which
is what "only its central hop-sized slice" is for.

**D5 — WP4 first used `clip_timestamps`; the measurement killed that approach.**
`clip_timestamps` is present in the installed 1.0.3 and does report absolute
file time, but faster-whisper pads *every* decode start to a full 30 s encoder
window and re-runs the alignment pass per segment. 42 short turn ranges cost
more than the 36 packed windows of the old whole-track decode: the measured ASR
stage passed 43 minutes against a 14.7 minute baseline (job `4ae5785d`, `ur`)
and had still not finished. So WP4 was re-implemented as the brief's second
alternative: splice the speaker's speech into one short signal (`condense()`),
decode once, then map every segment and word back with `shift_segments()`.
`clip_timestamps_value()` was removed rather than left as dead code.

**D6 — demucs audio output is untouched (WP3 is reporting only), as instructed.**
The proposal for actually dropping the background-video speaker is written up
below, not coded.

## Change log

### WP1 — fake overlaps in the offline diarizer (`merged`)
`src/stages/diarize.py`

* New pure helper `central_slices(spans, regions, hop_s)`: each 1.6 s analysis
  window keeps only the slice it is evidence for. Slices tile the VAD region
  exactly (cut = midpoint of neighbouring centres, first slice starts at the
  region start, last ends at the region end), so coverage survives and no two
  slices share a second. Encoding still uses the full window.
* `_diarize_offline` now builds turns from the central slices, not the raw
  window spans.
* `execute` warns explicitly when `backend == "vad_ecapa"` still reports
  overlap windows, instead of passing them to Stage 4 as if they were real.
* Tests: `test_adjacent_windows_with_different_labels_produce_no_overlap`,
  `test_central_slices_cover_the_speech_region_exactly`,
  `test_central_slices_keep_short_interjection_whole`,
  `test_central_slices_reject_bad_hop`.

### WP2 — over-splitting speakers (`merged`)
`config/settings.py`, `src/stages/diarize.py`

* `fallback_cluster_threshold` 0.35 → **0.50** cosine distance (~0.50 cosine
  similarity), justified in the settings comment: 0.35 split one voice into
  several clusters because background-video voices and noise sit between the
  real centroids.
* New setting `fallback_merge_min_speech_s = 3.5`.
* New pure helpers `cluster_centroids()` and `merge_small_clusters()`: any
  cluster with under 3.5 s of total speech is absorbed into the cluster with the
  highest centroid cosine, repeatedly, never collapsing the last cluster. Every
  absorption is logged as a warning and counted in `diarization.json`
  (`offline_clusters`, `offline_clusters_after_merge`, `offline_clusters_merged`).
* `fallback_max_speakers` still caps the agglomerative cut.
* `low_cohesion_voiceprints()` extracted so the `_MIN_CENTROID_COHESION` warning
  path is testable; `execute` uses it.
* Tests: `test_merge_small_clusters_absorbs_the_tiny_cluster`,
  `test_merge_small_clusters_keeps_supported_clusters`,
  `test_merge_small_clusters_never_collapses_the_last_cluster`,
  `test_low_cohesion_voiceprints_flags_only_incoherent_voices`.

### WP3 — honest demucs reporting (`merged`, audio output untouched)
`config/settings.py`, `src/stages/denoise.py`, `src/schemas/media.py`

* New setting `demucs_ineffective_ratio = 0.8`.
* `_strip_media` warns "demucs kept 91% of the mix energy (above 80%): background
  not removed; background voices will be treated as additional speakers" and sets
  `demucs_ineffective` in the stage metrics.
* `DenoiseResult.demucs_effective: bool | None` is recorded in `denoise.json`;
  the stage metric is `demucs_effective`. No audio sample was changed.
* Tests: `test_demucs_that_removed_nothing_is_reported_as_ineffective`,
  `test_demucs_that_stripped_the_bed_is_reported_as_effective`,
  `test_ineffective_ratio_default_sits_above_a_working_separation`.

### WP4 — ASR on sparse tracks (`merged`, implementation revised once)
`config/settings.py`, `src/stages/transcribe.py`

* New settings `use_turn_ranges=True`, `range_pad_s=0.15`, `min_range_s=0.2`,
  `range_merge_gap_s=2.0` (short pauses are bridged so nearby turns share one
  decode; kept small because clip-based decoding skips Whisper's own VAD).
* `speaker_ranges()` maps the speaker's diarized turns to padded, merged,
  file-clipped ranges in absolute time.
* `condense()` splices those ranges into one short WAV; `to_absolute()` and
  `shift_segments()` map segments **and words** back to absolute file time.
* `transcribe_track()` isolated and deliberately does not shift anything itself,
  so the offset is applied exactly once.
* Module docstring corrected — the old one claimed the thresholds "stay at their
  defaults", while the pipeline configures both explicitly.
* Tests: `test_speaker_ranges_pad_merge_and_clip_to_the_file`,
  `test_speaker_ranges_pack_nearby_turns_into_one_decode_window`,
  `test_speaker_ranges_leave_other_speakers_out`,
  `test_condense_splices_only_the_requested_ranges`,
  `test_to_absolute_maps_each_chunk_back_to_file_time`,
  `test_shift_segments_rewrites_segments_and_words`,
  `test_accepts_parameter_sees_explicit_and_var_keyword_parameters`,
  `test_transcribe_track_reports_the_clock_of_the_audio_it_was_given`.
* The first implementation (`clip_timestamps`) was **measured slow** and
  replaced; see D5. Numbers are in the final report.

### WP5 — language evaluation harness (`merged`)
`bench/eval_language.py` (new)

* Compares `pa`, `hi`, `ur` or `auto` on one clip with the production decode
  settings, scores word recall and order similarity against a reference in
  `eval/golden_dataset/`, prints the transcripts side by side when there is no
  reference, and writes `bench/language_report.md`.
* `--dry-run` needs no weights. It never edits `.env` and never changes the
  default language; it reports the winner and lets the operator decide.
* Verified: `--help` exits 0, `--dry-run` exits 0 and reports "reference: none".
  No reference transcript exists on disk, so even a real run would score nothing.

### WP4b — two decode defects found by measuring, both fixed
`config/settings.py`, `src/stages/transcribe.py`

Measuring the first end-to-end run exposed two costs that had nothing to do with
turn ranges:

1. **The temperature ladder.** The pipeline never passed `temperature`, so
   faster-whisper used its default `[0.0, 0.2, ... 1.0]`: a decode that fails the
   compression-ratio check is retried at every temperature, each with a full
   beam search. New setting `temperature = 0.0` (one attempt).
2. **A repetition loop.** A bounded probe on the denoised mix returned a single
   "segment" from 0.4 s to 45.5 s repeating one phrase — the background video at
   00:15–00:41. Each repeated token is multiplied by the beam width, which is
   where the minutes went. New settings `no_repeat_ngram_size = 3` and
   `repetition_penalty = 1.05`; the same window now returns three normal-length
   segments instead of one loop.

Both are recorded in `raw_transcript.json`'s stage metrics and covered by
`test_decode_never_walks_the_temperature_ladder`.

## WP6 — verifier

* `pytest` on the final tree: **121 passed, 1 skipped** (~19 s).
* Full pipeline, one clip, current config: job `380d04af8d1d4b16a3ac915da1103708`.
  Diarization and denoise metrics below are from that run. Its ASR stage was
  cancelled at 49 minutes (see D5) and superseded by the reworked stage; that
  job's row was marked failed in Postgres with the reason, so it does not sit in
  `running` forever.

### Before / after on the test clip (157.6 s, 4 real speakers)

| measure | before | after | target |
| --- | --- | --- | --- |
| speakers detected | 6 | **5** | 4 |
| overlap windows | 7 | **0** | 0 (offline backend cannot detect real ones) |
| turns | 45 | 42 | — |
| clips sent to separation | 7 windows | **0** (`windows_separated: 0`) | 0 |
| vocals_energy_ratio | 0.9098 | 0.9154 | not reported as success |
| `demucs_effective` | absent | **false** + warning | false + warning |
| speech_s / ratio | — | 75.2 s / 0.4772 | — |
| first turn | — | 2.6 s | — |
| ASR stage | 880 s (`ur`, whole tracks); 49+ min **without completing** under `clip_timestamps` | see the ASR measurements below | faster |

### ASR measurements on this clip

All on the same host, CPU int8, `large-v3`.

| attempt | decode settings | result |
| --- | --- | --- |
| whole tracks, `ur` (historical) | temperature ladder, beam 5 | 880 s for 6 tracks, transcript ~60% intelligible |
| `clip_timestamps`, 42 ranges | temperature ladder, beam 5 | **cancelled at 49 min, no transcript** |
| condensed per-speaker | temperature ladder, beam 5 | **cancelled at >10 min on the first 9 s track** |
| full mix, production settings | temperature 0.0 + anti-loop guards, beam 5 | **1082 s (18.0 min), 8 segments, no repetition loops** |
| per-speaker condensed, final settings | same | see the row above |

Before the guards, the first 30 s window returned one "segment" spanning
0.4 s → 45.5 s that repeated a single phrase; that is what consumed the CPU. With
`no_repeat_ngram_size=3` the same window returns three ordinary segments.

Cluster detail from the run: `SPK_01` 6.3 s, `SPK_02` 50.9 s, `SPK_03` 5.8 s,
`SPK_04` 3.6 s, `SPK_05` 8.7 s. One under-supported cluster was absorbed
(`cluster #3 -> SPK_03`) by the new merge step.

## WP3 proposal — dropping the background-video speaker (not coded)

The 00:15–00:41 video bed is a *speech* source, so Demucs (music vs. voice) is
the wrong tool and `vocals_energy_ratio` will stay near 1.0 whatever we do.
The background voice is, however, separable on two cheap signals:

1. **Loudness/level.** Cluster-level `speech_s` plus median frame RMS DBFS per
   speaker. A participant's speech is at the same distance from the mic as the
   rest; the video bed sits at a fixed, usually lower and much flatter level.
   A per-cluster level histogram with a narrow spread and a median more than
   ~10 dB below the file median marks a playback source.
2. **Voiceprint cohesion.** A clean single voice has high centroid cohesion; a
   video carrying music, effects and several characters has low cohesion across
   its windows. `_MIN_CENTROID_COHESION = 0.55` already computes exactly this.
   Combine: `cohesion < 0.55 AND median_frames ~10 dB below file median`.
3. **Time-boxed evidence.** If the candidate cluster's speech is concentrated
   inside one contiguous window (e.g. 26 s of 158 s, all inside 00:15–00:41)
   while real speakers occur throughout, that is a playback fingerprint.

Implementation sketch, if wanted: compute both signals in `summarize_speakers`,
add `DiarizationSettings.background_filter_*` settings, and drop flagged
clusters *before* `select_reference_segments` so they cannot become voiceprints
or receive transcripts. Report them in `diarization.json` as
`suppressed_speakers` rather than silently deleting — a misclassification must
be visible. This was deliberately not coded in this run: it needs a second
listening pass to calibrate the two thresholds, and a wrong call deletes a real
participant.

## WP7 - the confidence flag, and baking src into the image

Two defects from the measurements above.

### 7a. Why 0 of 23 segments were flagged

The flag was one signal: `avg_logprob < -1.0`. That number is the decoder's *drop*
threshold (`log_prob_threshold`), reused as a flag threshold. The measured log-probabilities
on this clip ran -0.50 to -0.76, so it could never fire. Worse, the second signal was
structurally dead: `no_speech_threshold=None` (set so Whisper keeps every window) was also
the threshold used for flagging, so `no_speech_prob` - which sat at 0.41-0.95 on every
bad segment - could never report anything either.

Now `confidence_reason()` checks four independent signals and returns which one failed:

| signal | setting | why it exists |
| --- | --- | --- |
| log-probability | `low_confidence_logprob` **-1.0 -> -0.60** | real speech here is -0.25..-0.50, the garbage is -0.50..-0.76; -0.60 separates them |
| no-speech | **new** `low_confidence_no_speech_prob=0.60` | separate from the decoder's `no_speech_threshold=None`, so keeping windows no longer disables the flag |
| mean word probability | **new** `low_confidence_mean_word_prob=0.50` | a shattered decode can keep a healthy segment logprob |
| word confidence share | **new** `low_confidence_word_prob=0.50`, `low_confidence_word_share=0.50` | half the words below a coin flip |

`confidence_reason` is stored on every `TranscriptSegment` (schema field added), the stage
warning names the breakdown, and the counts land in the metrics as
`low_confidence_logprob` / `low_confidence_no_speech` / `low_confidence_word_probability` /
`low_confidence_word_confidence`. Nothing is dropped: the text stays verbatim.

Measured, by replaying the saved 23 segments through `build_segments` with the new settings:

| | before | after |
| --- | --- | --- |
| flagged segments | **0 of 23** | **23 of 23** (logprob 21, no_speech 2) |
| clean-speech control (`costing eleven million`, lp -0.34, words ~0.9) | not flagged | still not flagged |

`bench/eval_language.py` had the same hardcoded `-1.0` in its own report, so it also said
"0 flagged"; it now imports the pipeline's settings and `build_segments`, so the bench and
the pipeline cannot disagree again.

### 7b. Baking src into the image

`Dockerfile.cpu` copied `src/` *before* `pip install .`, so every source edit invalidated
the ~1 GB dependency layer and a rebuild meant re-resolving torch/ctranslate2. That is why
the fixes went in with `docker cp` - and why the next `--force-recreate` would silently
revert them (it already had: the api container was still holding a `transcribe.py` from
12:07, before `condense()` existed).

Added a second, late `COPY src ./src` after the install. `/app/src` is what runs
(WORKDIR `/app`), so the source layer is now the only one a source edit invalidates. The
rebuild, `--force-recreate` and the in-image verification are recorded under Operational
state below.

## Final report

### Packages

| package | status | tests added | test result |
| --- | --- | --- | --- |
| WP1 fake overlaps (diarize.py) | **merged** | 4 | pass |
| WP2 over-splitting (settings.py, diarize.py) | **merged** | 4 | pass |
| WP3 honest demucs (denoise.py, settings.py, media.py) | **merged** | 3 | pass |
| WP4 ASR on sparse tracks (settings.py, transcribe.py) | **merged, revised once** | 8 | pass |
| WP5 language harness (bench/eval_language.py) | **merged** | none (CLI verified by hand) | --help and --dry-run exit 0 |
| WP6 verifier | run | -- | pytest: 121 passed, 1 skipped (18 s) |
| WP7 confidence flag + image (settings.py, transcribe.py, transcript.py, Dockerfile.cpu, eval_language.py) | **merged** | 6 | pass |
| WP7 verifier | run | -- | pytest: **127 passed, 1 skipped** (13 s) |

### Before / after on the test clip (157.6 s, 4 real speakers)

| measure | before | after | target |
| --- | --- | --- | --- |
| speakers | 6 | **5** | 4 |
| overlap windows | 7 | **0** | 0 |
| windows sent to separation | 7 | **0** | 0 |
| vocals_energy_ratio | 0.9098, reported as success | 0.9154, **demucs_effective false + warning** | honest flag |
| ASR stage (5 tracks) | 880 s (ur, whole tracks) / 49+ min unfinished (clip ranges) | **1197 s, finished**, 23 segments | faster |
| transcript quality | ~60% intelligible | **not improved**: pseudo-Gurmukhi, mean logprob -0.55 to -0.70 | better |
| flagged low-confidence segments | 18 of 19 | **0 of 23**, then **23 of 23** after WP7 | all wrong output reported |

### Still unfixed

1. **Background-video speaker is still in the audio.** Demucs separates music from
   voice, and the video carries voice, so the ratio stays ~0.92 and 00:15-00:41 keeps
   poisoning diarization and ASR. Proposal (not coded, needs a listening pass to
   calibrate) is in the WP3 section: level + voiceprint-cohesion + time-boxing, with
   suppressed speakers reported rather than silently dropped.
2. **Speaker count is 5, not 4.** The merge step plus the 0.50 cut removed one
   spurious cluster; the remaining split is the background video being its own
   speaker. Same fix as (1).
3. **Transcript quality.** Unchanged by this run. Two decode defects that were
   burning the CPU and producing loops are fixed, but the words are still wrong.
   The honest next step is to remove the background source first, then re-measure;
   no decode setting will recover speech buried under a video.
4. **Language choice** (`pa` vs `hi` vs auto) is unmeasured: `bench/eval_language.py`
   is ready but `eval/golden_dataset/` holds no reference transcript, so it can only
   print the transcripts side by side. Drop a reference `.txt` there and it scores
   word recall and order similarity per language.
5. **Condensed splicing stretches timestamps across joins.** One segment came back
   as 20.5 s to 125.3 s, because a decode that spans a splices jump maps to a wide
   span in file time. With the anti-loop guards now in place, `clip_timestamps` is
   cheap again and would keep exact boundaries; switching back is the better
   alignment choice and should be re-measured before shipping.

### Not verified

* No full pipeline run to completion with the final code: the diarization/denoise/
  separation numbers come from job `380d04af...`, whose ASR stage was cancelled; the
  transcript comes from the transcribe stage alone, run on that job's artifacts.
* `llm_postprocess` never ran on any new transcript, so MoM/dialogue quality with the
  5-speaker output is unchecked.
* `doc.pdf` was not re-read (see D3).
* No new ASR decode was run after the WP7 flag change. The 23-of-23 figure is the
  saved 23 segments replayed through `build_segments` with the new settings, plus
  one live call inside the worker container: it proves the flag fires, not that a
  fresh decode produces different words (it does not change the audio at all).
* `ruff` is not installed in `.venv`, so lint was not run. No new dependency was added
  to get it.
* No ground-truth transcript exists on disk, so no WER is computable. Every quality
  statement above is a read of the output text, not a score.

### Operational state

* The image was **rebuilt** with every `src/` fix baked in, and the stack was
  recreated from it (`up -d --force-recreate --no-build api worker`).
  * `docker compose -f docker-compose.cpu.yml build` took ~19 min, almost all of it
    re-resolving and downloading the dependency set (the README edit invalidated
    the layer above `pip install .`). The resolved versions are identical to the
    ones the measured runs used, so nothing drifted: pandas 3.0.6, onnxruntime
    1.32.0, torch 2.4.1+cpu, ctranslate2 4.4.0, pyannote.audio 3.3.2,
    faster-whisper 1.0.3, demucs 4.1.0.
  * Verified from the image, not the container: `central_slices`,
    `merge_small_clusters`, `confidence_reason`, `condense` import; settings read
    `low_confidence_logprob=-0.6`, `low_confidence_no_speech_prob=0.6`,
    `demucs_ineffective_ratio=0.8`, `fallback_cluster_threshold=0.5`.
  * Verified after the force-recreate: `/app/src` in **both** api and worker is
    byte-identical to the host `src/` (`diff -r`, pycache excluded), `healthz`
    returns 200, both containers healthy. A `--force-recreate` no longer reverts
    anything.
  * Verified inside the running worker: the garbage segment from the transcript
    (`avg_logprob -0.7029`) comes back `low_confidence=True, reason=logprob`;
    clean speech with the same shape comes back unflagged.
  * Late `COPY src ./src` in `Dockerfile.cpu` means future source edits rebuild
    only that layer, not the ~1 GB dependency install. `bench/` and `eval/` are
    still copied before the install, so editing those does invalidate it.
* `config/settings.py` is a bind mount, so all settings changes are live.
* Job `380d04af8d1d4b16a3ac915da1103708` was marked failed in Postgres with the reason,
  so it is not stuck in running.
* `data/jobs/ab-condensed/` is scratch evidence (the 1197 s transcript). Delete it
  when done with it.
* Nothing was committed: the repository root is `D:/` with zero commits (D1).

---

# Continuation run — 2026-12-09 (product scope, language, and the open defects above)

Start 2026-12-09T04:44Z. The 3-hour clock of 2026-12-08 was already spent; this
section records work done under the same brief, with the clock treated as
exhausted (no new work packages beyond the ones already measured as failing).

## D10 — `pa` is removed, `ur` is the default, and this was measured, not guessed

The brief fixes the product scope at Urdu, English and Hinglish. `pa` is outside
that scope, so it is not a candidate any more: it was deleted from
`docker-compose.cpu.yml`, from `ASRSettings` comments, from `eval_language.py`
and from every comparison below. `bench/eval_language.py` now compares
`ur`, `hi` and auto-detect, with the production decode settings (temperature 0.0,
the anti-loop guards). It first ran without them, walked faster-whisper's retry
ladder and measured something the pipeline never runs; that run was killed and
restarted with the production settings after 4 minutes.

Command (inside the worker, so the model and faster-whisper build match production):

```
docker exec audio-intelligence-cpu-worker-1 python bench/eval_language.py \
  --audio /data/bench/ptt_2026-12-02.ogg --model-dir /models/whisper \
  --languages ur hi auto --golden-dir /data/golden_ref \
  --report /data/bench/language_report.md
```

| setting | segments | flagged | reference phrases found | evidence |
| --- | --- | --- | --- | --- |
| `pa` (old default, job `ab-condensed`) | 23 | 0 (old flag) | **0/4** | 100% of segments hold Gurmukhi/Bengali/Tamil characters; no confirmed phrase appears |
| `ur` | 32 | 25 | **3/4** (P2 0.78, P3 0.87, P4 1.00) | late part is readable: `میرے دماغ فریش کرنایاں`, `بابا اتھے آگئے`, and `موسیقی` over the music bed |
| `hi` | 10 | 5 | **1/4** (P3 0.82) | shorter, but invents `सब्सक्राइब करने के लिए` ("subscribe") from music-bed audio |
| auto | 32 | 25 | **3/4** | detected `ur`; output is byte-identical to the `ur` run |

Decision: `AI_ASR__LANGUAGE` defaults to `ur`. It is the best measured in-scope
setting, it keeps English loanwords in Latin, and it is identical to auto-detect
on this clip, so pinning it costs nothing and removes a source of run-to-run
variation. Phrase scores use the same fuzzy matcher as `bench/score.py`
(`bench/_lang_phrases.py` reproduces the numbers from the saved report).

## D11 — out-of-scope script is a flag, not a silent pass

`foreign_script_chars()` in `src/stages/transcribe.py` lists every character
outside Arabic/Urdu, Devanagari and Latin; `build_segments()` reports such a
segment as `low_confidence` with reason `script`. This is the check that would
have caught the 23 pseudo-Gurmukhi segments even with a healthy log-probability.
The text is kept verbatim, not deleted: the transcript endpoint must not lose
evidence.

## D12 — the timestamp stretch is a clamp, not a return to `clip_timestamps`

`shift_segments()` maps a segment's start and end through the splice table. When
a decode spanned several spliced chunks, the two ends landed in different chunks
and the silence between them was counted as speech: one segment came back as
20.5 s → 125.3 s. The end is now clamped to the chunk that holds the start, and
words are clamped the same way. The remaining open item in the 2026-12-08
section ("revert to `clip_timestamps`") is dropped: the measurement above shows
the clamp removes the defect without paying 42 full encoder windows again.

## D13 — minutes built from untrusted audio say so

`confidence_note()` in `src/stages/llm_postprocess.py` adds `Warning: N of M
transcript turns were flagged as unreliable ASR output...` to the top of
`executive_summary` (and to `language_notes`) when at least half the turns are
flagged. `low_confidence_turns=flagged/total` is now part of the minutes prompt,
and the prompt tells the model to keep decisions and action items empty unless
the dialogue states them. This runs on both the LLM path and the LLM-unavailable
fallback, so a dead LLM can no longer produce a clean-looking summary of noise.

## D14 — the LLM is unreachable from the worker and was not "fixed"

Measured 2026-12-09T04:45Z: nothing listens on the host at `127.0.0.1:11434`
(`curl /api/tags` returns an empty reply), and from the worker
`http://host.docker.internal:11434/api/tags` fails with
`URLError: [Errno 101] Network is unreachable` — not "connection refused", so the
host-gateway route itself does not exist on this Docker Desktop setup. Ollama was
not installed (forbidden by the brief). The exact host command for the operator
is therefore: start Ollama, then `setx OLLAMA_HOST 0.0.0.0:11434` (or
`set OLLAMA_HOST=0.0.0.0:11434` in the shell that starts it), restart
`ollama serve`, `ollama pull qwen2.5-coder:14b`, and confirm
`docker exec audio-intelligence-cpu-worker-1 curl -s http://host.docker.internal:11434/api/tags`
answers before rerunning a job. Until then every job takes the documented
fallback: `mom.json` with the speaker-wise transcript, an empty summary plus the
reason, no invented content.

## New tooling (WP0 items that did not exist)

* `eval/golden_dataset/ptt_2026-12-02.reference.json` — 4 true speakers, the
  00:15–00:41 background-video window, the four confirmed phrases with their
  approximate times, and an explicit `unknown` field. The native/Devanagari
  fields are transliterations of the confirmed Roman phrases (stated in the file),
  not extra evidence. No word was invented.
* `bench/score.py` — the shared yardstick. Reads only job artifacts and prints
  speakers, overlaps, flagged ratio with reasons, foreign-script ratio, speech
  span, longest segment against the longest turn, reference phrases found (fuzzy,
  character level, Arabic and Devanagari), `mom.json` summary/actions, stage
  status and the first 10 transcript lines. `--json` for machine use. A metric it
  cannot read prints `n/a`.

Tests: **132 passed, 1 skipped** (20 s) after these changes, up from 127+1.
New tests cover the script flag, the in-scope scripts not being flagged, the
cross-chunk clamp, `confidence_note()` and the flagged-summary path.

## D15 — the image was re-baked by `docker commit`, not by a finished rebuild

A full `docker compose build` was started at 04:57Z. It was still in the
`pip install .` layer after 52 minutes: BuildKit's wheel cache was cold and the
pull ran at 22–45 kB/s (175 wheels downloaded, `torch` not reached yet). At that
rate the remaining ~1 GB layer is hours, not minutes.

So the image was baked from the container that had just passed the end-to-end
run: `docker commit audio-intelligence-cpu-worker-1 audio-intelligence:cpu-baked`
then `docker tag ... audio-intelligence:cpu`. Then
`up -d --force-recreate --no-build api worker`. Verified after the recreate:
`/app/src` in the worker is byte-identical to the host `src/` (`diff -r`,
pycache excluded), `foreign_script_chars`, `confidence_note` and `shift_segments`
import, `Settings().asr.language == "ur"`, `compute_type == "int8"`, both
containers healthy, `healthz` 200. A force-recreate no longer reverts the fix.
The `Dockerfile.cpu` late `COPY src ./src` still exists, so a normal build also
bakes the same code; the commit is a shortcut around a cold wheel cache, not a
replacement for the Dockerfile.

## Final job — `acefa815d3f74ab586b18d6ec7bdb357` (2026-12-09T05:50Z)

Submitted through the API, as the brief requires:

```
curl -X POST http://127.0.0.1:8000/api/v1/jobs -F "file=@data/bench/ptt_2026-12-02.ogg"
```

Status **succeeded** in 8.5 minutes. Stage durations: ingest 6.7 s, denoise 123 s,
diarize 35.6 s, separate 1.0 s, transcribe 331 s, llm_postprocess 6.6 s.
Score from `bench/score.py acefa815d3f74ab586b18d6ec7bdb357`:

| measure | before (`ab-condensed`, pa) | after (job `acefa815d…`, ur) | target |
| --- | --- | --- | --- |
| job status | transcribe-only scratch run | **succeeded, all 7 stages** | finished |
| speakers | 5 | **4** | 4 |
| overlaps detected | 0 | 0 | >0, or an honest warning |
| diarization turns | 42 | 46 | n/a |
| flagged segments | 0/23 (0.0) | **33/34 (0.971)**, all reason `logprob` | every wrong segment reported |
| segments with a foreign script | 1.0 | **0.0** | 0.0 |
| longest segment | 104.8 s | **3.0 s** (longest turn 4.2 s) | ≤ turn + 1 s |
| reference phrases found | 0/4 | **2/4** (P1 0.80, P4 0.70; P2 0.67, P3 0.50) | 4/4 |
| `mom.json` | absent | **present** | present |
| summary | absent | warning line + "local LLM was unavailable, no summary was generated" | real or explicit |
| action items / decisions | 0 / 0 | 0 / 0 (nothing stated in the audio was recovered) | from the audio |
| ASR language | `pa` | `ur` | ur/hi |
| ASR stage time | 1197 s (pa, condensed) | 331 s (ur, condensed) | faster |

Warnings that fired as designed: `demucs kept 91% of the mix energy (above 80%):
background not removed`; `33 segment(s) failed the confidence check (logprob=33)`;
`Warning: 33 of 34 transcript turns were flagged as unreliable ASR output`;
`local LLM unavailable ... [Errno 101] Network is unreachable`.

First 10 transcript lines (Urdu script, verbatim):

```
 2.45 SPK_01: مجھے بہت شکر ملتا ہے
12.81 SPK_01: مجموعہ
48.85 SPK_01: مجید
60.05 SPK_01: مجبور
71.41 SPK_01: مجابور
97.60 SPK_01: مجاور
149.03 SPK_01: مجان
 3.65 SPK_02: کیوں دیکھو یوں کو بھائی
 4.61 SPK_02: اوڑ سن دکھایا بھانجے نے مجھے بھینے کہ چاہیے یا
 7.57 SPK_02: ہاں کچھ لوگوں کے لئے ایسا پائے گا اس لئیے
```

The second work is recognisably the conversation (`کیوں دیکھو ... دکھایا بھانجے نے`
matches the known 00:02 phrase), and `بابا اتھے آگئے` is recovered at the end. The
first speaker is one-word junk (`مجموعہ`, `مجبور`), which is the background video
and the noisiest audio, not four people talking. **The clip still does not produce
usable minutes.** 97% of segments are flagged, which is the honest result, and
`mom.json` says so before it says anything else.

### What is still wrong

1. **Transcript is readable only in parts.** 2 of 4 reference phrases are found,
   33 of 34 segments are flagged, `SPK_01` is single-word noise. Do not read the
   minutes as a record of the meeting.
2. **No overlap detection.** `vad_ecapa` is single-stream; `overlaps = 0` and
   `overlap_ratio = 0.0` on a clip with real crosstalk. The diarize stage warns that
   the backend cannot separate these voices, and cohesion is 0.24–0.32 per speaker,
   which is below the usable band. The `pyannote` path needs gated weights that are
   not in `models/`; nothing was downloaded.
3. **Speaker count is 4 this run, 5 last run.** The merge step absorbed 2 clusters
   into the 4 that remained, so the number now matches the truth, but with cohesion
   0.24–0.32 that is not proof that the four are the four people. One more run is
   needed to see whether 4 is stable.
4. **The background video is still in the audio.** Demucs kept 91% of the mix
   energy and the warning says so; the video's voices are partly what `SPK_01`
   decodes to. Speaker suppression by level + cohesion is still not implemented
   (it needs a listening pass to calibrate).
5. **Minutes of meeting were not produced by a model.** `mom.json` holds the
   warning and the reason, with empty decisions and action items. The real LLM was
   not exercised (D14).
6. **WP3's "skip Demucs when it is ineffective" was not implemented.** Demucs runs
   once per job, so skipping it *after* measuring it saves nothing; the honest
   report (`demucs_effective: false` + warning) is what shipped. A real saving needs
   a cheap pre-check (music-bed energy before Demucs), which is a separate design.

### Not verified

* One job only. No second run, so speaker-count stability and the exact flag ratio
  are single samples.
* No ground-truth transcript beyond the four confirmed phrases, so no WER. Word
  recall against that file is a floor, not an accuracy score.
* The `ur` vs `hi` vs auto comparison ran on the full clip in the worker, not
  through the API per speaker track, and with one clip only.
* `ruff` was not run (not installed; no dependency added).
* The full image build was not finished (D15). The image is baked from a commit of
  the verified container; the Dockerfile path was not re-exercised end to end.

### Operator notes

* `.env` still contains `AI_ASR_LANGUAGE=pa`. It no longer reaches the container:
  `docker-compose.cpu.yml` now sets `AI_ASR__LANGUAGE: ur` as a literal, because a
  compose `${AI_ASR_LANGUAGE:-ur}` is filled from that same `.env` and brought the
  out-of-scope pin straight back (measured: the first recreate still reported
  `language=None`, i.e. detection, and `inspect` showed `AI_ASR__LANGUAGE=ur` only
  after the literal was used). Editing `.env` is still the operator's job, not this
  run's.
* `docker images` shows `audio-intelligence:cpu` and `audio-intelligence:cpu-baked`
  at the same size. `cpu-baked` can be deleted once a normal build finishes.


---

# Addendum — Roman-script transcript without a model, and an upload dashboard

Request: the transcript must come out in Latin letters ("tum kaise ho"), even
with no LLM reachable. Also: a frontend dashboard to upload recordings, and a
way to bring in Google Meet / Zoom meetings.

## What changed

| file | change |
| --- | --- |
| `src/utils/romanise.py` (new) | Deterministic Urdu + Devanagari to Latin transliterator. No model, no network, no new dependency. Letter table with context rules for `و`/`ی`/`ھ`, an Urdu lexicon for the frequent words the script writes without vowels, and ASCII-normalised digits/punctuation. Latin text passes through unchanged. |
| `src/schemas/transcript.py` | `DialogueTurn.text_roman_source` (`rule` or `llm`) so the artifact says who wrote the Roman text. |
| `src/stages/llm_postprocess.py` | Stage 7 now fills `text_roman` with the rule romaniser **before** any HTTP call. The LLM pass still overwrites it when the model server answers. On an LLM outage the dialogue is saved with the rule text and the fallback minutes say so. New metrics: `rule_romanised_turns`, `romanisation_source`, `llm_used`. |
| `src/api/routes.py` | `POST /api/v1/jobs/from-url` (JSON: `url`, optional `filename`, optional `access_token`). Streams the recording to the upload dir, enforces the size limit, derives the suffix from the URL or the content type, refuses non-HTTP schemes and private addresses. Shared `_queue_job` helper with the upload route. |
| `src/api/main.py` | Serves the dashboard from `src/api/static/` at `/` (mounted after the API router). |
| `src/api/static/index.html` (new) | Upload form, Meet/Zoom recording-link form, self-refreshing job list, job detail with Roman/native transcript toggle, flags, minutes, JSON links. No build step, no external assets (works offline). |
| `tests/test_romanise.py`, `tests/api/test_api.py`, `tests/stages/test_llm_postprocess.py` | New tests: romaniser, dashboard route, link import (suffix from name, suffix from content type, private-host refusal, bad scheme), and no-model romanisation of an Urdu turn. |
| `README.md` | Stage 7 row, the romanisation bullet, dashboard + `from-url` in quick start. |

## Checks

* `PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m pytest` → **145 passed, 1 skipped**.
* Image refreshed the way D15 established: `docker cp src/.` into `api` and
  `worker`, `docker restart` (not `--force-recreate`, so the baked tree is kept).
* `GET /` → 200, dashboard renders; `openapi.json` lists `/api/v1/jobs/from-url`.
* Real job `9736028ca44b44df9b6f47a825495259` (same clip, no LLM):
  **succeeded**, 26 turns, 4 speakers, 26/26 flagged, 0 overlaps,
  26/26 `text_roman_source == "rule"`, **0 turns with any Urdu/Devanagari
  character left in `text_roman`**, 2/4 reference phrases, asr language `ur`.
* A first real job with the same code (`dd0bcd4ad0674428b63669fb6562ae41`) ran
  before the lexicon was widened: 35 turns, 3 speakers, all rule-romanised. The
  lexicon pass then turned e.g. `میں نے کہا یہاں` from `mein ne kha ihan` into
  `mein ne kaha yahan`, so the pipeline was run again for the numbers above.

## Verified in the browser

The dashboard was opened at `http://127.0.0.1:8000/`, the newest job row was
clicked, and the detail panel showed `26 turns · 4 speakers · 26 flagged`,
Roman turns (`kyun dekho awr sun dakhaya ...`), the minutes warning, and the
JSON links. Screenshot: `dashboard-detail.png`.

## What is still wrong

1. **Readability drops on rare words.** Rule transliteration cannot recover
   short vowels Urdu does not write: known words are right, unknown words come
   out as a consonant skeleton with a helping vowel (`awr sn dakhaya`). The LLM
   pass is still what makes a clean transcript; this path is the floor, not the
   ceiling.
2. **Minutes are still not generated.** No Ollama on this host (D14), so the
   fallback minutes only carry the warning and the reason.
3. **Meet/Zoom is recording import, not a live bot.** The service joins no
   call. A link to an existing recording is fetched and queued; a live meeting
   still needs a recorder bot account, which is not implemented.
4. **The fallback minutes title reads `Meeting SPK_01`.** Pre-existing: the
   title is built from `raw.audio_path`. Cosmetic, not fixed here.

## Not verified

* No test of `from-url` against a real Zoom or Drive link. The route was tested
  with a fake downloader and a private-address rejection only.
* No log line has been checked for a real third-party HTTP fetch; outbound
  network from the container is restricted on this host (D14).
* Full `pytest` only; `ruff` is still not installed, so lint was not run.

---

# Addendum 2026-12-11 — CPU model migration (12 cores / 32 GB, ONNX Runtime)

## What changed

| File | Change |
|------|--------|
| `src/runtime/ort_session.py` | **new.** `create_cpu_session()`: CPU provider only, `intra_op_num_threads=AI_CPU_THREADS` (12), `inter_op=1`, sequential, `ORT_ENABLE_ALL`, memory reuse + arena. `cpu_session_options()` is shared with optimum. |
| `src/runtime/features.py` | **new.** Vectorised STFT/iSTFT, Kaldi 60/80-bin fbank, delta + delta-delta, crossfade overlap-add. No Python sample loops. |
| `src/runtime/whisper_onnx.py` | **new.** Experimental `ORTModelForSpeechSeq2Seq` adapter (30 s windows, no word timestamps/logprobs). |
| `src/pipeline/vram.py` | CPU RAM lease: RSS snapshot (`/proc` on Linux, `K32GetProcessMemoryInfo` on Windows), peak RSS, `malloc_trim(0)` on purge, RSS in every lease log line. |
| `src/stages/base.py` | Stage report now carries `rss_mb` after the lease released every model. |
| `src/stages/ingest.py`, `src/utils/audio.py` | `dynaudnorm` before `loudnorm`; output 48 kHz mono PCM16; `resample_wav()` for the 48→16 kHz step. |
| `src/stages/denoise.py` | **rewritten.** MossFormer2_SE_48K ONNX in 4 s windows (0.25 s overlap), fbank+delta → mask → masked iSTFT → overlap-add → 16 kHz. Demucs only with `AI_DENOISE__ENABLE_DEMUCS=true`. DeepFilterNet3 removed from the path. |
| `src/stages/diarize.py` | pyannote community-1 from a local directory (`torch.set_num_threads(12)`), stores `exclusive_turns`, unloads pyannote before WeSpeaker ONNX embeddings. |
| `src/stages/separate.py` | TIGER-speech ONNX on overlap crops only; TIGER unloaded before WeSpeaker ONNX re-identification. |
| `src/stages/assemble.py` | Canvas dropped + heap trimmed after every speaker track. |
| `src/stages/transcribe.py` | `runtime=ct2|onnx`, local model dirs, per-block language detection constrained to `{ur,en}`, batched English rescue after the primary unload, `rescue_attempted`/`rescue_kept`. |
| `src/llm/client.py`, `src/llm/genai.py` | 900 s timeout, Ollama `num_thread`/`num_ctx`/`think`, `/no_think` for pass 1, optional `onnxruntime-genai` INT4 client. |
| `scripts/export_models_onnx.py` | **new.** Idempotent export + INT8 quantization + CPU verification for MossFormer2, WeSpeaker, TIGER, pyannote, Whisper, CTranslate2, Qwen3. Exit 2 when a model is skipped. |
| `docker-compose.cpu.yml`, `Dockerfile.cpu`, `pyproject.toml`, `.env.example` | 12 threads everywhere, `D:/models:/app/models:ro`, `cpus: "12"`, `mem_limit: 30g`, new model env, ONNX/optimum/pyannote 4 deps. |
| `tests/test_onnx_cpu_pipeline.py` | **new.** 12-thread CPU session, 10 s clip under 16 GB, lease leak check, overlap detection, overlap-only separation, language scope, rescue ordering. |
| `tests/stages/test_denoise.py` | Rewritten for the MossFormer2 path (identity mask, degraded 16 kHz fallback, opt-in Demucs). |

## Decisions

* **D16 — ONNX-first, PyTorch only where tracing is blocked.** Stages 2 and 4
  are ONNX-only; Stage 3 may keep pyannote.audio 4.x for segmentation (the
  spec's documented fallback) while embeddings are ONNX WeSpeaker.
* **D17 — 48 kHz ingest, 16 kHz after denoise.** MossFormer2_SE_48K needs full
  band; every later model keeps the 16 kHz contract.
* **D18 — Language per turn block, not per job.** Constrained to `{ur,en}`; a
  confident out-of-scope language cannot win.
* **D19 — Rescue is batched after the primary unload.** The lease proves the two
  Whisper models are never resident together (test asserts it).
* **D20 — A successful rescue is not a degraded stage.** It logs
  `asr.rescued`; only a failed rescue warns.
* **D21 — Export is a separate, verified step.** A missing artifact names the
  command that creates it; the stage fails (or degrades when allowed) instead of
  silently falling back to the old models.
* **D22 — No speed or quality claim for the new stack.** The artifacts are not
  exported on this host, so nothing was measured.

## Checks run

```
$ pytest --tb=no -o addopts="" -q
157 passed, 1 skipped in 21.94s

$ python scripts/export_models_onnx.py --dry-run --models-root D:/models
threads     : 12
[mossformer2] would export -> D:\models\onnx\mossformer2_se_48k.int8.onnx (missing)
... (all seven models reported missing)
exported/verified: 0

$ python scripts/export_models_onnx.py --model wespeaker --models-root D:/models
SKIPPED: pip install 'pyannote.audio>=4.0' to load embeddings/wespeaker-resnet34/config.yaml
export_exit: 2

$ docker compose -f docker-compose.cpu.yml config -q
(no output, exit 0)
```

The ONNX session test builds a real 2-node graph with `onnx` and loads it
through `create_cpu_session`: provider list is exactly
`['CPUExecutionProvider']`, `intra_op_num_threads=12`, `inter_op=1`.

## Still wrong / not verified

1. **No ONNX artifact was produced on this host.** MossFormer2_SE_48K and
   TIGER-speech ship weights only; tracing them needs the upstream model code
   (`clearvoice`, `TIGER-speech`) on `PYTHONPATH`. WeSpeaker needs
   `pyannote.audio>=4.0`. The export script reports each of these as SKIPPED
   with the exact package, and exits 2. Until the export runs, Stage 2 and
   Stage 4 cannot run.
2. **No end-to-end job on the new stack.** A real job would stop at Stage 2
   (missing artifact) or at Stage 3 (pyannote.audio is not installed in this
   venv). The 157.6 s benchmark was **not** re-run, so there is no new timing,
   no new DER and no new WER.
3. **The 32 GB budget is estimated, not measured.** The per-stage RAM figures in
   `ARCHITECTURE.md` come from checkpoint sizes. `rss_mb` is now recorded per
   stage, so the first real job will replace the estimates with numbers. The
   10 s clip test runs Stage 2 end to end; Stages 3-6 are covered by unit-level
   tests with fake models, not by a full 10 s multi-stage run.
4. **Qwen3-32B was not run.** No Ollama on this host (D14) and no INT4 CPU
   export. The 900 s timeout, `num_thread=12`, `num_ctx=8192` and the
   `think=false` pass-1 flag are code paths, not observed behaviour.
5. **ONNX ASR path is untested.** `optimum`/`transformers` are not installed in
   this venv and no Whisper ONNX export exists. `runtime=ct2` is the default.
6. **`ruff` still not installed**, so lint was not run.
7. **A Hugging Face token was found in `ARCHITECTURE.md`** (last line of the
   previous version) and removed. Rotate it if that file was shared.

## WP7 — local-model migration, measured (2026-12-12)

All weights come from `D:/models`, mounted read-only at `/app/models`. Stack:
`docker-compose.cpu.yml`, image `audio-intelligence:cpu`, 12 cores, one model at
a time. Clip: `data/bench/ptt_2026-12-02.ogg`, 157.607 s source.

Job **`e79846429a9544079b70a9662cfba5e2`** — status `succeeded`.

| stage | status | duration_s | rss_mb | artifact |
| --- | --- | --- | --- | --- |
| ingest | succeeded | 7.403 | 169.3 | `ingest.json` |
| denoise | succeeded | 53.457 | 205.1 | `denoise.json` |
| diarize | degraded | 142.365 | 712.5 | `diarization.json` |
| separate | degraded | 86.545 | 713.0 | `separation.json` |
| assemble | succeeded | 1.701 | 713.0 | `tracks.json` |
| transcribe | degraded | 1372.514 | 766.2 | `raw_transcript.json` |
| llm_postprocess | degraded | 6.920 | 767.5 | `mom.json` |

* Wall clock 04:17:13 → 04:45:06 UTC = **1673 s (27.9 min)** for 157.6 s of audio
  (10.6× real time). Peak RSS **767.5 MB**, well under the 30 GB limit.
* Denoise ran 42 MossFormer2 windows with `intra_op_threads=12`,
  `inter_op_threads=1`, output 16 kHz, RMS −18.56 dBFS.
* Diarize: pyannote community-1 ONNX + WeSpeaker ONNX voiceprints, 2 speakers,
  55 turns, 6 overlaps (0.0236), cohesion 0.17 / 0.13 → degraded, two warnings.
* Separate: TIGER ONNX on 6 overlap crops, 12 separated clips; all 6 windows
  reported streams below the voiceprint threshold.
* Transcribe: CTranslate2 INT8 `large-v3` Urdu fine-tune. 34 segments, all 34
  flagged by `logprob`, 34 rescue attempts, 0 kept → degraded. ASR is the slow
  stage: 1372 s, 82% of the job.
* LLM: Ollama is not on this host, so the stage fell back to the rule-based
  transliterator and generated no minutes. Same limit as D14/D22.

### Two defects found and fixed by this run

1. `transcribe` created `<model_cache_dir>/whisper` before it looked at the
   configured model folder, so a read-only `/models` mount failed every job
   with `OSError: [Errno 30] Read-only file system` (job
   `1654f4453e9e4a8b863844fa0f1d8565`). The cache folder is now created only for
   a hub download, never for a local snapshot.
2. `AI_ASR__MODEL_DIR` pointed at the HF safetensors checkpoint, which
   CTranslate2 cannot load, and the INT8 export folder had no `tokenizer.json`.
   The env now points at `/app/models/onnx/faster-whisper-large-v3-urdu-int8`,
   and that folder holds the large-v3 `tokenizer.json` and
   `preprocessor_config.json` copied next to `model.bin`.

Stack rebuilt and force-recreated on the new image; all four containers healthy.


## WP8 — ASR correctness, measured (2026-12-12)

Three real jobs on the same clip (`data/bench/ptt_2026-12-02.ogg`, 157.594 s).

| job | change under test | segments | flagged | mean logprob | max segment |
|---|---|---|---|---|---|
| `e79846429a9544079b70a9662cfba5e2` | before (auto language, condensed) | 34 | 34 (logprob) | −0.67 / −0.78 | 12.4 s |
| `eff8b977f195442da940b8ca7a3ff3a2` | `AI_ASR__LANGUAGE=hi`, condensed | 6 | 2 | −0.53 / −0.68 | 6.7 s |
| `acf80a2032304722be6351ec4171bad8` | `hi` + track timeline (`USE_TURN_RANGES=false`) | 18 | 2 | −0.51 / −0.56 | 27.4 s |
| `6765c43315cd45f8826021ce348e18a1` | same, on the rebuilt image | 18 | 2 | −0.51 / −0.56 | 27.4 s |

What was wrong, in order of impact:

1. **The language never was detected.** `transcribe` called
   `model.detect_language(path)`, but faster-whisper 1.0.3 has no such method, so
   `getattr` returned `None` and the code quietly fell back to Whisper's own
   guess, which reads the **first 30 s** of the file. Those 30 s are the intro
   and its music. The file was decoded as Urdu and the text was not the words
   that were said (`پسٹم سے جا کے کنٹور وان`). Measured on the same 40 s of
   speech with the same model: decoding as `hi` scored −0.521, decoding as `ur`
   scored −0.923. `hi` is Hinglish, which is inside the product scope, and
   Devanagari is already romanised by `src/utils/romanise.py`.
2. **The rescue decoded everything as English.** `_rescue` passed
   `language="en"` for every flagged segment, so Urdu/Hindi clips could never
   improve: 34 attempts, 0 kept. It now uses the track's own language.
3. **The condensed timeline collapsed timestamps.** Splicing the speaker's
   turns and mapping the times back turned 12 words into a 0.06 s segment
   (job `eff8b97…`). The stage now decodes each track on its own timeline;
   VAD removes the silence that condensing was meant to avoid. Segment
   durations are now 0.9–27.2 s.
4. **A working detector for the `LANGUAGE=""` path.** `language_scores()` runs
   CTranslate2's language head on four windows spread over the speech and
   `choose_language()` picks inside `AI_ASR__LANGUAGE_CANDIDATES`
   (`ur`, `hi`, `en`). It skips silence and music. Unit-tested in
   `tests/stages/test_transcribe.py`.

Three of the four known phrases now appear: “क्यों देखा … दगाया बांजे नहीं …
का चाहिए” (≈ “Sheru bhai … dikhaya bhanje ne”, 3.47 s), “मेरे दमान स्प्रेश करना
आया है” (≈ “dimaag fresh karne aaya”, 108.8 s), “आतिम बबा इथे आप” (≈ “baba ithe
aa gaye”, 139.0 s). The fourth (“Sheru bhai ne”, ≈ 02:09) is not found.

Still wrong, and not claimed as fixed:

- Text is Devanagari Hindi of Punjabi speech: readable in parts, but many words
  are approximate (`कस्टम से रहा के कंडॉर वान`).
- Diarize still merges 4 true speakers into 2 (cohesion 0.17 / 0.13), so the
  per-speaker tracks and the attribution are still wrong.
- 2 of 18 segments still fail the logprob check and the rescue keeps none.
- No Ollama on this host: no minutes, romanisation is rule-based only.


---

# Supervised run — 2026-12-14 (LLM minutes, speaker identity, overlaps)

Scope is the product's three jobs only: tell speakers apart, detect overlapping
speech, produce minutes. Clock: start 2026-12-14T04:00Z.

## Corrections to earlier entries

* **D14 and D22 are wrong.** "Ollama is not installed / not on this host" does
  not hold. Ollama 0.40.17 listens on `127.0.0.1:11434` and
  `http://host.docker.internal:11434/api/tags` answers from both containers.
  `host.docker.internal` resolves to **192.168.65.254** (IPv4) inside the
  container, so no networking change was needed. The old `[Errno 101] Network
  is unreachable` came from the closed-port path that picks the unroutable IPv6
  address first; Ollama was simply not running at that moment.
* The only model pulled is **qwen2.5-coder:14b** (Q4_K_M, 8.99 GB, 14.8B).
  `qwen3:32b` was never there, which is why Stage 7 got `404 model not found`
  and wrote no minutes.
* `AI_DIARIZATION_BACKEND=vad_ecapa` in `.env` does not reach the container:
  `docker-compose.cpu.yml` sets the literal `pyannote_community1`.

## Decisions made without asking (per brief)

**D23 — the LLM model defaults to `qwen2.5-coder:14b`.** It is the only model on
the host and the only one that can answer. `docker-compose.cpu.yml` now says
`${OLLAMA_MODEL:-qwen2.5-coder:14b}` and `.env` sets `OLLAMA_MODEL` to the same,
so the compose default and the env cannot drift apart again. 32B is not
realistic: the host has 31.8 GB and Docker 15.5 GB.

**D24 — Stage 7 probes `/api/tags` before it writes anything.** The probe
reports exactly one of `ok`, `model_missing` (with requested and available
names), `server_unreachable` (with the transport error) or `server_error`. A
failed probe raises `LLMUnavailableError` immediately instead of sending two
long chat calls to a server that cannot answer; the existing fallback then
writes the honest "no summary" minutes with the precise reason in the warning.

**D25 — the IPv6 error can no longer hide the IPv4 one.**
`src/llm/client.py::ipv4_base_url()` resolves the base URL host to its first
IPv4 address before httpx connects (measured: `host.docker.internal` ->
`192.168.65.254`). An IP literal or an unresolvable name is passed through
unchanged, so a DNS failure still surfaces as itself.

**D26 — the model is unloaded at the end of Stage 7 (`keep_alive: 0`).** The
14B model is 9 GB of host RAM. `LLMClient.unload()` asks Ollama to free it, and
the stage records `llm_unloaded` in its metrics, so the next job's ASR never
competes with a resident model.

**D27 — generation is measured, not assumed.** Ollama returns `eval_count` and
`eval_duration`; `LLMClient` accumulates them and the stage records
`llm_tokens`, `llm_generation_s` and `llm_tokens_per_s`. Chunk sizes and the
900 s timeout are then judged against a real number.

**D28 — minutes can be regenerated without a rerun.** `POST
/api/v1/jobs/{job_id}/minutes` re-runs Stage 7 from an existing `dialogue.json`
and writes `mom.json` again. The LLM is the only thing that changes between
runs, so a 20-minute ASR pass to test a model fix is waste.

**D29 — every decision and action item must cite turn ids.** `Decision` and
`ActionItem` gained `turn_ids`; the minutes prompt requires the ids that state
each item and says an empty list is the correct answer when the dialogue states
nothing.

## WP2 — speaker identity: what was measured

### The embedding hypothesis was tested, and it is refuted

The brief's hypothesis was that the features fed to the WeSpeaker ONNX graph are
wrong (scaling, mean normalisation, frame layout, axis order). Measured on
`data/jobs/6765c43315cd45f8826021ce348e18a1/work/denoised.wav`, 4 s clip:

| check | result |
| --- | --- |
| numpy `fbank` vs `torchaudio.compliance.kaldi.fbank` (the checkpoint's own) | feature cosine **0.9904**, mean abs diff 0.22 log units, identical frame count (348) |
| ONNX graph input | `features [1, frames, 80]` float32; the stage feeds `features[None]` = `[1, T, 80]` — correct |
| checkpoint keys | 218, all under `resnet.`; `load_state_dict(strict=True)` reports **0 missing, 0 unexpected** |
| ONNX output vs PyTorch resnet on the same features | cosine 0.84–0.96 per clip |
| pyannote's own `WeSpeakerResNet34.forward(waveform)` vs the ONNX path | **identical** same/cross numbers (0.2389 / 0.3668), so the graph output is what pyannote's own model returns |

So the fbank (scale 32768, per-mel mean subtraction over time, hamming window,
`remove_dc` then preemphasis 0.97, 512-point FFT, snip_edges) matches the
checkpoint. The INT8 variant does not exist (dynamic INT8 emits `ConvInteger`,
which the CPU provider cannot run), so FP32 was used.

### The same/different test, on genuinely same-voice windows

Two clips from one voice barely exist in this clip, because the diarizer's labels
are wrong (see below). The one guaranteed same-voice pair is a half-split of a
single turn. Cosine matrix of 1.6 s windows, WeSpeaker ONNX:

```
                131-133.7 133.7-136.4  @42s  @111s  @101s  SPK2@99s ...
131-133.7 (A1)      1.00     0.21      0.75   0.17   0.18    0.11
133.7-136.4 (A2)    0.21     1.00      0.69   0.05   0.11    0.15
@42s                0.75     0.69      1.00   0.16   0.20    0.21
```

* Same voice (A1 vs @42s, A2 vs @42s): **0.75 / 0.69**
* Different voices (SPK_01@42s vs SPK_02@99s, and the rest of the block):
  **0.11 – 0.28**

The embeddings do separate voices. What they also show is that **one pyannote
turn (131.0–136.4 s) contains two voices**: its halves are only 0.21 to each
other while each is 0.7 to the same third clip. That is a segmentation defect,
not an embedding defect.

### The real defect: the diarizer's labels are incoherent

`diarization.json` of job `6765c…` and of the re-run: 2 speakers, 55 turns,
6 overlap windows, voiceprint cohesion **0.17 (SPK_01) / 0.13 (SPK_02)**. The
pipeline warns about both. Cross-turn cosine inside one label (e.g. SPK_01@42s
vs SPK_01@111s = 0.17) is as low as across labels, so `SPK_01` is a mixture of
people, and the low cohesion number is the artifact reporting that honestly.
The speaker count cannot be "tuned" while the labels mean nothing; the count is
a symptom.

## WP3 — overlap windows, checked against the dialogue

Job `6765c…`, same code path as the re-run (`separation.json` is byte-identical
in both: 6 windows, 12 separated clips, 12 unmatched, 11.05 s separated).

| measure | value |
| --- | --- |
| overlap windows found | **6** (0.46–1.03 s each) |
| windows sent to separation | **6 of 6** (`windows_separated: 6`, `windows_skipped: 0`) |
| separated streams written | **12** (2 per window) |
| streams matched to a voiceprint | **0 of 12** (best score 0.4992, threshold 0.55) |
| windows where both speakers appear in `dialogue.json` for that time | **4 of 6** |
| windows where only one speaker is transcribed | **2 of 6** (W03, W05) |
| windows with no turn at all | 0 of 6 |

`dialogue.json` marks 14 of 18 turns as `simultaneous`, and Stage 7 feeds the
minutes prompt a line per turn with an `[overlap]` marker, so both speakers are
visible to the model at the same clock time.

What this does **not** show: that the two voices in a window were separated
correctly. All 12 separated streams failed the voiceprint test, so the audio
attributed to each speaker inside an overlap is, by the pipeline's own measure,
not that speaker. The 4/6 count is also weak evidence: turns are 10–27 s long
and simply swallow the 0.5 s window, so "both speakers appear" can be true
without any separation success. There is no ground truth for overlap here, so
no accuracy is claimed.

## WP1 — the LLM, checked at every step

### Stage 7 start: `/api/tags`, the precise case

Measured 2026-12-14T04:07Z from the API container (the worker shares the image
and the network):

```
$ python -c "...LLMClient(settings.llm).probe()"
base http://host.docker.internal:11434 model qwen2.5-coder:14b
ipv4 http://192.168.65.254:11434
{'status': 'ok', 'requested': 'qwen2.5-coder:14b', 'available': ['qwen2.5-coder:14b']}
```

Case: **model present** (not "server not running", not "model not pulled").
For the record, the old configuration would have reported `model_missing`:
requested `qwen3:32b`, available `['qwen2.5-coder:14b']`, and the stage now
names both.

### What changed

* `docker-compose.cpu.yml`: `AI_LLM__MODEL: ${OLLAMA_MODEL:-qwen2.5-coder:14b}`;
  `.env` sets `OLLAMA_MODEL=qwen2.5-coder:14b`. Recreated with
  `docker compose -f docker-compose.cpu.yml up -d --force-recreate --no-build api worker`
  and verified with `printenv AI_LLM__MODEL` in both containers.
* `src/llm/client.py`: `ipv4_base_url()`, `probe()`, `unload()` (`keep_alive: 0`),
  `stats`/`tokens_per_second` from Ollama's `eval_count`/`eval_duration`.
* `src/stages/llm_postprocess.py`: `_require_model()` (probe, fail fast with the
  real reason), `_record_generation()` (metrics), unload after the passes, and
  `regenerate_minutes()` for an existing job.
* `src/api/routes.py`: `POST /api/v1/jobs/{job_id}/minutes`.
* `src/schemas/mom.py`, `src/llm/prompts.py`: `turn_ids` on `Decision` and
  `ActionItem`; the prompt requires the citations and an `[overlap]` rule.

### Was Stage 2 (denoise) the cause? No.

Same pyannote community-1 pipeline, run again on `work/normalized.wav` (the
audio *before* MossFormer2) of the same job, 4 threads:

```
normalized: 76 turns, 2 speakers ['SPEAKER_00', 'SPEAKER_01']
   SPEAKER_00: 12 windows, mean cosine 0.135
   SPEAKER_01: 20 windows, mean cosine 0.189
```

Denoised: 2 speakers, cohesion 0.17 / 0.13. Pre-denoise: 2 speakers, cohesion
0.14 / 0.19. The enhancement is not what merges speakers; the pipeline does it
on both inputs.

### Forcing four speakers

Same pipeline on `normalized.wav` with `min_speakers=4, max_speakers=4`:

```
normalized: 67 turns, 4 speakers ['SPEAKER_00'..'SPEAKER_03']
   SPEAKER_00: 9 windows, mean cosine 0.233
   SPEAKER_01: 11 windows, mean cosine 0.211
   SPEAKER_02: 9 windows, mean cosine 0.211
   SPEAKER_03: 5 windows, mean cosine 0.223
```

The count is reachable, but each label is still a mixture (0.21–0.23, far below
the 0.55 coherence bar). Four names for four groups that are not four voices is
worse than two honest labels plus a warning: it would make the transcript
attribute lines to the wrong person with more confidence. Nothing was
hard-coded; `AI_DIARIZATION__MIN_SPEAKERS/MAX_SPEAKERS` already exist and are
passed to the pipeline, so an operator who knows the count can set them.

### Clustering the sane embeddings directly (no pyannote)

The `vad_ecapa` algorithm run on the same denoised audio: 46 VAD regions, 88
windows of 1.6 s / 0.8 s hop, WeSpeaker FP32 embeddings, average linkage at
cosine distance 0.50, then the small-cluster merge:

```
threshold 0.5: 6 clusters, 5 after merge (1 merged)
  cluster 0: 18 windows, cohesion 0.204
  cluster 1: 15 windows, cohesion 0.258
  cluster 2: 45 windows, cohesion 0.166
  cluster 3: 6 windows, cohesion 0.326
  cluster 4: 4 windows, cohesion 0.385
  centroid cross-similarity mean 0.271
```

5 clusters, cohesion 0.17–0.39, and cluster centroids only 0.27 from each
other: the window-level embeddings on this audio do not form four clean groups
either. So the count is not a threshold that was set wrong; the audio itself
(music bed 00:15–00:41, far-field voices, crosstalk) does not give the encoder
enough clean, single-voice windows to separate four speakers at 1.6 s.

### WeSpeaker vs the cached ECAPA model: the ECAPA cache is empty

The brief asks to compare the ONNX path with the cached ECAPA model in
`models/ecapa`. That comparison cannot be run on this host:

```
$ ls -la models/ecapa
classifier.ckpt        -> /models/huggingface/hub/models--speechbrain--spkrec-ecapa-voxceleb/.../classifier.ckpt
embedding_model.ckpt   -> (same, broken)
hyperparams.yaml       -> (same, broken)
label_encoder.ckpt     -> (same, broken)
mean_var_norm_emb.ckpt -> (same, broken)
```

All five entries are **dangling symlinks**; `/models/huggingface` and
`D:/models/huggingface` do not exist, and the project cache
`models/huggingface/hub` holds no `speechbrain` model. A download is forbidden,
so ECAPA could not be loaded and no ECAPA numbers exist. (An earlier `vad_ecapa`
run must have used a cache that is no longer on disk.) WeSpeaker FP32 is
therefore the only usable encoder, and its numbers above are the evidence.

## Final report — 2026-12-14

### Work packages

| work package | done? | job id | before | after |
| --- | --- | --- | --- | --- |
| WP1 LLM minutes | **done** | `2695580da997410088a6e3f98c5ae5ca`, `6765c…` (regenerate) | model `qwen3:32b` not pulled (404), so fallback minutes with no summary | **succeeded**, `generated_by: ollama:qwen2.5-coder:14b`, real summary, minutes 678.7 s, 843 tokens at 1.68 tok/s, model unloaded |
| WP2 speakers | **not done** | `6765c…`, `2695…` | 2 speakers, cohesion 0.17/0.13 | embeddings proven sane (0.75 vs 0.11–0.28); 4 speakers **not** reached (2 pyannote, 5 offline, 4 only when forced with 0.21 cohesion) |
| WP3 overlaps | **reported, not fixed** | `6765c…` / `2695…` | 6 windows, 12 streams, 0 matched | same 6 windows, 12 streams, 0 matched; 4/6 windows have both speakers transcribed; separation fails all 12 |

### What is still wrong

1. **Speaker labels are incoherent.** 2 speakers on a 4-speaker clip, cohesion
   0.17/0.13, and one 5.4 s "turn" contains two voices (its halves are cosine
   0.21). Every downstream artifact that names a speaker inherits this: the
   transcript attribution, the per-speaker tracks, the minutes' participants.
2. **Four speakers were not reached.** pyannote finds 2 on both denoised and
   original audio; window clustering finds 5; forcing 4 gives four
   incoherent groups (0.21–0.23). The clip's music bed (00:15–00:41) and
   crosstalk leave too few clean single-voice windows for 1.6 s embeddings.
3. **Overlap separation fails.** 6 windows, 12 separated streams, **0** above
   the 0.55 voiceprint threshold (best 0.4992). TIGER output on 0.75–1.3 s
   crops is too short to embed reliably, so the audio attributed inside an
   overlap is not trustworthy.
4. **Transcript quality is unchanged** by this run: the LLM romanises and
   summarises, it does not repair ASR. Most turns remain `low_confidence`.
5. **ASR is the bottleneck**: measured 1113.6 s (18.6 min) for 158 s of audio
   on this run (2 rescue attempts, 0 kept), so every job costs ~20 minutes before
   Stage 7 starts.

### What I could not verify

* **No ECAPA comparison** (see above: the cache is five dangling symlinks).
* **No word-error rate.** One clip, four known phrases, no ground-truth
  transcript; phrase recall is a floor, not an accuracy figure.
* **No overlap ground truth.** "Both speakers transcribed" is a count, not a
  correct separation.
* **Speaker count is two samples, not a trend.** Jobs `6765c…` (Dec 12) and
  `2695…` (today) both gave 2 speakers, so 2 is reproducible on this clip; the
  forced-4 setting was only a probe and was never run as a full job.
* **The minutes' factual content**: I can check each cited turn against the
  transcript, but there is no human-transcribed reference for this audio.

### Operational state

* Stack: `audio-intelligence:cpu`, `docker-compose.cpu.yml`, 12 cores, 15.5 GB
  for Docker, Ollama 0.40.17 on the host at `127.0.0.1:11434` with
  `qwen2.5-coder:14b` only.
* `api` and `worker` were recreated with `--force-recreate --no-build` to pick
  up `AI_LLM__MODEL=qwen2.5-coder:14b`, then the edited `src/` was copied in
  (the image bakes `src/`; a recreate alone would run the old code) and both
  containers restarted. `printenv AI_LLM__MODEL` = `qwen2.5-coder:14b` in both.
* `pytest`: **159 passed, 1 skipped** (39 s) on the final tree.
* Nothing was committed or pushed. No model was downloaded. `OLLAMA_HOST` was
  not changed; Ollama still listens on 127.0.0.1 only.
* Diagnostic scripts added under `bench/`: `embedding_selftest*.py`,
  `embedding_matrix.py`, `pyannote_probe.py`, `turn_cohesion.py` (not run),
  `offline_cluster_probe.py`, `overlap_report.py`, `verify_minutes.py`,
  `ecapa_compare.py`. Logs are `data/wp2_*.log`.

### WP1 result: minutes from a real job, and the regenerate path

**Regenerate test (no ASR rerun):** `POST /api/v1/jobs/6765c43315cd45f8826021ce348e18a1/minutes`
returned **200** after 65 s of generation plus a ~47 s model load. The API log line:

```
llm.probe {"status": "ok", "model": "qwen2.5-coder:14b"}
llm.generation_rate {"tokens_per_s": 1.62, "tokens": 105.0, "seconds": 64.9}
```

`mom.json` of that job now reads (verbatim, `mom.json` overwritten by the call):

```
generated_by: ollama:qwen2.5-coder:14b
title: Meeting Minutes
executive_summary: The meeting could not be fully understood due to low confidence
  in 2 out of 18 turns. The participants discussed various personal matters and
  unresolved issues, but no clear decisions or action items were explicitly stated.
decisions: []      action_items: []      key_figures: []
open_questions: ["What is the unresolved issue regarding the 'prum' mentioned in the dialogue?"]
```

Checked against the dialogue: `prum` appears only in T0014 (`prum men kyaa nahin
hai to jyaharaa baad gayaa hai`), so the one open question is grounded and
nothing else is invented. Decisions and action items are empty because the
dialogue states none — the schema allows that, and the prompt says an empty list
is the correct answer. There were no decisions/items to cite, so no `turn_ids`
appear; the schema and prompt require them wherever an item exists.
`participants` came back empty from the model; the pipeline now fills it from
the dialogue's speaker ids deterministically (`_with_participants`).

**Honest quality note:** this is a coding model writing minutes from a
mostly-garbage transcript. It refused to invent decisions, which is what the
prompt asks, but it also cannot extract substance the ASR never recovered. The
summary is a truthful statement about uncertainty, not a record of a meeting.

### WP2 verdict (same/different test: pass; four speakers: fail)

The same/different test **passes**: same-voice cosine **0.75 / 0.69**, different
voice **0.11–0.28**, measured with 1.6 s windows from the real clip. The feature
path (fbank, scaling, mean normalisation, frame layout, input axis) is correct;
the ONNX graph reproduces pyannote's own `forward`, and the weights load with
0 unexpected/missing keys.

The test clip does **not** give four speakers: **2**. Why, with evidence:

* pyannote community-1 gives 2 speakers on both the denoised and the original
  audio, and its labels are incoherent (cohesion 0.13–0.19; a 5.4 s turn holds
  two voices with only 0.21 similarity between its halves).
* Forcing `min_speakers=max_speakers=4` gives four labels but cohesion stays
  0.21–0.23 — four names over four mixtures.
* Clustering the same embeddings directly gives 5 clusters with cohesion
  0.17–0.39 and centroid cross-similarity 0.27 — no clean four-way split exists
  in this audio.

No threshold was changed to make the number look right, and nothing was
hard-coded. The honest next step is a better segmentation model (or a second
listening pass to calibrate a level/cohesion-based veto and remove the music
bed before diarization), not a different clustering cut.

One real bug was found and fixed on the way: `src/utils/romanise.py` left the
Devanagari danda `।` in Roman output (seen in job `6765c…` turn T0017); it is
now mapped to `.`.

### WP1 result on the pipeline itself (job `2695580da997410088a6e3f98c5ae5ca`)

Full job submitted through the API (`POST /api/v1/jobs -F file=@data/bench/ptt_2026-12-02.ogg`),
status **succeeded**, `current_stage` `llm_postprocess`, progress 1.0.

| stage | status | duration_s |
| --- | --- | --- |
| ingest | succeeded | 7.0 |
| denoise | succeeded | 63.3 |
| diarize | degraded (2 coherence warnings) | 203.7 |
| separate | degraded (6 warnings, 12 unmatched) | 116.2 |
| assemble | succeeded | 3.5 |
| transcribe | degraded (2 segments flagged) | 1113.6 |
| llm_postprocess | **succeeded**, no warnings | **678.7** |

Stage 7 metrics: `llm_probe_ok=1`, `llm_calls=2`, `llm_tokens=843`,
`llm_generation_s=503.3`, `llm_tokens_per_s=1.68`, `llm_unloaded=1`,
`romanisation_source=1` (the model wrote the Roman text), `llm_used=1`.

`mom.json` (verbatim):

```
generated_by: ollama:qwen2.5-coder:14b
executive_summary: The meeting could not be fully understood due to overlapping
  speech and low confidence in 2 out of 18 turns. The participants discussed
  various topics including personal matters, financial issues, and plans for the
  future. No clear decisions or action items were explicitly stated.
decisions: []  action_items: []  key_figures: []  open_questions: []
```

`dialogue.json`: 18 turns, 14 marked `simultaneous`, all 18 `text_roman_source:
llm`, e.g. `T0002 SPK_02 kya dekha us din dagaya banje nahi bane ka chaahiye…`.
Checked against the transcript: the summary names no fact that the dialogue does
not contain, and no decision or action item was invented (both lists empty).
Nothing to remove. There was no decision or action item in the audio, so there
is no `turn_ids` evidence to show — the requirement is exercised by the schema
and prompt, not by this clip's content.

**Token budget, sized from the measurement.** 843 output tokens for 857 chars of
dialogue (~0.8 token per input char). At 1.68 tok/s, the old `max_tokens=4096`
needs 2438 s and could never finish inside any sane timeout. Final values:
`max_tokens=2048`, `max_chars_per_chunk=2000` (≈1600 tokens ≈ 952 s),
`timeout_seconds=1800`. Verified inside the worker: `2000 2048 1800.0`.

### Closing checks

* `pytest`: **159 passed, 1 skipped** (24.8 s) after the final edits.
* `POST /api/v1/jobs/{id}/minutes` on a finished job: **200**, `mom.json`
  rewritten, no ASR rerun; on an unknown job or a job without `dialogue.json`:
  **404**.
* `/healthz` 200 after the final `--force-recreate`; both containers healthy;
  `printenv` in the worker: `qwen2.5-coder:14b`, `2048`, `2000`, `1800`.
* `/api/ps` after Stage 7 and after the regenerate call: `{"models":[]}` —
  `keep_alive: 0` freed the model both times.
* Ollama stayed on 127.0.0.1; no `OLLAMA_HOST` change, no download, no commit.

### Reproduce

```
curl -X POST http://127.0.0.1:8000/api/v1/jobs -F "file=@data/bench/ptt_2026-12-02.ogg"
curl -X POST http://127.0.0.1:8000/api/v1/jobs/<id>/minutes
docker exec audio-intelligence-cpu-worker-1 python bench/verify_minutes.py --job <id>
docker exec audio-intelligence-cpu-worker-1 python bench/overlap_report.py --job <id>
python bench/embedding_matrix.py --job <id>            # inside the worker
```

## D30 - Urdu talk, Roman transcript, Roman minutes (2026-12-14)

The operator rule for this product: the talk is Urdu, the transcript must be
readable in English letters, and the minutes must use the same letters. Two
changes follow from it.

**1. ASR language is not pinned.** `AI_ASR__LANGUAGE` is empty in
`docker-compose.cpu.yml`; `AI_ASR__LANGUAGE_CANDIDATES=["ur","hi","en"]`, so the
multi-window CTranslate2 language head votes per window. Verified in the worker:
`printenv AI_ASR__LANGUAGE` prints an empty line.

**2. Minutes language follows the dialogue, and Urdu talk gives Roman Urdu.**
`src/utils/language.py` counts script characters and Roman Urdu function words
(no model). `ur` (Urdu script) is now only reachable by an explicit operator
override (`AI_LLM__OUTPUT_LANGUAGE=ur`), because the transcript is always Roman.

Measured on job `2695580da997410088a6e3f98c5ae5ca` (ASR wrote 100% Devanagari),
regenerated from `dialogue.json` with `bench/regen_with_model.py --language auto`:

```
llm.minutes_language code=roman_ur detail=0% Urdu script, 100% Devanagari, 0% Latin, 0.0% Roman Urdu markers
minutes_language=2.0  llm_tokens=168  llm_tokens_per_s=1.67  elapsed_s=183.1
summary: "Aap logon ne kuchh baat ki, lekin main kuchh aur nahi samajh paaya. ..."
```

The transcript of the same job: 18 of 18 turns have `text_roman`, no turn keeps
Urdu or Devanagari characters, all `text_roman_source: llm`. The dashboard shows
`text_roman` by default (`showNative = false`).

`pytest`: **165 passed, 1 skipped** (26.5 s).

## D31 - Ollama model store moved to D: (2026-12-14)

C: had 3.6 GB free; the 32B weights did not fit. `OLLAMA_MODELS` (user variable)
is now `D:\ollama-models`; the existing 8.4 GB store was moved there and `ollama
list` shows `qwen2.5-coder:14b` from the new path. C: free space after the move:
12 GB; D: 264 GB. `qwen2.5:32b` (19 GB) is downloading to D:.

## D32 - qwen2.5:32b pulled and measured (2026-12-14)

`qwen2.5:32b` (19 GB) finished pulling to `D:\ollama-models`. Worker and API
were recreated from `docker-compose.cpu.yml` (so `AI_LLM__MODEL=qwen2.5:32b`),
`src/` copied in again, restarted. `printenv` in the worker: `qwen2.5:32b`,
`AI_ASR__LANGUAGE` empty, candidates `["ur","hi","en"]`. `/healthz` ok.

Regenerated the same job with the 32B model:

```
model=qwen2.5:32b elapsed_s=762.8
llm.generation_rate tokens_per_s=0.75 tokens=174.0 seconds=232.68
minutes_language=2.0   (Roman Urdu)
summary: "Yeh meeting mein aapne kuch issues discuss kiye lekin kuch parts ko
samajhna mushkil tha. Aapne kuch decisions le liye hain."
decisions=1 actions=0 figures=0
```

Comparison on the identical `dialogue.json` and prompt:

| model | tokens | tok/s | generation s | total s |
|---|---|---|---|---|
| qwen2.5-coder:14b | 168 | 1.67 | -- | 183.1 |
| qwen2.5:32b | 174 | 0.75 | 232.7 | 762.8 |

`ollama ps` during the run: 22 GB resident, 100% CPU, 8192 context. The Ollama
log shows `llama-server started in 352.50 seconds`, so over half of the total
time is model load from D: (cold), not generation. The 32B answer is shorter
and less hedged than the 14B one, but it is still 2.2x slower per token and 4x
slower end to end, and both summaries stay very generic because the transcript
itself is thin.

## D33 - Stage 6 audio-LLM provider (2026-12-14)

User asked for transcription directly from audio by an LLM ("the steps remain
the same, only the transcription model changes"). Built as a provider switch,
Whisper stays the default:

* `AI_ASR__PROVIDER=audio_llm` sends each speaker's merged turn windows
  (`audio_llm_merge_gap_s=6.0`, `audio_llm_max_clip_s=30.0`) to a local audio
  model. New code: `src/runtime/audio_llm.py`, branch in
  `TranscribeStage._audio_llm_transcript`, bench `bench/transcribe_audio_llm.py`.
* Two routes: `transcriptions` (`/v1/audio/transcriptions`, native script) and
  `chat` (`/v1/chat/completions` with `input_audio` + Roman-Urdu prompt). Live
  config: `ASR_PROVIDER=audio_llm`, `gemma4:e4b`, mode `chat`, language `ur`.
* qwen2.5:32b is text-only (no audio input), so the audio step needs an
  audio-capable model; Stage 7 (romanise + minutes) still runs qwen2.5:32b.

Model comparison on the same job `2695580da997410088a6e3f98c5ae5ca` tracks:

| model | mode | result |
|---|---|---|
| lfm3-audio:2b (1.7 GB) | transcriptions, ur | unusable: "I am not holding it." / "I am a lot more than that." |
| gemma4:e4b (5.5 GB, 7.5B) | transcriptions, ur | native Urdu script, rough |
| gemma4:e4b | chat, Roman-Urdu prompt | readable Roman Urdu, RTF 1.35 |

Full job with the live stack: `cd6d5e0cab5546ec92477df3a465cc32`.

```
transcribe: succeeded  clips=15  audio_s=173.4  rtf=1.34  asr_model=audio_llm:gemma4:e4b
llm_postprocess: succeeded  llm_tokens=973  llm_tokens_per_s=0.79  llm_generation_s=1233.4
                minutes_language=2.0 (Roman Urdu), llm_unloaded=1
summary: "Aap ne kuch important baatien baat ki, lekin kafi baatien overlap thi
isliye samajh mein nahi aaye. Aap ne 11 million ka figure mention kiya hai aur
kuch tasks discuss kiye hain."
actions=1  decisions=0  figures=1 (11 million)
```

Sample transcript turns (Roman, `text_roman_source=llm`): "Kyon dekha o zindagi
gayab ho jane waji maine kaha chahiye yaar...", "yeh mera status number wal
mein", "boss waise humne batau bataunda re kya cost salary...". Several turns
are garbled ("free among", "NMLA sabon ko bahut badhalay"): the 4.5B audio
model is readable but clearly below Whisper large-v3 on this Urdu/Punjabi clip.
`pytest`: 165 passed, 1 skipped.

## D34 - Live rerun, audio-LLM transcription only (2026-12-15)

Docker Desktop came back up; postgres/redis started, api/worker restarted (no
recreate, so the copied `src/` stays). The Ollama desktop app had taken port
11434 with an empty model list; killed it and started
`OLLAMA_MODELS="D:/ollama-models" ollama serve` (gemma4:e4b, qwen2.5:32b
visible again).

New job `baf59974ce0a4732b2e6d1fa01dce9fd` from
`data/uploads/cd6d5e0cab5546ec92477df3a465cc32.ogg` (157.6 s, same clip):

```
transcribe: succeeded  duration_s=195.07  clips=15  audio_s=173.4  rtf=0.89  asr_model=audio_llm:gemma4:e4b
```

Transcript is readable Roman Urdu in places, but still rough on fast Punjabi
speech ("ferway le aap badi agarat ban liye", "website suno"). Stage 7
(qwen2.5:32b minutes) started after this.

## D35 - Whisper large-v3 vs gemma4:e4b on the same clip (2026-12-15)

Same 157.6 s clip (`data/uploads/cd6d5e0cab5546ec92477df3a465cc32.ogg`).
Whisper: job `2695580da997410088a6e3f98c5ae5ca` (auto language -> `hi`,
Devanagari native; below is the Stage 7 Roman text kept in `dialogue.json`).
Gemma 4: job `baf59974ce0a4732b2e6d1fa01dce9fd` (`audio_llm`, chat, ur).

| Time | Whisper large-v3 (Roman) | gemma4:e4b (raw Roman) |
|------|--------------------------|------------------------|
| 2.2 | phir huye yeh bhi ajapan hogi yeh mamoo aasib to khola gaya hai | ferway le aap badi agarat ban liye |
| 3.5 | kya dekha us din dagaya banje nahi bane ka chaahiye ya tum ke jinde recha | kya undega o zindagi gaya ban jayene chahiye yaar tujhe nahi dere je ah louis le don saltar le |
| 12.8 | main bhalu raha hoon salatar ageer | (missed; next turn at 19.9 "and MLA 10 lo poora hai") |
| 35.8 | yogon kasta mein ambrawar me bhai kab ardha karne likke se hua hai | ye mera lastu number wali mei (at 35.9) |
| 42.0 | custom se rah ke kondor van custom inter aur popiapat plang | moston jo aaye kanbon one cluster nantar up pagge plan mahaage bahale naysa |
| 46.5 | ya akad hai yadhi nahi hai saath | (missed) |
| 52.1 | tumhe ke liye kahi bahut heber ho gayi hai | wayi ola bhai ko aadat karne ke liye kis liye muh abhi bhai ne varnasodhal kaise |
| 59.0 | a bhi raid never main aswatal bahut alasya hai | (missed; 61.0 "ye liye bahut zabar ho gaya bilkul na the the to kapatish") |
| 66.3, 71.7 | bada kahi bata / alag andar hai | (missed) |
| 91.1 | bas vaise unhen bida hoga nahi kiya kosa hai | koshish nahi liye nik nik ka perfect hai (86.3) |
| 101.2 | puran ke liye bata karte hain tum sare din jarak jamm hogi thi | bohs waise humne bada bada honda nahi kiya cost par service hai production and usko cost mein hi rakhne hain us liye hai ke computer hai ha |
| 108.8 | agar use bahut pas nahi kahange to unke liye ham ke tokted amarg ka paisa mere daman sprash karna aaya hai | (missed; 122.8 "Afsulillah Lekhi tumhara hai ke allah de aise kyun...") |
| 135.9, 139.0, 140.1 | prum mein kya nahi hai to jyara baad gaya hai / atim baba itha aap / bahut se man mil chahiye | koi nahi chhe ab manate ko laa chhe chhe bna kar wahan baba bob bob bob teen logo gaya shol chol taman k liye (141.8) |
| 143.0 | prabhav ke liye bahut achhi nahi ho gaya hai | (missed) |
| 148.7 | behtar side se do | (missed) |

Both are rough: the clip is fast Punjabi/Hinglish over a music bed. Neither
model gives a clean sentence. The difference:

* Whisper keeps more turns (18 vs 15), keeps time gaps, and flags low
  confidence (2 segments flagged) so Stage 7 can rescue them. Its Devanagari
  text romanised by qwen2.5:32b is closer to the spoken words in several
  places ("kya dekha", "tumhe ke liye kahi bahut ... ho gayi hai").
* Gemma 4 E4B returns Roman Urdu direct, has no word times and no confidence
  score, and drops or merges turns. It printed "MLA 10", "cost par service",
  "production" and "11 million" (in dialogue), so English terms survive.
* Speed: gemma transcribe 130.9 s (rtf 1.34) and 195.1 s (rtf 0.89) incl.
  model load; Whisper job transcribe 1113.6 s (degraded status; includes
  primary + rescue model load on CPU).

Decision: keep **Whisper large-v3** as the default provider
(`AI_ASR__PROVIDER=whisper`, code default, `.env` set back to whisper).
`audio_llm`/gemma4:e4b stays as the faster opt-in option, not the default.

## D36 - Supervisor run v5: kill hallucinations, restore guarantees (2026-12-21)

Start time: 2026-12-21 13:35 PST (America/Los_Angeles). Branch: `main` after merge
`360d7ff`. Supervisor: Buffy (one 3-hour run, no questions; defaults recorded here).

Baseline job: `1d9fa5d90c94444e8e4555668209b049` (53 min, audio_llm Qwen3-Omni-30B-A3B).
Defaults chosen:

* Replay the saved job artifacts first; do not assume the job is clean.
* Gating is allowed before the model call; flagged text is kept in the artifact.
* `bench/score.py` gets shared detector thresholds and a `--dry-run` mode.
* The 53-minute baseline clip cannot be rerun end to end on CPU inside this run
  (its Stage 7 alone took ~6.7 h); verification uses the short clip through the
  API plus replayed artifacts, and any unmeasured item is reported as unverified.
* A job (`a63dbbefff494ff7a2fa23f9e73c333b`) was already running Stage 7 on the
  old image at run start. It is left alone while code is edited; any rebuild
  decision is recorded when it is made.

### D36 result (end 2026-12-21 14:21 PST)

Final code is uncommitted on `main`. `pytest -q -o addopts="" tests`:
`214 passed, 1 skipped`. `bench/score.py --help` and `--dry-run` both exit 0
without weights.

| package | state | evidence |
| --- | --- | --- |
| WP0 detectors (`bench/score.py`) | merged | baseline job `1d9fa5d9...` replay: 8/8 known-bad segments caught; detector counts `{'sparse_text': 1, 'glossary_echo': 4, 'meta_text': 2, 'words_per_second': 5, 'repetition': 1}`; final job `e8a513b0...`: 0 detector matches |
| WP1 prompts (`src/llm/prompts.py`) | merged | new tests assert no `Hostinger`, `VMA`, `Virtual Scribe`, `cost effective`, `domain` in default prompts; glossary still injected; container check `'Hostinger' in AUDIO_LLM_TRANSCRIBE_SYSTEM` = False |
| WP2 audio_llm guards (`audio_llm.py`, `transcribe.py`, `settings.py`) | merged | fake-server tests: known-bad texts flagged/gated (8/8), clean control unflagged, 0.7 s sliver and silent clip gated before send; replay of baseline: 8 texts flagged, 12 clips <1.5 s gated; final job transcribe: 3 clips sent, 0 gated, 0 flagged |
| WP3 romanisation validation (`llm_postprocess.py`) | merged | tests: Urdu echo -> rule kept, Roman answer -> llm kept, foreign script -> rule kept; baseline replay of the 5 native-script turns (prompt listed 3) -> 0 native left, sources llm 185 / rule 5; final job sources llm 3 / rule 0 |
| WP4 minutes safety (`llm_postprocess.py`, `prompts.py`) | merged | test with flagged Hostinger turn drops 2 decisions + 2 actions and leaves no Hostinger in mom.json; audio_llm caution appears even at 0 flagged; fallback test still passes; baseline mom replay: Hostinger removed (4 flagged words redacted); final job mom has Caution prefix |
| WP5 diarization guard (`diarize.py`, `settings.py`, schema) | merged | unit tests for tiny merge, low-cohesion merge, low-cohesion keep, max_speakers bound, new schema fields; **replay only** on saved `1d9fa` artifact: speakers 8 -> 6, overlap windows 10 -> 9, overlap turns 20 -> 18; suppressed SPK_03 (tiny, 1.2 s) and SPK_02 (cohesion 0.2562, similarity 0.434); SPK_05 kept (cohesion 0.4557, nearest 0.2375 < 0.30) |
| WP6 defaults + verification | merged | production `docker-compose.cpu.yml` still defaults `ASR_PROVIDER=whisper`; omni-test/single keep `audio_llm` plus guard env; single image rebuilt; final job `e8a513b0d5ce4eef9c6ce89d587ad8c2` through `POST /api/v1/jobs` succeeded end to end |

Before/after on baseline job `1d9fa5d90c94444e8e4555668209b049` (53 min; old
artifacts replayed with the new pure guards, NOT a fresh 53-min run):

| metric | before (saved artifact) | after (replayed guards) |
| --- | --- | --- |
| known-bad segments caught | 0/8 (0 flagged) | 8/8 (4 gated by <1.5 s + 4 flagged; replay flags all 8 texts, 12 clips <1.5 s gated) |
| flagged turns | 0/190 | 8/190 in text replay (live run would gate 12 clips first) |
| native-script turns in dialogue | 5 (T0057, T0074, T0124, T0132, T0164) | 0 |
| romanisation sources | llm 189 / rule 1 | llm 185 / rule 5 |
| overlapping turns (dialogue simultaneous) | 71 | not recomputed on the saved dialogue |
| diarization overlap windows / overlap turns | 10 / 20 | 9 / 18 (replay) |
| speakers detected | 8 | 6 (replay) |
| Hostinger mentions transcript / mom.json | 6 / 1 | 6 (flagged, kept verbatim) / 0 |
| mom.json | present, summary, 0 actions | present, summary, 0 actions |

Final real job `e8a513b0d5ce4eef9c6ce89d587ad8c2` (perfume clip, 59.7 s, 1 speaker):
stages ingest/denoise/diarize/separate/assemble/transcribe succeeded; llm_postprocess
`degraded` only because the audio_llm caution warning was attached (expected: no
confidence scores). 3 turns, 0 gated, 0 flagged, 0 native-script turns, sources
llm 3; Hostinger transcript/mom 0/0; mom present with summary and Caution prefix,
0 decisions, 0 action items. Diarize: 1 speaker, cohesion 0.636, 0 overlaps.
Total API job time ~4 min (models warm). Single-container start initially failed
with `/usr/bin/env: 'bash\r'`; `scripts/run_allinone.sh` was converted to LF and
the image rebuilt; health then returned `{"status":"ok"}`.

Still wrong / not verified:

* The 53-minute baseline clip was not rerun end to end (its Stage 7 alone took
  ~6.7 h before); WP2/WP3/WP4/WP5 before/after numbers on it are artifact replays.
* WP5 replay reduces 8 speakers to 6, not 4. SPK_05 stays because its nearest
  voice is only 0.24 similar. No ground-truth speaker count or transcript exists.
* No real job yet produced a cited action item (both short clip and baseline have
  0 action items), so the citation path is covered by unit tests only.
* The baseline job had 5 native-script turns, not the 3 listed in the brief.
* Changes are uncommitted; nothing was pushed.

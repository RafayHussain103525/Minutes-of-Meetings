"""Stage 7 - timeline merge, Roman Urdu romanisation and Minutes of Meeting.

Two strict-schema LLM passes against the local model server:

1. contextual repair + transliteration into Roman Urdu/Punjabi, preserving
   English business terms and every number;
2. Minutes of Meeting (summary, decisions, actions, figures).

The merge itself is deterministic Python: the LLM never decides who spoke
when. Long meetings are map-reduced (digest per chunk, then minutes) instead of
silently truncating the transcript.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

from config.settings import Settings
from src.llm.client import LLMClient, LLMError, LLMUnavailableError
from src.llm.prompts import (
    DIGEST_SYSTEM,
    MINUTES_SYSTEM,
    ROMANISATION_SYSTEM,
    build_digest_prompt,
    build_minutes_prompt,
    build_romanisation_prompt,
    merge_glossary,
)
from src.schemas.common import StageName
from src.schemas.llm import DialogueDigest, RomanisedBlock
from src.schemas.mom import MinutesOfMeeting
from src.schemas.transcript import DialogueTurn, MergedDialogue, RawTranscript
from src.stages.base import BaseStage, StageError
from src.stages.transcribe import foreign_script_chars
from src.utils.language import (
    LanguageProfile,
    language_instruction,
    language_note,
    resolve_language,
)
from src.utils.romanise import to_roman

_MAX_SIMULTANEOUS_GAP_S = 0.05
# Above this share of flagged turns the minutes are built mostly from output the
# ASR itself did not trust (the test clip's music bed did exactly that). The
# artifact then says so at the top instead of reading like a clean summary.
_MOSTLY_LOW_CONFIDENCE_SHARE = 0.5


_NATIVE_SCRIPT_RE = re.compile(
    r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF\u0900-\u097F]"
)
_MINUTES_STOPWORDS = frozenset(
    {
        "that", "this", "with", "have", "from", "they", "will", "your", "what",
        "when", "where", "which", "there", "their", "about", "would", "could",
        "should", "them", "then", "than", "into", "only", "also", "very", "much",
        "some", "more", "most", "such", "make", "made", "does", "done", "here",
        "just", "like", "been", "were", "please", "provide", "yours", "okay", "have",
    }
)
_WORD_RE = re.compile(r"[A-Za-z]{4,}")


def is_latin_text(text: str) -> bool:
    """True only when the text has no native (Urdu/Devanagari) or foreign script."""
    value = (text or "").strip()
    if not value:
        return False
    return not _NATIVE_SCRIPT_RE.search(value) and not foreign_script_chars(value)


def confidence_note(flagged: int, total: int, *, unverified: bool = False) -> str:
    """One-line warning for the top of the summary, or an empty string.

    Whisper supplies real confidence signals, so the warning fires only when at
    least half the turns are flagged. The audio_llm provider has no confidence
    score at all: every turn is unverified, so the caution fires even when
    ``flagged`` is 0.
    """
    if total <= 0:
        return ""
    if flagged / total >= _MOSTLY_LOW_CONFIDENCE_SHARE:
        return (
            f"Warning: {flagged} of {total} transcript turns were flagged as unreliable "
            "ASR output. The minutes below are unverified."
        )
    if unverified:
        detail = (
            f" Warning: {flagged} of {total} transcript turns were flagged as unreliable "
            "ASR output."
            if flagged
            else ""
        )
        return (
            "Caution: the transcript was produced by an audio LLM without confidence "
            f"scores; treat statements as unverified.{detail}"
        )
    return ""


def is_unverified_provider(raw: RawTranscript, settings: Settings | None = None) -> bool:
    """audio_llm returns text only, with no real confidence measurement."""
    if str(raw.asr_model or "").startswith("audio_llm:"):
        return True
    return bool(settings is not None and settings.asr.provider == "audio_llm")


def sanitize_minutes(
    mom: MinutesOfMeeting, turns: Sequence[DialogueTurn]
) -> tuple[MinutesOfMeeting, dict[str, float]]:
    """Drop uncited or flagged-turn decisions/actions from the minutes.

    The schema already asks the model for ``turn_ids``; this is the deterministic
    backstop so a flagged hallucination cannot become a decision just because
    the model repeated it.
    """
    by_id = {turn.turn_id: turn for turn in turns}
    flagged = [turn for turn in turns if turn.low_confidence]
    forbidden: set[str] = set()
    for turn in flagged:
        for word in _WORD_RE.findall(turn.text_native or ""):
            lowered = word.lower()
            if lowered not in _MINUTES_STOPWORDS:
                forbidden.add(lowered)
    patterns = [
        re.compile(rf"\b{re.escape(word)}\b", re.IGNORECASE) for word in sorted(forbidden)
    ]
    redactions = 0

    def scrub(value: str | None) -> str | None:
        nonlocal redactions
        if not value:
            return value
        cleaned = value
        for pattern in patterns:
            cleaned, count = pattern.subn("[unverified]", cleaned)
            redactions += count
        return cleaned

    def has_flagged_word(*values: str | None) -> bool:
        joined = " ".join(value or "" for value in values)
        return any(pattern.search(joined) for pattern in patterns)

    decisions = []
    actions = []
    dropped_decisions = 0
    dropped_actions = 0

    def valid_ids(ids: Sequence[str]) -> list[str]:
        return [turn_id for turn_id in ids if turn_id in by_id]

    for decision in mom.decisions:
        cited = valid_ids(decision.turn_ids)
        if (
            not cited
            or any(by_id[turn_id].low_confidence for turn_id in cited)
            or has_flagged_word(decision.decision, decision.rationale)
        ):
            dropped_decisions += 1
            continue
        decisions.append(
            decision.model_copy(
                update={
                    "turn_ids": cited,
                    "decision": scrub(decision.decision) or decision.decision,
                    "rationale": scrub(decision.rationale),
                }
            )
        )
    for action in mom.action_items:
        cited = valid_ids(action.turn_ids)
        if (
            not cited
            or any(by_id[turn_id].low_confidence for turn_id in cited)
            or has_flagged_word(action.task, action.context)
        ):
            dropped_actions += 1
            continue
        actions.append(
            action.model_copy(
                update={
                    "turn_ids": cited,
                    "task": scrub(action.task) or action.task,
                    "context": scrub(action.context),
                }
            )
        )
    figures = [
        figure.model_copy(
            update={
                "label": scrub(figure.label) or figure.label,
                "value": scrub(figure.value) or figure.value,
                "context": scrub(figure.context),
            }
        )
        for figure in mom.key_figures
        if not has_flagged_word(figure.label, figure.value, figure.context)
    ]
    clean_title = scrub(mom.title) or mom.title
    clean_summary = scrub(mom.executive_summary) or mom.executive_summary
    clean_agenda = [scrub(item) or item for item in mom.agenda]
    clean_questions = [scrub(item) or item for item in mom.open_questions]
    clean_notes = scrub(mom.language_notes)
    metrics: dict[str, float] = {}
    if dropped_decisions:
        metrics["minutes_decisions_dropped"] = float(dropped_decisions)
    if dropped_actions:
        metrics["minutes_actions_dropped"] = float(dropped_actions)
    if redactions:
        metrics["minutes_flagged_words_redacted"] = float(redactions)
    return mom.model_copy(
        update={
            "title": clean_title,
            "executive_summary": clean_summary,
            "agenda": clean_agenda,
            "open_questions": clean_questions,
            "language_notes": clean_notes,
            "decisions": decisions,
            "action_items": actions,
            "key_figures": figures,
        }
    ), metrics


def _clock(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def merge_timeline(raw: RawTranscript) -> tuple[list[DialogueTurn], int]:
    """Flatten per-speaker tracks into one chronological, flagged dialogue."""
    turns: list[DialogueTurn] = [
        DialogueTurn(
            turn_id="T0000",
            start=segment.start,
            end=segment.end,
            speaker_id=track.speaker_id,
            text_native=segment.text,
            avg_logprob=segment.avg_logprob,
            low_confidence=segment.low_confidence,
        )
        for track in raw.tracks
        for segment in track.segments
    ]
    turns.sort(key=lambda turn: (turn.start, turn.end, turn.speaker_id))
    turns = [
        turn.model_copy(update={"turn_id": f"T{index:04d}"})
        for index, turn in enumerate(turns, start=1)
    ]

    for index, turn in enumerate(turns):
        cursor = index + 1
        flagged = False
        while cursor < len(turns) and turns[cursor].start < turn.end - _MAX_SIMULTANEOUS_GAP_S:
            other = turns[cursor]
            if other.start < turn.end and turn.start < other.end:
                turns[cursor] = other.model_copy(update={"simultaneous": True})
                flagged = True
            cursor += 1
        if flagged:
            turns[index] = turn.model_copy(update={"simultaneous": True})
    simultaneous = sum(1 for turn in turns if turn.simultaneous)
    return turns, simultaneous


def estimate_tokens(text: str) -> int:
    """Rough token count for a prompt (~4 characters per token)."""
    return max(1, len(text) // 4) if text else 0


def chunk_turns(
    turns: Sequence[DialogueTurn], max_chars: int, max_turns: int = 0
) -> list[list[DialogueTurn]]:
    """Greedy chunking on character and turn budgets; keeps turn order intact.

    ``max_turns`` caps one pass-1 call at a fixed number of turns so a 2-hour
    meeting (~1,000 turns) never asks for a JSON answer that truncates.
    """
    if max_chars <= 0 and max_turns <= 0:
        return [list(turns)]
    chunks: list[list[DialogueTurn]] = []
    current: list[DialogueTurn] = []
    size = 0
    for turn in turns:
        cost = len(turn.text_native) + len(turn.turn_id) + 40
        over_chars = max_chars > 0 and current and size + cost > max_chars
        over_turns = max_turns > 0 and len(current) >= max_turns
        if over_chars or over_turns:
            chunks.append(current)
            current = []
            size = 0
        current.append(turn)
        size += cost
    if current:
        chunks.append(current)
    return chunks


def romanise_turns(turns: Sequence[DialogueTurn]) -> list[DialogueTurn]:
    """Fill text_roman with the deterministic transliterator (no model needed).

    Latin-script turns pass through unchanged, so English business terms and an
    already-romanised decode are not damaged. The LLM pass may overwrite this
    text later; this baseline is what the transcript shows when it cannot.
    """
    return [
        turn.model_copy(
            update={"text_roman": to_roman(turn.text_native), "text_roman_source": "rule"}
        )
        for turn in turns
    ]


def format_dialogue(turns: Sequence[DialogueTurn]) -> str:
    lines = []
    for turn in turns:
        text = turn.text_roman or turn.text_native
        marker = " [overlap]" if turn.simultaneous else ""
        lines.append(f"{_clock(turn.start)} {turn.speaker_id}:{marker} {text}")
    return "\n".join(lines)


class LLMPostprocessStage(BaseStage):
    name = StageName.LLM_POSTPROCESS
    artifact_name = "mom.json"
    # The model lives in the vLLM/Ollama server; this process only speaks HTTP.
    requires_gpu = False

    def execute(self) -> MinutesOfMeeting:
        settings = self.ctx.settings
        raw = self.ctx.load_artifact("raw_transcript.json", RawTranscript)
        turns, simultaneous = merge_timeline(raw)
        if not turns:
            raise StageError("no transcript turns to post-process")
        # Baseline romanisation happens before any network call, so the
        # transcript is readable even when no model server exists.
        turns = romanise_turns(turns)

        # Persist the native-script dialogue first: an LLM failure then still
        # leaves a usable, contract-valid transcript behind.
        self.ctx.save_artifact("dialogue.json", self._dialogue(raw, turns))
        low_confidence = sum(1 for turn in turns if turn.low_confidence)
        unverified = is_unverified_provider(raw, settings)
        self.metrics.update(
            turns=float(len(turns)),
            simultaneous_turns=float(simultaneous),
            low_confidence_turns=float(low_confidence),
            low_confidence_share=round(low_confidence / len(turns), 3),
            rule_romanised_turns=float(sum(1 for turn in turns if turn.text_roman)),
            unverified_provider=1.0 if unverified else 0.0,
        )
        note = confidence_note(low_confidence, len(turns), unverified=unverified)
        # If ASR flagged most of the transcript, the LLM is writing minutes from
        # noise. Say so on the artifact instead of letting the summary read as fact.
        if note:
            self.warn(note)

        cfg = settings.llm
        glossary = merge_glossary(raw.hotwords, settings.asr.domain_glossary)
        self.metrics["glossary_terms"] = float(len(glossary))
        try:
            with self._client() as client:
                # Say exactly why the model cannot answer before spending two
                # long passes: server down, or model name that was never pulled.
                self._require_model(client)
                romanised = self._romanise(client, turns, glossary)
                mom = self._minutes(client, romanised, raw, glossary)
                mom, dropped = sanitize_minutes(mom, romanised)
                self.metrics.update(dropped)
                if dropped:
                    self.warn(
                        "minutes safety: "
                        + ", ".join(f"{key}={int(value)}" for key, value in dropped.items())
                    )
                self._record_generation(client)
                # Free the model (keep_alive 0): it must not hold host RAM while
                # the next job's ASR runs.
                unload = getattr(client, "unload", None)
                if unload is not None and unload():
                    self.metrics["llm_unloaded"] = 1.0
        except (LLMUnavailableError, LLMError) as exc:
            self.log.error(
                "llm.postprocess_failed",
                backend=cfg.backend,
                provider=cfg.provider,
                base_url=cfg.base_url,
                model=cfg.model,
                error=str(exc),
            )
            if not cfg.skip_on_unavailable:
                raise StageError(f"LLM post-processing failed: {exc}") from exc
            self.warn(
                f"local LLM unavailable ({exc}); transcript romanised by the built-in "
                "rule-based transliterator, no minutes generated"
            )
            self.metrics["romanisation_source"] = 0.0
            self.metrics["llm_used"] = 0.0
            return self._fallback_mom(raw, turns, note)

        self.metrics["romanisation_source"] = 1.0
        self.metrics["llm_used"] = 1.0
        mom = _with_participants(mom, romanised)
        self.ctx.save_artifact("dialogue.json", self._dialogue(raw, romanised))
        if note:
            mom = mom.model_copy(
                update={
                    "executive_summary": f"{note} {mom.executive_summary}".strip(),
                    "language_notes": " ".join(
                        part
                        for part in (note, mom.language_notes)
                        if part
                    ),
                }
            )
        backend = "ort_genai" if settings.llm.backend == "ort_genai" else settings.llm.provider
        model = (
            settings.llm.genai_model_dir.name
            if settings.llm.backend == "ort_genai" and settings.llm.genai_model_dir
            else settings.llm.model
        )
        self.metrics["llm_backend"] = 1.0 if backend == "ort_genai" else 0.0
        return mom.model_copy(update={"generated_by": f"{backend}:{model}"})

    # -- model availability --------------------------------------------------
    def _require_model(self, client: LLMClient) -> None:
        """Probe /api/tags and fail fast with the real reason.

        The old behaviour was to send a chat call and let a 404 "model not
        found" surface 900 s later as a generic transport error, which is why
        the minutes were missing with no clear cause.
        """
        if not hasattr(client, "probe"):
            return
        info = client.probe()
        status = info.get("status")
        self.metrics["llm_probe_ok"] = 1.0 if status == "ok" else 0.0
        if status == "ok":
            self.log.info("llm.probe", status=status, model=info.get("requested"))
            return
        if status == "model_missing":
            message = (
                f"model server at {info.get('base_url') or self.ctx.settings.llm.base_url} "
                f"is running but the model is not pulled: requested "
                f"{info.get('requested')!r}, available {info.get('available')}"
            )
        elif status == "server_unreachable":
            message = (
                f"model server is not running at "
                f"{info.get('base_url') or self.ctx.settings.llm.base_url}: {info.get('error')}"
            )
        else:
            message = f"model server error: {info}"
        self.log.error("llm.probe_failed", status=status, detail=message)
        raise LLMUnavailableError(message)

    def _record_generation(self, client: LLMClient) -> None:
        """Store the measured generation rate so chunk and timeout sizes are
        chosen from numbers, not from a guess."""
        rate = getattr(client, "tokens_per_second", 0.0)
        stats = getattr(client, "stats", {})
        self.metrics["llm_calls"] = float(stats.get("calls", 0.0))
        self.metrics["llm_tokens"] = float(stats.get("tokens", 0.0))
        self.metrics["llm_generation_s"] = round(float(stats.get("generation_s", 0.0)), 2)
        self.metrics["llm_tokens_per_s"] = float(rate)
        self.log.info("llm.generation_rate", tokens_per_s=rate, **{
            "tokens": stats.get("tokens", 0.0), "seconds": stats.get("generation_s", 0.0)
        })

    # -- client -------------------------------------------------------------
    def _client(self):
        """Ollama/OpenAI-compatible HTTP, or the in-process ORT GenAI model."""
        cfg = self.ctx.settings.llm
        if cfg.backend == "ort_genai":
            from src.llm.genai import GenAIClient

            return GenAIClient(cfg)
        return LLMClient(cfg)

    # -- dialogue -----------------------------------------------------------
    def _dialogue(self, raw: RawTranscript, turns: Sequence[DialogueTurn]) -> MergedDialogue:
        return MergedDialogue(
            audio_path=raw.audio_path,
            duration_s=raw.duration_s,
            speakers=sorted({turn.speaker_id for turn in turns}),
            turns=list(turns),
            overlap_turns=sum(1 for turn in turns if turn.simultaneous),
            low_confidence_turns=sum(1 for turn in turns if turn.low_confidence),
        )

    # -- pass 1 -------------------------------------------------------------
    def _romanisation_system(self, glossary: Sequence[str]) -> str:
        glossary_block = (
            "\nExpected domain terms (use only if actually spoken): "
            + ", ".join(glossary[:200])
            if glossary
            else ""
        )
        return ROMANISATION_SYSTEM.format(glossary_block=glossary_block)

    def _minutes_system(self, glossary: Sequence[str]) -> str:
        glossary_block = (
            "\nDomain terms (spell exactly as written when they appear): "
            + ", ".join(glossary[:200])
            if glossary
            else ""
        )
        return MINUTES_SYSTEM.format(glossary_block=glossary_block)

    def _romanise(
        self,
        client: LLMClient,
        turns: Sequence[DialogueTurn],
        glossary: Sequence[str],
    ) -> list[DialogueTurn]:
        cfg = self.ctx.settings.llm
        romanised: dict[str, str] = {}
        budget = cfg.romanisation_max_chars or cfg.max_chars_per_chunk
        if cfg.max_tokens > 0:
            # Pass 1 echoes the full text back inside JSON: keep the expected
            # answer below ~65% of max_tokens so a long chunk never truncates
            # and turns into an endless schema-reminder retry.
            token_cap = max(600, int(cfg.max_tokens * 0.65 / 0.7))
            budget = min(budget, token_cap) if budget > 0 else token_cap
        chunks = chunk_turns(
            turns,
            budget,
            max_turns=cfg.romanisation_turns_per_batch,
        )
        failed_turns = 0
        rejected_turns = 0

        def process(chunk: Sequence[DialogueTurn]) -> None:
            nonlocal failed_turns, rejected_turns
            if not chunk:
                return
            # Pass 1 must not think: Qwen3's reasoning trace turns a strict
            # JSON answer into minutes of tokens at CPU speed.
            try:
                block = client.chat_json(
                    self._romanisation_system(glossary),
                    build_romanisation_prompt(chunk, glossary),
                    RomanisedBlock,
                    think=False,
                )
            except LLMUnavailableError:
                raise
            except LLMError as exc:
                if len(chunk) > 1:
                    # One hard batch must not discard the whole multi-hour
                    # romanisation pass: split it and retry the halves.
                    self.log.warning(
                        "llm.romanisation_split",
                        turns=len(chunk),
                        error=str(exc),
                    )
                    middle = len(chunk) // 2
                    process(chunk[:middle])
                    process(chunk[middle:])
                    return
                failed_turns += 1
                self.warn(
                    f"turn {chunk[0].turn_id} could not be romanised by the model "
                    f"({exc}); native text preserved"
                )
                return
            for item in block.turns:
                candidate = (item.text_roman or "").strip()
                # WP3: accept the model's romanisation only when it is actually
                # Roman/Latin script. A model echo of Urdu/Devanagari must never
                # overwrite the correct rule romanisation already on the turn.
                if candidate and is_latin_text(candidate):
                    romanised[item.turn_id] = to_roman(candidate)
                elif candidate:
                    rejected_turns += 1
                    self.log.warning(
                        "llm.romanisation_rejected",
                        turn_id=item.turn_id,
                        reason="native_or_foreign_script",
                    )

        for index, chunk in enumerate(chunks, start=1):
            process(chunk)
            self.log.info(
                "llm.romanised",
                chunk=index,
                chunks=len(chunks),
                turns=len(chunk),
            )
        missing = [turn.turn_id for turn in turns if not romanised.get(turn.turn_id)]
        if missing:
            self.warn(
                f"{len(missing)} turn(s) were not romanised by the model; rule romanisation kept"
            )
        self.metrics["romanisation_chunks"] = float(len(chunks))
        if failed_turns:
            self.metrics["romanisation_failed_turns"] = float(failed_turns)
        accepted = sum(1 for turn in turns if romanised.get(turn.turn_id))
        self.metrics["romanisation_llm_accepted"] = float(accepted)
        self.metrics["romanisation_llm_rejected"] = float(rejected_turns)
        self.metrics["romanisation_rule_kept"] = float(len(turns) - accepted)
        if rejected_turns:
            self.warn(
                f"{rejected_turns} turn(s) from the model echoed native or foreign script; "
                "rule romanisation kept instead"
            )
        return [
            turn.model_copy(
                update={
                    "text_roman": romanised.get(turn.turn_id) or turn.text_roman,
                    "text_roman_source": "llm"
                    if romanised.get(turn.turn_id)
                    else turn.text_roman_source,
                }
            )
            for turn in turns
        ]

    # -- pass 2 -------------------------------------------------------------
    def _minutes(
        self,
        client: LLMClient,
        turns: Sequence[DialogueTurn],
        raw: RawTranscript,
        glossary: Sequence[str] = (),
    ) -> MinutesOfMeeting:
        cfg = self.ctx.settings.llm
        flagged = sum(1 for turn in turns if turn.low_confidence)
        # Flagged turns stay in dialogue.json, but the minutes writer only sees
        # the turns that passed the quality gate (or all turns if none did).
        unflagged = [turn for turn in turns if not turn.low_confidence]
        minutes_turns = unflagged if unflagged else list(turns)
        self.metrics["minutes_input_turns"] = float(len(minutes_turns))
        self.metrics["minutes_excluded_flagged_turns"] = float(len(turns) - len(minutes_turns))
        text = format_dialogue(minutes_turns)
        # The speakers' language decides the language of the minutes. The old
        # prompt said "write in clear English", so an Urdu meeting was answered
        # in English. Detection reads the native text, which survives romanisation.
        profile = resolve_language(
            [turn.text_native for turn in turns], cfg.output_language
        )
        self.metrics["minutes_language"] = profile.metric_id
        self.log.info("llm.minutes_language", code=profile.code, detail=profile.describe())
        instruction = language_instruction(profile)
        unverified = is_unverified_provider(raw, self.ctx.settings)
        metadata = (
            f"duration={raw.duration_s:.0f}s, speakers={len({t.speaker_id for t in turns})}, "
            f"asr={raw.asr_model}, asr_language={raw.language or 'unknown'}, "
            f"low_confidence_turns={flagged}/{len(turns)}"
            + (", transcript_unverified=audio_llm_has_no_confidence_scores" if unverified else "")
        )
        prompt_tokens = estimate_tokens(text)
        self.metrics["minutes_input_tokens_est"] = float(prompt_tokens)
        limit = self._single_pass_limit(cfg)
        if cfg.minutes_single_pass_max_tokens > 0:
            single_pass = limit <= 0 or prompt_tokens <= limit
        else:
            single_pass = len(text) <= cfg.max_chars_per_chunk * 3 and (
                limit <= 0 or prompt_tokens <= limit
            )
        if single_pass:
            self.metrics["minutes_single_pass"] = 1.0
            mom = client.chat_json(
                self._minutes_system(glossary),
                build_minutes_prompt(text, metadata, instruction, glossary),
                MinutesOfMeeting,
                think=cfg.minutes_think,
            )
            return _with_language_note(mom, profile)

        self.metrics["minutes_single_pass"] = 0.0
        digests = self._digest(client, minutes_turns)
        digests = self._reduce_digests(client, digests, limit)
        condensed = self._format_digests(digests)
        self.metrics["digest_chunks"] = float(len(digests))
        mom = client.chat_json(
            self._minutes_system(glossary),
            build_minutes_prompt(
                condensed,
                f"{metadata}\n(source: digests of a long meeting, in order)",
                instruction,
                glossary,
            ),
            MinutesOfMeeting,
            think=cfg.minutes_think,
        )
        return _with_language_note(mom, profile)

    @staticmethod
    def _single_pass_limit(cfg: Any) -> int:
        """Token budget for one minutes call, bounded by the context window."""
        context_limit = 0
        if getattr(cfg, "num_ctx", 0) > 0:
            context_limit = max(512, cfg.num_ctx - cfg.max_tokens - 2_048)
        if cfg.minutes_single_pass_max_tokens > 0:
            limit = cfg.minutes_single_pass_max_tokens
            return min(limit, context_limit) if context_limit else limit
        return context_limit

    @staticmethod
    def _format_digests(digests: Sequence[DialogueDigest]) -> str:
        return "\n\n".join(
            f"Chunk {index}: {digest.summary}\n"
            f"Decisions: {digest.decisions}\n"
            f"Actions: {digest.action_items}\n"
            f"Figures: {digest.figures}\n"
            f"Open questions: {digest.open_questions}"
            for index, digest in enumerate(digests, start=1)
        )

    def _reduce_digests(
        self, client: LLMClient, digests: list[DialogueDigest], limit: int
    ) -> list[DialogueDigest]:
        """Merge digests in batches until they fit one minutes prompt.

        A 6-hour meeting produces dozens of chunk digests, which already fit;
        a multi-day recording keeps reducing in rounds instead of overflowing
        the context window or silently dropping later chunks.
        """
        cfg = self.ctx.settings.llm
        if limit <= 0 or len(digests) <= 1:
            return digests
        rounds = 0
        chunk_chars = max(2_000, cfg.max_chars_per_chunk)
        while len(digests) > 1 and estimate_tokens(self._format_digests(digests)) > limit:
            groups: list[list[DialogueDigest]] = []
            current: list[DialogueDigest] = []
            size = 0
            for digest in digests:
                cost = len(digest.model_dump_json())
                if current and size + cost > chunk_chars:
                    groups.append(current)
                    current = []
                    size = 0
                current.append(digest)
                size += cost
            if current:
                groups.append(current)
            if len(groups) >= len(digests):
                break
            merged: list[DialogueDigest] = []
            for index, group in enumerate(groups, start=1):
                if len(group) == 1:
                    merged.append(group[0])
                    continue
                merged.append(
                    client.chat_json(
                        DIGEST_SYSTEM,
                        build_digest_prompt(
                            self._format_digests(group), index, len(groups)
                        ),
                        DialogueDigest,
                        think=False,
                    )
                )
            digests = merged
            rounds += 1
        if rounds:
            self.metrics["digest_reduce_rounds"] = float(rounds)
        return digests

    def _digest(
        self, client: LLMClient, turns: Sequence[DialogueTurn]
    ) -> list[DialogueDigest]:
        cfg = self.ctx.settings.llm
        chunks = chunk_turns(turns, cfg.max_chars_per_chunk)
        digests: list[DialogueDigest] = []
        for index, chunk in enumerate(chunks, start=1):
            digests.append(
                client.chat_json(
                    DIGEST_SYSTEM,
                    build_digest_prompt(format_dialogue(chunk), index, len(chunks)),
                    DialogueDigest,
                    think=False,
                )
            )
        return digests

    # -- regenerate only Stage 7 for a finished job -------------------------
    def _fallback_mom(
        self, raw: RawTranscript, turns: Sequence[DialogueTurn], note: str = ""
    ) -> MinutesOfMeeting:
        stem = Path(raw.audio_path).stem
        summary = (
            "The local LLM was unavailable, so no summary was generated. "
            "The transcript was romanised into Latin script by the built-in "
            "rule-based transliterator (no model), and the verbatim native-script "
            "text is kept alongside it in dialogue.json."
        )
        return MinutesOfMeeting(
            title=f"Meeting {stem}",
            participants=sorted({turn.speaker_id for turn in turns}),
            executive_summary=f"{note} {summary}".strip() if note else summary,
            language_notes=(
                "Rule-based romanisation only (text_roman_source=\"rule\"); minutes "
                "were skipped. Rerun the job with the LLM server available to "
                "regenerate both."
            ),
        )


def _with_language_note(
    mom: MinutesOfMeeting, profile: LanguageProfile
) -> MinutesOfMeeting:
    """Record the detected language on the artifact, next to any other note."""
    notes = " ".join(part for part in (language_note(profile), mom.language_notes) if part)
    return mom.model_copy(update={"language_notes": notes})


def _with_participants(mom: MinutesOfMeeting, turns: Sequence[DialogueTurn]) -> MinutesOfMeeting:
    """Fill participants from the dialogue when the model left them empty.

    Who spoke is a fact in ``dialogue.json``, not something to ask a model for.
    """
    if mom.participants:
        return mom
    speakers = sorted({turn.speaker_id for turn in turns})
    return mom.model_copy(update={"participants": speakers})


class _JobDirContext:
    """Just enough PipelineContext for Stage 7 to run outside a pipeline."""

    def __init__(self, settings: Settings, job_dir: Path) -> None:
        self.settings = settings
        self.job_dir = Path(job_dir)
        self.job_id = self.job_dir.name

    def load_artifact(self, name: str, model: Any) -> Any:
        return model.model_validate_json((self.job_dir / name).read_text(encoding="utf-8"))

    def save_artifact(self, name: str, artifact: Any) -> None:
        (self.job_dir / name).write_text(artifact.model_dump_json(indent=2), encoding="utf-8")


def regenerate_minutes(
    job_dir: Path, settings: Settings
) -> tuple[MinutesOfMeeting, dict[str, float], list[str]]:
    """Write minutes again from an existing ``dialogue.json``.

    A full rerun costs ~20 minutes of ASR to change nothing in the audio; the
    only input the minutes need is the dialogue. Raises ``LLMError`` when the
    model server is down or the model is not pulled, so the caller can say so.
    """
    job_dir = Path(job_dir)
    dialogue = MergedDialogue.model_validate_json(
        (job_dir / "dialogue.json").read_text(encoding="utf-8")
    )
    raw = RawTranscript.model_validate_json(
        (job_dir / "raw_transcript.json").read_text(encoding="utf-8")
    )
    turns = list(dialogue.turns)
    if not turns:
        raise StageError("dialogue.json holds no turns")
    flagged = sum(1 for turn in turns if turn.low_confidence)
    note = confidence_note(
        flagged, len(turns), unverified=is_unverified_provider(raw, settings)
    )
    stage = LLMPostprocessStage(_JobDirContext(settings, job_dir))
    with stage._client() as client:
        stage._require_model(client)
        mom = stage._minutes(
            client,
            turns,
            raw,
            merge_glossary(raw.hotwords, settings.asr.domain_glossary),
        )
        mom, dropped = sanitize_minutes(mom, turns)
        stage.metrics.update(dropped)
        if dropped:
            stage.warn(
                "minutes safety: "
                + ", ".join(f"{key}={int(value)}" for key, value in dropped.items())
            )
        stage._record_generation(client)
        client.unload()
    mom = _with_participants(mom, turns)
    if note:
        mom = mom.model_copy(
            update={
                "executive_summary": f"{note} {mom.executive_summary}".strip(),
                "language_notes": " ".join(part for part in (note, mom.language_notes) if part),
            }
        )
    backend = "ort_genai" if settings.llm.backend == "ort_genai" else settings.llm.provider
    model = (
        settings.llm.genai_model_dir.name
        if settings.llm.backend == "ort_genai" and settings.llm.genai_model_dir
        else settings.llm.model
    )
    mom = mom.model_copy(update={"generated_by": f"{backend}:{model}"})
    (job_dir / "mom.json").write_text(mom.model_dump_json(indent=2), encoding="utf-8")
    return mom, stage.metrics, stage.warnings

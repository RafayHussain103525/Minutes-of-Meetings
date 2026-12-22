"""Stage 3 - global forward pass: VAD, diarization, overlaps, voiceprints.

One pass over the cleaned audio produces:

* ``turns``           - who spoke when, canonical ``SPK_01`` ids
* ``exclusive_turns`` - pyannote 4's one-speaker-per-second view (alignment)
* ``overlaps``        - exact windows with >= 2 active speakers (Stage 4 input)
* ``voiceprints``     - WeSpeaker ResNet34 centroids (ONNX Runtime)

The meeting path is ``AI_DIARIZATION__BACKEND=pyannote_community1``: the local
``pyannote/speaker-diarization-community-1`` weights (pyannote.audio 4.x) run
from disk with ``torch.set_num_threads(12)``, then the pyannote model is
unloaded and WeSpeaker ResNet34-LM on ONNX Runtime builds the voiceprints. Two
heavy models, never resident together. ``vad_ecapa`` remains as the
single-stream fallback and is not used by the CPU compose file.

The pure helpers at module level are unit tested without any model weights.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from config.settings import DiarizationSettings
from src.schemas.common import StageName
from src.schemas.diarization import (
    DiarizationResult,
    DiarizationTurn,
    OverlapWindow,
    SpeakerProfile,
    Voiceprint,
)
from src.runtime.features import fbank
from src.runtime.ort_session import ORTModelMissingError, create_cpu_session
from src.schemas.media import DenoiseResult
from src.stages.base import BaseStage, StageDependencyError, StageError, optional_import
from src.utils import audio, intervals
from src.utils.matching import cosine, l2_normalize

_ECAPA_HINT = "pip install speechbrain  # offline fallback voiceprints"
_SILERO_HINT = "pip install silero-vad"
_PYANNOTE_HINT = (
    "pip install 'pyannote.audio>=4.0' and keep the community-1 weights on disk "
    "(no token is needed for a local directory)"
)
_WESPEAKER_HINT = (
    "onnxruntime + scripts/export_models_onnx.py --model wespeaker"
)
#: Exported artifact under ``<models_root>/onnx``.
WESPEAKER_ONNX = "wespeaker_resnet34.int8.onnx"
#: FP32 graph. Dynamic INT8 cannot run here: ORT's CPU provider has no
#: ConvInteger kernel, so the export keeps FP32 unless INT8 runs and passes.
WESPEAKER_ONNX_FP32 = "wespeaker_resnet34.onnx"
_WESPEAKER_RATE = 16_000
_WESPEAKER_MELS = 80

_MIN_OVERLAP_TURN_FRACTION = 0.01
_REFERENCE_SPEECH_COVERAGE = 0.9
_MIN_CENTROID_COHESION = 0.55


def canonical_speaker_id(index: int) -> str:
    """1-based, stable, sortable speaker ids: ``SPK_01``, ``SPK_02`` ..."""
    return f"SPK_{index:02d}"


def build_speaker_map(labels: Sequence[str]) -> dict[str, str]:
    """Map raw diarizer labels to canonical ids by first appearance."""
    mapping: dict[str, str] = {}
    for label in labels:
        if label not in mapping:
            mapping[label] = canonical_speaker_id(len(mapping) + 1)
    return mapping


def build_turns(
    raw_turns: Sequence[dict[str, float | str]],
    speech: Sequence[intervals.Interval],
    cfg: DiarizationSettings,
    speaker_map: dict[str, str],
) -> list[DiarizationTurn]:
    """Trim raw diarizer turns to actual speech and drop crumbs."""
    turns: list[DiarizationTurn] = []
    ordered = sorted(raw_turns, key=lambda item: (float(item["start"]), float(item["end"])))
    for raw in ordered:
        label = str(raw["speaker"])
        speaker_id = speaker_map.get(label, label)
        pieces = intervals.intersect([(float(raw["start"]), float(raw["end"]))], speech)
        # A VAD gap inside one diarizer turn is silence: split there so ASR
        # never sees a turn that spans a pause with noise in the middle.
        for start, end in intervals.merge(pieces, gap=cfg.merge_gap_s):
            if end - start < cfg.min_turn_duration_s:
                continue
            turns.append(
                DiarizationTurn(
                    start=round(start, 3),
                    end=round(end, 3),
                    speaker_id=speaker_id,
                )
            )
    return turns


def mark_overlaps(
    turns: Sequence[DiarizationTurn], cfg: DiarizationSettings
) -> tuple[list[DiarizationTurn], list[OverlapWindow]]:
    """Flag turns touched by an overlap and return the exact overlap windows."""
    by_speaker: dict[str, list[intervals.Interval]] = defaultdict(list)
    for turn in turns:
        by_speaker[turn.speaker_id].append((turn.start, turn.end))

    windows = [
        OverlapWindow(start=round(start, 3), end=round(end, 3), speaker_ids=list(speakers))
        for start, end, speakers in intervals.find_overlap_windows(
            by_speaker,
            min_duration=cfg.min_overlap_duration_s,
            gap_tolerance=cfg.overlap_gap_tolerance_s,
        )
    ]

    marked: list[DiarizationTurn] = []
    for turn in turns:
        touched = any(
            min(turn.end, window.end) - max(turn.start, window.start) > _MIN_OVERLAP_TURN_FRACTION
            for window in windows
        )
        marked.append(turn.model_copy(update={"overlap": touched}) if touched != turn.overlap else turn)
    return marked, windows


def select_reference_segments(
    turns: Sequence[DiarizationTurn],
    speech: Sequence[intervals.Interval],
    cfg: DiarizationSettings,
) -> dict[str, list[intervals.Interval]]:
    """Longest, cleanest, non-overlapping spans per speaker for voiceprints."""
    candidates: dict[str, list[intervals.Interval]] = defaultdict(list)
    for turn in turns:
        if turn.overlap or turn.duration_s < cfg.reference_min_segment_s:
            continue
        if intervals.coverage(speech, turn.start, turn.end) < _REFERENCE_SPEECH_COVERAGE:
            continue
        candidates[turn.speaker_id].append((turn.start, turn.end))

    selected: dict[str, list[intervals.Interval]] = {}
    for speaker_id, spans in candidates.items():
        spans = sorted(spans, key=lambda span: span[1] - span[0], reverse=True)
        chosen: list[intervals.Interval] = []
        budget = 0.0
        for start, end in spans:
            if len(chosen) >= cfg.reference_max_segments:
                break
            duration = end - start
            if chosen and budget + duration > cfg.reference_max_total_s:
                break
            chosen.append((start, end))
            budget += duration
        selected[speaker_id] = chosen
    return selected


def pad_to_common_length(tensors: Sequence[object], torch_module: object) -> object:
    """Zero-pad windows to the longest one so ECAPA gets a rectangular batch.

    Speech windows follow the VAD boundaries, so their lengths differ by a few
    hundred samples; ``torch.stack`` rejects that outright.
    """
    if not tensors:
        raise ValueError("pad_to_common_length needs at least one tensor")
    lengths = [int(tensor.numel()) for tensor in tensors]
    longest = max(lengths)
    if any(length != longest for length in lengths):
        padded = []
        for tensor, length in zip(tensors, lengths, strict=True):
            if length < longest:
                tensor = torch_module.nn.functional.pad(tensor, (0, longest - length))
            padded.append(tensor)
        tensors = padded
    return torch_module.stack(list(tensors))


def window_spans(
    speech: Sequence[intervals.Interval],
    window_s: float,
    hop_s: float,
    min_window_s: float,
) -> list[intervals.Interval]:
    """Chop speech regions into overlapping analysis windows for clustering."""
    if window_s <= 0 or hop_s <= 0:
        raise ValueError("window_s and hop_s must be positive")
    spans: list[intervals.Interval] = []
    for start, end in intervals.merge(speech):
        if end - start < min_window_s:
            # Isolated short interjection: still encode it, it is real speech.
            spans.append((round(start, 3), round(end, 3)))
            continue
        cursor = start
        while True:
            span_end = min(end, cursor + window_s)
            if span_end - cursor >= min_window_s:
                spans.append((round(cursor, 3), round(span_end, 3)))
            if span_end >= end - 1e-9:
                break
            cursor = round(cursor + hop_s, 3)
    return spans


def central_slices(
    spans: Sequence[intervals.Interval],
    regions: Sequence[intervals.Interval],
    hop_s: float,
) -> list[intervals.Interval]:
    """Give each analysis window only the slice of time it is evidence for.

    Windows overlap by design (1.6 s wide, 0.8 s hop) so ECAPA sees enough
    speech to embed. Their *spans* must not be used as turn boundaries: two
    neighbouring windows carry different labels and share 0.8 s, and every one
    of those shared spans was reported as an overlap of two speakers.

    The returned slices tile each VAD region exactly, with no shared seconds:
    the cut between two windows is the midpoint of their centres, which for a
    uniform hop is the same as ``centre -/+ hop/2``. The first slice starts at
    the region start and the last ends at the region end, so coverage of the
    speech region is preserved rather than lost to the centre-cropping.
    """
    if hop_s <= 0:
        raise ValueError("hop_s must be positive")
    if not spans:
        return []

    merged = intervals.merge(regions) if regions else intervals.merge(spans)

    def region_index(centre: float) -> int | None:
        for index, (start, end) in enumerate(merged):
            if start - 1e-6 <= centre <= end + 1e-6:
                return index
        return None

    centres = [0.5 * (start + end) for start, end in spans]
    owner = [region_index(centre) for centre in centres]

    cores: list[intervals.Interval] = []
    cursor = 0
    while cursor < len(spans):
        last = cursor
        while last + 1 < len(spans) and owner[last + 1] == owner[cursor]:
            last += 1
        group = list(range(cursor, last + 1))
        if owner[cursor] is None or len(group) == 1:
            # A short interjection kept whole by window_spans(), or a window no
            # VAD region claims: its own span is already minimal.
            cores.extend(spans[index] for index in group)
        else:
            region_start, region_end = merged[owner[cursor]]  # type: ignore[misc]
            for position, index in enumerate(group):
                left = (
                    region_start
                    if position == 0
                    else 0.5 * (centres[group[position - 1]] + centres[index])
                )
                right = (
                    region_end
                    if position == len(group) - 1
                    else 0.5 * (centres[index] + centres[group[position + 1]])
                )
                left = max(region_start, min(left, centres[index]))
                right = min(region_end, max(right, centres[index]))
                if right - left < 1e-6:
                    cores.append(spans[index])
                else:
                    cores.append((round(left, 3), round(right, 3)))
        cursor = last + 1
    return cores


def cluster_embeddings(
    vectors: Sequence[Sequence[float]],
    threshold: float,
    max_speakers: int,
) -> list[int]:
    """Average-linkage agglomerative clustering on cosine distance.

    Returns a 0-based cluster label per vector. Used only by the offline
    ``vad_ecapa`` backend; the pyannote path clusters internally.
    """
    if not vectors:
        return []
    if len(vectors) == 1:
        return [0]

    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist

    matrix = np.asarray(vectors, dtype=np.float64)
    condensed = np.nan_to_num(pdist(matrix, metric="cosine"), nan=1.0, posinf=1.0)
    tree = linkage(condensed, method="average")
    labels = fcluster(tree, t=max(threshold, 1e-6), criterion="distance")
    if len(set(labels.tolist())) > max(1, max_speakers):
        labels = fcluster(tree, t=max(1, max_speakers), criterion="maxclust")
    # Renumber by first appearance so ids are stable and chronological.
    mapping: dict[int, int] = {}
    return [mapping.setdefault(int(label), len(mapping)) for label in labels]


def cluster_centroids(
    vectors: Sequence[Sequence[float]], labels: Sequence[int]
) -> dict[int, list[float]]:
    """L2-normalised mean vector per cluster label."""
    grouped: dict[int, list[Sequence[float]]] = defaultdict(list)
    for vector, label in zip(vectors, labels, strict=True):
        grouped[int(label)].append(vector)
    return {
        label: l2_normalize(
            [sum(column) / len(members) for column in zip(*members, strict=True)]
        )
        for label, members in grouped.items()
    }


def merge_small_clusters(
    vectors: Sequence[Sequence[float]],
    labels: Sequence[int],
    speech_s: Sequence[float],
    min_speech_s: float,
) -> tuple[list[int], list[tuple[int, int]]]:
    """Absorb under-supported clusters into the voice they sound most like.

    A cluster holding a couple of seconds of speech is a door slam, a cough or
    a voice from the background video, not a participant. It is merged into its
    nearest centroid (cosine) so it cannot inflate the speaker count, and every
    merge is returned as ``(absorbed_label, target_label)`` for the warnings.
    """
    if not vectors:
        return [], []
    original_labels = [int(label) for label in labels]
    merged_labels = list(original_labels)
    if min_speech_s <= 0 or len(set(merged_labels)) <= 1:
        return merged_labels, []

    # Stable chronological id per original cluster, so a merge can still be
    # described after the absorbed cluster's label no longer exists.
    order: dict[int, int] = {}
    for label in original_labels:
        order.setdefault(label, len(order))

    merges: list[tuple[int, int]] = []
    while True:
        totals = defaultdict(float)
        for label, duration in zip(merged_labels, speech_s, strict=True):
            totals[label] += float(duration)
        if len(totals) <= 1:
            break
        tiny = [label for label, total in totals.items() if total < min_speech_s]
        if not tiny:
            break
        source = min(tiny, key=lambda label: totals[label])
        centroids = cluster_centroids(vectors, merged_labels)
        target = max(
            (label for label in totals if label != source),
            key=lambda label: cosine(centroids[source], centroids[label]),
        )
        merged_labels = [target if label == source else label for label in merged_labels]
        merges.append((order[source], target))

    renumbered: dict[int, int] = {}
    final = [renumbered.setdefault(label, len(renumbered)) for label in merged_labels]
    final_of_original = {
        original: renumbered[merged]
        for original, merged in zip(original_labels, merged_labels, strict=True)
    }
    return final, [(source, final_of_original[target]) for source, target in merges]


def merge_pyannote_speakers(
    turns: Sequence[DiarizationTurn],
    voiceprints: Sequence[Voiceprint],
    cfg: DiarizationSettings,
) -> tuple[list[DiarizationTurn], list[Voiceprint], list[dict[str, object]], list[str]]:
    """Absorb tiny or incoherent pyannote clusters into their nearest voice.

    Pure helper (no model weights) so the merge policy is unit tested. Every
    absorbed speaker is returned in ``suppressed`` and every skipped candidate
    in ``skipped``; nothing is dropped silently. ``max_speakers`` is enforced
    last by merging the least coherent speaker until the bound holds.
    """
    merged_turns = list(turns)
    vp_map = {vp.speaker_id: vp for vp in voiceprints}
    speech_s: dict[str, float] = defaultdict(float)
    for turn in merged_turns:
        speech_s[turn.speaker_id] += turn.duration_s
    active = {speaker_id for speaker_id, total in speech_s.items() if total > 0}
    suppressed: list[dict[str, object]] = []
    skipped: list[str] = []

    def nearest(source: str) -> tuple[str | None, float | None]:
        candidates = [target for target in active if target != source]
        if not candidates:
            return None, None
        if source in vp_map:
            source_vp = vp_map[source]
            scored = [
                (cosine(source_vp.embedding, vp_map[target].embedding), target)
                for target in candidates
                if target in vp_map
            ]
            if scored:
                similarity, target = max(scored)
                return target, round(float(similarity), 4)
        # No embedding for the source (tiny cluster): nearest in time.
        source_turns = [turn for turn in merged_turns if turn.speaker_id == source]
        best: tuple[float, str] | None = None
        for target in candidates:
            target_turns = [turn for turn in merged_turns if turn.speaker_id == target]
            distance = min(
                abs(a.start - b.end)
                if a.start >= b.end
                else abs(b.start - a.end)
                for a in source_turns
                for b in target_turns
            )
            if best is None or distance < best[0]:
                best = (distance, target)
        return (best[1], None) if best else (None, None)

    def absorb(source: str, target: str, reason: str, similarity: float | None) -> None:
        nonlocal merged_turns
        source_vp = vp_map.get(source)
        speech = speech_s.get(source, 0.0)
        merged_turns = [
            turn.model_copy(update={"speaker_id": target})
            if turn.speaker_id == source
            else turn
            for turn in merged_turns
        ]
        speech_s[target] = speech_s.get(target, 0.0) + speech
        active.discard(source)
        vp_map.pop(source, None)
        suppressed.append(
            {
                "speaker_id": source,
                "merged_into": target,
                "reason": reason,
                "speech_s": round(speech, 2),
                "cohesion": source_vp.cohesion if source_vp else None,
                "similarity": similarity,
            }
        )

    # 1. Tiny clusters (cough, door slam, one hallucinated turn). Keep at least
    # one speaker: if every cluster is tiny, do not collapse the meeting.
    while len(active) > 1:
        tiny = [
            speaker_id
            for speaker_id in active
            if speech_s[speaker_id] < cfg.pyannote_merge_min_speech_s
        ]
        if not tiny or len(tiny) == len(active):
            break
        source = min(tiny, key=lambda speaker_id: speech_s[speaker_id])
        target, similarity = nearest(source)
        if target is None:
            break
        absorb(source, target, "tiny", similarity)

    # 2. Low-cohesion clusters: merge only when a close-enough voice exists.
    attempted: set[str] = set()
    while len(active) > 1:
        low = [
            speaker_id
            for speaker_id in active
            if speaker_id not in attempted
            and speaker_id in vp_map
            and vp_map[speaker_id].cohesion is not None
            and vp_map[speaker_id].cohesion < cfg.pyannote_merge_min_cohesion
        ]
        if not low:
            break
        source = min(low, key=lambda speaker_id: vp_map[speaker_id].cohesion or 0.0)
        target, similarity = nearest(source)
        if target is None:
            break
        if similarity is None or similarity < cfg.pyannote_merge_min_similarity:
            attempted.add(source)
            note = (
                f"{source} cohesion is {vp_map[source].cohesion:.2f} but its nearest "
                f"voice {target} is only {similarity:.2f} similar (< "
                f"{cfg.pyannote_merge_min_similarity:.2f}); kept as a separate speaker"
            )
            skipped.append(note)
            continue
        absorb(source, target, "low_cohesion", similarity)

    # 3. Configured upper bound (max_speakers): merge least coherent speakers.
    if cfg.max_speakers is not None:
        while len(active) > max(1, int(cfg.max_speakers)):
            def rank(speaker_id: str) -> tuple[float, float]:
                vp = vp_map.get(speaker_id)
                cohesion = vp.cohesion if vp is not None and vp.cohesion is not None else 1.0
                return (cohesion, speech_s.get(speaker_id, 0.0))

            source = min(active, key=rank)
            target, similarity = nearest(source)
            if target is None:
                break
            absorb(source, target, "max_speakers", similarity)

    return merged_turns, list(vp_map.values()), suppressed, skipped


def turns_from_labels(
    spans: Sequence[intervals.Interval],
    labels: Sequence[int],
    *,
    merge_gap_s: float,
    min_turn_s: float,
) -> list[tuple[float, float, int]]:
    """Merge consecutive same-speaker windows into turns."""
    merged: list[list[float | int]] = []
    for (start, end), label in zip(spans, labels, strict=True):
        if (
            merged
            and merged[-1][2] == label
            and start - float(merged[-1][1]) <= merge_gap_s + 1e-9
        ):
            merged[-1][1] = max(float(merged[-1][1]), end)
        else:
            merged.append([start, end, label])
    return [
        (float(start), float(end), int(label))
        for start, end, label in merged
        if float(end) - float(start) >= min_turn_s - 1e-9
    ]


def low_cohesion_voiceprints(
    voiceprints: Sequence[Voiceprint],
    threshold: float = _MIN_CENTROID_COHESION,
) -> list[Voiceprint]:
    """Voiceprints whose own windows disagree, i.e. two speakers were merged."""
    return [
        voiceprint
        for voiceprint in voiceprints
        if voiceprint.cohesion is not None and voiceprint.cohesion < threshold
    ]


def summarize_speakers(turns: Sequence[DiarizationTurn]) -> list[SpeakerProfile]:
    stats: dict[str, dict[str, float]] = {}
    for turn in turns:
        entry = stats.setdefault(turn.speaker_id, {"turns": 0.0, "speech": 0.0, "overlaps": 0.0})
        entry["turns"] += 1
        entry["speech"] += turn.duration_s
        entry["overlaps"] += 1 if turn.overlap else 0
    return [
        SpeakerProfile(
            speaker_id=speaker_id,
            turn_count=int(entry["turns"]),
            speech_s=round(entry["speech"], 2),
            overlap_turn_count=int(entry["overlaps"]),
        )
        for speaker_id, entry in sorted(stats.items())
    ]


class DiarizeStage(BaseStage):
    name = StageName.DIARIZE
    artifact_name = "diarization.json"
    heavy_models = ("silero_vad", "pyannote_community1", "wespeaker", "ecapa")
    requires_gpu = False

    def execute(self) -> DiarizationResult:
        settings = self.ctx.settings
        cfg = settings.diarization
        denoise = self.ctx.load_artifact("denoise.json", DenoiseResult)
        cleaned = Path(denoise.asset.path)
        samples, sample_rate = audio.read_wav(cleaned)
        duration = audio.duration_of(samples, sample_rate) or denoise.asset.duration_s
        if duration <= 0:
            raise StageError(f"cleaned audio is empty: {cleaned}")

        speech = self._vad(samples, sample_rate)
        speech_s = intervals.total_length(speech)
        self.metrics.update(
            duration_s=round(duration, 3),
            speech_s=round(speech_s, 2),
            speech_ratio=round(speech_s / duration, 4),
        )

        exclusive_turns: list[DiarizationTurn] = []
        suppressed: list[dict[str, object]] = []
        if cfg.backend == "vad_ecapa":
            turns, voiceprints = self._diarize_offline(samples, sample_rate, speech, cfg)
            if not turns:
                raise StageError("offline diarizer found no speech turns")
            references = select_reference_segments(turns, speech, cfg)
        else:
            raw_turns, exclusive_raw = self._diarize(cleaned)
            if not raw_turns:
                raise StageError("diarizer found no speech turns")
            # Free pyannote before the embedding model loads: one at a time.
            self.unload_model("pyannote_community1")
            self.unload_model("pyannote")

            speaker_map = build_speaker_map([str(item["speaker"]) for item in raw_turns])
            turns = build_turns(raw_turns, speech, cfg, speaker_map)
            if not turns:
                raise StageError("no speech turns survived VAD trimming")
            if exclusive_raw:
                exclusive_turns = build_turns(exclusive_raw, speech, cfg, speaker_map)
                self.metrics["exclusive_turns"] = float(len(exclusive_turns))
            references = select_reference_segments(turns, speech, cfg)
            voiceprints = self._embed(samples, sample_rate, references, cfg)
            missing = [
                turn.speaker_id
                for turn in turns
                if turn.speaker_id not in references
            ]
            if missing:
                self.warn(f"no clean reference speech for {missing}; those speakers cannot be matched")
            if cfg.pyannote_merge_enabled:
                turns, voiceprints, suppressed, skipped = merge_pyannote_speakers(
                    turns, voiceprints, cfg
                )
                remap = {
                    str(item["speaker_id"]): str(item["merged_into"])
                    for item in suppressed
                }
                if remap and exclusive_turns:
                    exclusive_turns = [
                        turn.model_copy(update={"speaker_id": remap.get(turn.speaker_id, turn.speaker_id)})
                        for turn in exclusive_turns
                    ]
                for item in suppressed:
                    similarity = item.get("similarity")
                    detail = f", similarity={similarity}" if similarity is not None else ""
                    self.warn(
                        f"{item['speaker_id']} absorbed into {item['merged_into']} "
                        f"({item['reason']}: speech={item['speech_s']}s, "
                        f"cohesion={item['cohesion']}{detail})"
                    )
                for note in skipped:
                    self.warn(note)
                self.metrics.update(
                    suppressed_speakers=float(len(suppressed)),
                    speaker_merges=float(len(suppressed)),
                    merge_candidates_kept=float(len(skipped)),
                )
                for voiceprint in voiceprints:
                    if voiceprint.cohesion is not None:
                        self.metrics[f"cohesion_{voiceprint.speaker_id}"] = float(voiceprint.cohesion)

        turns, overlaps = mark_overlaps(turns, cfg)
        if overlaps and cfg.backend == "vad_ecapa":
            # Central slices stop neighbouring windows from sharing seconds, so
            # anything left is a genuine boundary artefact of a single-stream
            # backend that cannot hear two people at once.
            self.warn(
                f"vad_ecapa cannot detect overlapping speech; {len(overlaps)} overlap "
                "window(s) remain and are reported, not separated"
            )
        overlap_s = sum(window.duration_s for window in overlaps)
        speakers = summarize_speakers(turns)
        for voiceprint in low_cohesion_voiceprints(voiceprints):
            self.warn(
                f"{voiceprint.speaker_id} voiceprint cohesion is only "
                f"{voiceprint.cohesion:.2f}; diarizer may have merged speakers"
            )

        self.metrics.update(
            speakers=float(len(speakers)),
            turns=float(len(turns)),
            overlaps=float(len(overlaps)),
            overlap_ratio=round(overlap_s / duration, 4),
            reference_segments=float(sum(len(spans) for spans in references.values())),
        )
        model_id = (
            cfg.wespeaker_model_id
            if cfg.embedding_backend == "wespeaker_onnx"
            else cfg.embedding_model
        )
        return DiarizationResult(
            audio_path=str(cleaned),
            duration_s=round(duration, 3),
            sample_rate=sample_rate,
            speakers=speakers,
            turns=turns,
            exclusive_turns=exclusive_turns,
            overlaps=overlaps,
            voiceprints=voiceprints,
            suppressed_speakers=[
                str(item["speaker_id"])
                for item in (suppressed if cfg.backend != "vad_ecapa" else [])
            ],
            speaker_cohesion={
                voiceprint.speaker_id: float(voiceprint.cohesion)
                for voiceprint in voiceprints
                if voiceprint.cohesion is not None
            },
            embedding_backend=cfg.embedding_backend,
            embedding_model=model_id,
            diarization_backend=cfg.backend,
            pyannote_model=(
                cfg.pyannote_pipeline if cfg.backend == "pyannote" else None
            )
            if cfg.backend != "pyannote_community1"
            else str(self._community_dir()),
            speech_s=round(speech_s, 2),
            speech_ratio=round(min(1.0, speech_s / duration), 4),
            overlap_ratio=round(min(1.0, overlap_s / duration), 4),
            warnings=list(self.warnings),
        )

    # -- models -------------------------------------------------------------
    def _vad(self, samples: np.ndarray, sample_rate: int) -> list[intervals.Interval]:
        silero = optional_import("silero_vad", _SILERO_HINT)
        torch = optional_import("torch", "pip install torch")
        cfg = self.ctx.settings.diarization
        model = self.load_model("silero_vad", silero.load_silero_vad, hint=_SILERO_HINT)
        timestamps = silero.get_speech_timestamps(
            torch.from_numpy(samples),
            model,
            sampling_rate=sample_rate,
            threshold=cfg.vad_threshold,
            min_speech_duration_ms=cfg.vad_min_speech_ms,
            min_silence_duration_ms=cfg.vad_min_silence_ms,
            return_seconds=True,
        )
        self.unload_model("silero_vad")
        spans = [(float(item["start"]), float(item["end"])) for item in timestamps]
        if not spans:
            duration = audio.duration_of(samples, sample_rate)
            self.warn("VAD found no speech; treating the whole file as speech")
            return [(0.0, duration)]
        return intervals.merge(spans)

    def _community_dir(self) -> Path:
        cfg = self.ctx.settings.diarization
        if cfg.community_model_dir is not None:
            return Path(cfg.community_model_dir)
        return self.ctx.settings.model_path("diarize/pyannote-community-1")

    def _diarize(
        self, path: Path
    ) -> tuple[list[dict[str, float | str]], list[dict[str, float | str]]]:
        """Run pyannote locally; return (speaker, exclusive-speaker) rows."""
        pyannote = optional_import("pyannote.audio", _PYANNOTE_HINT)
        torch = optional_import("torch", "pip install torch")
        cfg = self.ctx.settings.diarization
        torch.set_num_threads(int(cfg.torch_threads))

        if cfg.backend == "pyannote_community1":
            model_dir = self._community_dir()
            if not model_dir.is_dir():
                raise StageDependencyError(
                    f"pyannote community-1 weights not found at {model_dir}; "
                    "set AI_DIARIZATION__COMMUNITY_MODEL_DIR"
                )
            pipeline = self.load_model(
                "pyannote_community1",
                lambda: pyannote.Pipeline.from_pretrained(str(model_dir)),
                hint=_PYANNOTE_HINT,
            )
            pipeline_name = str(model_dir)
        else:
            pipeline = self.load_model(
                "pyannote",
                lambda: pyannote.Pipeline.from_pretrained(
                    cfg.pyannote_pipeline, token=self.ctx.settings.hf_token
                ),
                hint=_PYANNOTE_HINT,
            )
            pipeline_name = cfg.pyannote_pipeline

        kwargs: dict[str, int] = {}
        if cfg.min_speakers is not None:
            kwargs["min_speakers"] = cfg.min_speakers
        if cfg.max_speakers is not None:
            kwargs["max_speakers"] = cfg.max_speakers
        self.log.info(
            "diarize.running", pipeline=pipeline_name, threads=cfg.torch_threads
        )
        output = pipeline(str(path), **kwargs)
        # pyannote 4.x returns DiarizeOutput with two annotations; 3.x returned
        # the Annotation itself.
        annotation = getattr(output, "speaker_diarization", output)
        exclusive = getattr(output, "exclusive_speaker_diarization", None)
        rows = self._annotation_rows(annotation)
        exclusive_rows = self._annotation_rows(exclusive) if exclusive is not None else []
        return rows, exclusive_rows

    @staticmethod
    def _annotation_rows(annotation: object) -> list[dict[str, float | str]]:
        if annotation is None:
            return []
        return [
            {"start": float(segment.start), "end": float(segment.end), "speaker": str(label)}
            for segment, _track, label in annotation.itertracks(yield_label=True)  # type: ignore[attr-defined]
        ]

    def _build_wespeaker(self) -> object:
        cfg = self.ctx.settings.diarization
        settings = self.ctx.settings
        # ``resolve_onnx`` returns the path without checking it, so test each
        # candidate in turn: the INT8 graph first, then the FP32 graph.
        candidates: list[Path] = []
        if cfg.wespeaker_onnx_path is not None:
            candidates.append(settings.resolve_onnx(cfg.wespeaker_onnx_path, WESPEAKER_ONNX))
        candidates.extend(
            [
                settings.resolve_onnx(None, WESPEAKER_ONNX),
                settings.resolve_onnx(None, WESPEAKER_ONNX_FP32),
            ]
        )
        path = next((item for item in candidates if Path(item).is_file()), None)
        if path is None:
            raise StageDependencyError(
                f"ONNX artifact not found: {WESPEAKER_ONNX_FP32}. "
                "Export it first: python scripts/export_models_onnx.py --model wespeaker"
            )
        try:
            return create_cpu_session(path, settings.cpu_threads)
        except ORTModelMissingError as exc:
            raise StageDependencyError(str(exc)) from exc

    def _embed_onnx(
        self,
        samples: np.ndarray,
        sample_rate: int,
        spans: Sequence[tuple[str, intervals.Interval]],
        cfg: DiarizationSettings,
    ) -> tuple[dict[str, list[list[float]]], dict[str, float]]:
        """WeSpeaker ResNet34-LM embeddings on the CPU, one window at a time."""
        session = self.load_model("wespeaker", self._build_wespeaker, hint=_WESPEAKER_HINT)
        name = session.get_inputs()[0].name  # type: ignore[attr-defined]
        vectors: dict[str, list[list[float]]] = defaultdict(list)
        totals: dict[str, float] = defaultdict(float)
        skipped = 0
        for speaker_id, (start, end) in spans:
            clip = audio.slice_samples(samples, sample_rate, start, end)
            if clip.size < sample_rate // 4:
                skipped += 1
                continue
            clip = audio.resample_audio(clip, sample_rate, _WESPEAKER_RATE)
            # The graph starts at the resnet: Kaldi fbank first (the checkpoint's
            # own settings), then subtract the mean over time like
            # ``WeSpeakerResNet34.compute_fbank`` does.
            features = fbank(
                clip * 32768.0,
                _WESPEAKER_RATE,
                n_mels=_WESPEAKER_MELS,
                frame_len=400,
                frame_shift=160,
                n_fft=512,
                window="hamming",
                preemphasis=0.97,
            )
            features = features - features.mean(axis=0, keepdims=True)
            if features.shape[0] < 10:
                skipped += 1
                continue
            raw = session.run(  # type: ignore[attr-defined]
                None, {name: features[None].astype(np.float32)}
            )[0]
            vector = np.asarray(raw, dtype=np.float32).reshape(-1)
            vectors[speaker_id].append(l2_normalize(vector.tolist()))
            totals[speaker_id] += end - start
        self.unload_model("wespeaker")
        if skipped:
            self.warn(f"{skipped} reference window(s) too short for WeSpeaker; skipped")
        self.metrics["embedding_windows"] = float(
            sum(len(items) for items in vectors.values())
        )
        return vectors, totals

    def _build_ecapa(self, cfg: DiarizationSettings) -> object:
        speechbrain = optional_import("speechbrain.inference.speaker", _ECAPA_HINT)
        savedir = self.ctx.settings.model_cache_dir / "ecapa"
        savedir.mkdir(parents=True, exist_ok=True)
        return speechbrain.EncoderClassifier.from_hparams(
            source=cfg.embedding_model,
            savedir=str(savedir),
            run_opts={"device": self.ctx.settings.device},
        )

    def _make_voiceprint(
        self,
        speaker_id: str,
        vectors: Sequence[Sequence[float]],
        speech_s: float,
        *,
        backend: str | None = None,
        model_id: str | None = None,
    ) -> Voiceprint:
        cfg = self.ctx.settings.diarization
        backend = backend or cfg.embedding_backend
        model_id = model_id or (
            cfg.wespeaker_model_id
            if backend == "wespeaker_onnx"
            else cfg.embedding_model
        )
        centroid = l2_normalize(
            [sum(column) / len(vectors) for column in zip(*vectors, strict=True)]
        )
        cohesion = None
        if len(vectors) > 1:
            sims = [
                cosine(vectors[i], vectors[j])
                for i in range(len(vectors))
                for j in range(i + 1, len(vectors))
            ]
            cohesion = round(sum(sims) / len(sims), 4)
        return Voiceprint(
            speaker_id=speaker_id,
            embedding=centroid,
            backend=backend,
            model_id=model_id,
            segment_count=len(vectors),
            speech_s=round(speech_s, 2),
            cohesion=cohesion,
        )

    def _diarize_offline(
        self,
        samples: np.ndarray,
        sample_rate: int,
        speech: Sequence[intervals.Interval],
        cfg: DiarizationSettings,
    ) -> tuple[list[DiarizationTurn], list[Voiceprint]]:
        """Fallback for hosts without the (gated) pyannote weights.

        Silero VAD defines speech regions, ECAPA encodes overlapping 1.6 s
        windows, average-linkage clustering groups the windows per speaker.
        Input is a single mixed stream, so no overlap detection is possible —
        which is why this is opt-in and never the default.
        """
        spans = window_spans(
            speech, cfg.fallback_window_s, cfg.fallback_hop_s, cfg.fallback_min_window_s
        )
        if not spans:
            return [], []
        if len(spans) > 800:
            self.warn(f"{len(spans)} analysis windows: offline clustering will be slow")

        torch = optional_import("torch", "pip install torch")
        classifier = self.load_model("ecapa", lambda: self._build_ecapa(cfg), hint=_ECAPA_HINT)
        kept: list[intervals.Interval] = []
        vectors: list[list[float]] = []
        batch_size = 16
        for offset in range(0, len(spans), batch_size):
            chunk = spans[offset : offset + batch_size]
            tensors = [
                torch.from_numpy(audio.slice_samples(samples, sample_rate, start, end))
                for start, end in chunk
            ]
            keep = [
                index
                for index, tensor in enumerate(tensors)
                if tensor.numel() >= sample_rate // 4
            ]
            if not keep:
                continue
            batch = pad_to_common_length([tensors[index] for index in keep], torch).to(
                self.ctx.settings.device
            )
            with torch.inference_mode():
                embeddings = classifier.encode_batch(batch)
            matrix = embeddings.reshape(len(keep), -1).detach().cpu().numpy()
            for position, index in enumerate(keep):
                kept.append(chunk[index])
                vectors.append(l2_normalize(matrix[position].tolist()))

        # Encode the full window (ECAPA needs the context) but hand the
        # timeline only the window's central slice.
        cores = central_slices(kept, speech, cfg.fallback_hop_s)
        raw_labels = cluster_embeddings(
            vectors, cfg.fallback_cluster_threshold, cfg.fallback_max_speakers
        )
        labels, merges = merge_small_clusters(
            vectors,
            raw_labels,
            [end - start for start, end in cores],
            cfg.fallback_merge_min_speech_s,
        )
        mapping: dict[int, str] = {}
        for label in labels:
            mapping.setdefault(label, canonical_speaker_id(len(mapping) + 1))
        if merges:
            detail = ", ".join(
                f"cluster #{source + 1}->{mapping[target]}" for source, target in merges
            )
            self.warn(
                f"absorbed {len(merges)} under-supported cluster(s) "
                f"(< {cfg.fallback_merge_min_speech_s:.1f}s of speech) into the nearest "
                f"voice: {detail}"
            )

        labelled = turns_from_labels(
            cores, labels, merge_gap_s=cfg.merge_gap_s, min_turn_s=cfg.min_turn_duration_s
        )
        turns = [
            DiarizationTurn(start=round(start, 3), end=round(end, 3), speaker_id=mapping[label])
            for start, end, label in labelled
        ]

        grouped: dict[str, list[list[float]]] = defaultdict(list)
        speech_totals: dict[str, float] = defaultdict(float)
        for label, vector, (start, end) in zip(labels, vectors, cores, strict=True):
            speaker_id = mapping[label]
            grouped[speaker_id].append(vector)
            speech_totals[speaker_id] += end - start
        voiceprints = [
            self._make_voiceprint(speaker_id, grouped[speaker_id], speech_totals[speaker_id])
            for speaker_id in sorted(grouped)
        ]
        self.metrics.update(
            offline_windows=float(len(kept)),
            offline_clusters=float(len(set(raw_labels))),
            offline_clusters_after_merge=float(len(mapping)),
            offline_clusters_merged=float(len(merges)),
        )
        return turns, voiceprints

    def _embed(
        self,
        samples: np.ndarray,
        sample_rate: int,
        references: dict[str, list[intervals.Interval]],
        cfg: DiarizationSettings,
    ) -> list[Voiceprint]:
        if not references:
            return []
        spans = [
            (speaker_id, span) for speaker_id, speaker_spans in references.items() for span in speaker_spans
        ]

        if cfg.embedding_backend == "wespeaker_onnx":
            vectors, speech_totals = self._embed_onnx(samples, sample_rate, spans, cfg)
            backend, model_id = "wespeaker_onnx", cfg.wespeaker_model_id
        else:
            vectors, speech_totals = self._embed_ecapa(samples, sample_rate, spans, cfg)
            backend, model_id = "ecapa", cfg.embedding_model

        voiceprints = [
            self._make_voiceprint(
                speaker_id,
                speaker_vectors,
                speech_totals[speaker_id],
                backend=backend,
                model_id=model_id,
            )
            for speaker_id, speaker_vectors in sorted(vectors.items())
            if speaker_vectors
        ]
        self.metrics.update(
            voiceprints=float(len(voiceprints)),
            mean_voiceprint_cohesion=round(
                float(np.mean([vp.cohesion for vp in voiceprints if vp.cohesion is not None] or [0.0])), 4
            ),
        )
        return voiceprints

    def _embed_ecapa(
        self,
        samples: np.ndarray,
        sample_rate: int,
        spans: Sequence[tuple[str, intervals.Interval]],
        cfg: DiarizationSettings,
    ) -> tuple[dict[str, list[list[float]]], dict[str, float]]:
        """Fallback embedding path for hosts without the exported ONNX model."""
        torch = optional_import("torch", "pip install torch")
        classifier = self.load_model("ecapa", lambda: self._build_ecapa(cfg), hint=_ECAPA_HINT)
        vectors: dict[str, list[list[float]]] = defaultdict(list)
        speech_totals: dict[str, float] = defaultdict(float)
        batch_size = 8
        for offset in range(0, len(spans), batch_size):
            chunk = spans[offset : offset + batch_size]
            tensors = [
                torch.from_numpy(audio.slice_samples(samples, sample_rate, start, end))
                for _, (start, end) in chunk
            ]
            keep = [index for index, tensor in enumerate(tensors) if tensor.numel() >= sample_rate // 4]
            if not keep:
                continue
            batch = pad_to_common_length([tensors[index] for index in keep], torch).to(
                self.ctx.settings.device
            )
            with torch.inference_mode():
                embeddings = classifier.encode_batch(batch)
            matrix = embeddings.reshape(len(keep), -1).detach().cpu().numpy()
            for position, index in enumerate(keep):
                speaker_id, (start, end) = chunk[index]
                vectors[speaker_id].append(l2_normalize(matrix[position].tolist()))
                speech_totals[speaker_id] += end - start
        self.unload_model("ecapa")
        return vectors, speech_totals

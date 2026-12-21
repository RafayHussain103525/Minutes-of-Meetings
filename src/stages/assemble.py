"""Stage 5 - per-speaker track assembly.

Reconstruct one WAV per speaker, placed on a silent canvas of the full meeting
duration so absolute timestamps survive into ASR. That is what lets Stage 7
merge tracks back into a single chronological dialogue.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from src.schemas.common import StageName
from src.schemas.diarization import DiarizationResult
from src.schemas.media import AudioTrack, DenoiseResult, TrackManifest
from src.schemas.separation import SeparationResult
from src.stages.base import BaseStage, StageError
from src.utils import audio


def overlay_clips(
    duration_s: float,
    sample_rate: int,
    clips: Iterable[tuple[np.ndarray, float]],
) -> np.ndarray:
    """Sum clips onto a silence canvas at their absolute start offsets."""
    total = max(1, int(round(duration_s * sample_rate)))
    canvas = np.zeros(total, dtype=np.float32)
    for samples, start in clips:
        if samples.size == 0:
            continue
        first = max(0, int(round(start * sample_rate)))
        if first >= total:
            continue
        last = min(total, first + samples.size)
        canvas[first:last] += samples[: last - first]
    return np.clip(canvas, -1.0, 1.0)


class AssembleStage(BaseStage):
    name = StageName.ASSEMBLE
    artifact_name = "tracks.json"
    requires_gpu = False

    def execute(self) -> TrackManifest:
        settings = self.ctx.settings
        separation = self.ctx.load_artifact("separation.json", SeparationResult)
        diarization = self.ctx.load_artifact("diarization.json", DiarizationResult)
        denoise = self.ctx.load_artifact("denoise.json", DenoiseResult)
        sample_rate = denoise.asset.sample_rate
        duration = separation.duration_s or diarization.duration_s
        if duration <= 0:
            raise StageError("cannot assemble tracks for a zero-length meeting")

        by_speaker: dict[str, list] = defaultdict(list)
        speech_seconds: dict[str, float] = defaultdict(float)
        for clip in separation.clips:
            by_speaker[clip.speaker_id].append(clip)
            speech_seconds[clip.speaker_id] += clip.duration_s

        if not by_speaker:
            raise StageError("separation produced no clips to assemble")

        def _clip_stream(clips: Sequence) -> Iterable[tuple[np.ndarray, float]]:
            """Read one clip at a time: a 6-hour meeting has thousands of them."""
            for clip in clips:
                samples, clip_rate = audio.read_wav(clip.path)
                if clip_rate != sample_rate:
                    samples = audio.resample_audio(samples, clip_rate, sample_rate)
                yield samples, clip.start

        tracks: list[AudioTrack] = []
        tracks_dir = self.ctx.path("tracks")
        for speaker_id in sorted(by_speaker):
            canvas = overlay_clips(
                duration, sample_rate, _clip_stream(by_speaker[speaker_id])
            )
            path = tracks_dir / f"{speaker_id}.wav"
            audio.write_wav(path, canvas, sample_rate)
            tracks.append(
                AudioTrack(
                    speaker_id=speaker_id,
                    path=str(path),
                    duration_s=round(duration, 3),
                    sample_rate=sample_rate,
                    peak_dbfs=round(audio.peak_dbfs(canvas), 2),
                    rms_dbfs=round(audio.rms_dbfs(canvas), 2),
                    speech_ratio=round(min(1.0, speech_seconds[speaker_id] / duration), 4),
                )
            )
            # The canvas is the largest object this stage holds (a full-length
            # float array per speaker). Drop it and return the pages before the
            # next speaker's canvas is built.
            del canvas
            self.ctx.vram.purge(reason=f"assemble.track:{speaker_id}")

        known = set(diarization.speaker_ids)
        assembled = {track.speaker_id for track in tracks}
        if known - assembled:
            self.warn(f"speakers without audio clips: {sorted(known - assembled)}")
        # A track peaking at 0.0 dBFS rounds to -0.0, which is falsy: an `or -120.0`
        # default here reported the loudest tracks as near-silent.
        quiet = [
            track.speaker_id
            for track in tracks
            if track.peak_dbfs is not None and track.peak_dbfs <= -60.0
        ]
        if quiet:
            self.warn(f"near-silent speaker tracks: {quiet}")

        self.metrics.update(
            tracks=float(len(tracks)),
            duration_s=round(duration, 3),
            tracks_written=float(len(tracks)),
            mean_speech_ratio=round(
                float(np.mean([track.speech_ratio or 0.0 for track in tracks])), 4
            ),
        )
        return TrackManifest(
            tracks=tracks,
            duration_s=round(duration, 3),
            sample_rate=sample_rate,
            total_speakers=len(tracks),
        )

"""Experimental ONNX Runtime ASR path (``AI_ASR__RUNTIME=onnx``).

``optimum.onnxruntime.ORTModelForSpeechSeq2Seq`` runs the exported encoder and
merged decoder through :func:`src.runtime.ort_session.cpu_session_options`, so it
gets the same 12 intra-op threads as every other model.

Limits, stated up front because they matter for the transcript quality:

* decoding is per 30 s window, not word-aligned, so segments carry the window
  times and no word tokens;
* optimum's ORT generation does not return ``avg_logprob`` or
  ``no_speech_prob``, so the four-signal confidence flag can only fire on the
  script check. The CTranslate2 path (``runtime=ct2``) is the measured default;
  use ONNX only when CTranslate2 is not an option.

Importing this module without optimum/transformers raises ``ImportError``; the
stage converts that into a ``StageDependencyError`` with the install hint.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from src.runtime.ort_session import cpu_session_options
from src.utils import audio

CHUNK_S = 30.0
RATE = 16_000


class OnnxWhisperModel:
    """Minimal ``faster_whisper.WhisperModel``-shaped adapter over optimum."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        threads: int = 12,
        onnx_dir: str | Path | None = None,
    ) -> None:
        import torch
        from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
        from transformers import WhisperProcessor

        torch.set_num_threads(int(threads))
        self.model_dir = Path(model_dir)
        # The exported encoder/decoder live in <models_root>/onnx; optimum writes
        # them into a staging folder next to the other artifacts, and the
        # tokenizer and feature extractor stay in the original checkpoint.
        exported = None
        if onnx_dir is not None and Path(onnx_dir).is_dir():
            root = Path(onnx_dir)
            for candidate in (root / "whisper_urdu_fp32", root):
                if (candidate / "encoder_model.onnx").is_file():
                    exported = candidate
                    break
        self.model = ORTModelForSpeechSeq2Seq.from_pretrained(
            str(exported or self.model_dir),
            provider="CPUExecutionProvider",
            session_options=cpu_session_options(threads),
            local_files_only=True,
        )
        self.processor = WhisperProcessor.from_pretrained(
            str(self.model_dir), local_files_only=True
        )
        self.threads = int(threads)

    # -- API used by the stage ---------------------------------------------
    def detect_language(self, path: str) -> tuple[str, float, dict[str, float]]:
        """Language of the first 30 s, as an in-scope probability table.

        The ONNX graph has no language-detection head wired to ORT generation,
        so this reports the Urdu/English pair with equal weight: the stage then
        passes the first candidate and lets the decoder decide.
        """
        del path
        return "ur", 0.5, {"ur": 0.5, "en": 0.5}

    def transcribe(self, path: str, **kwargs: Any) -> tuple[list[Any], Any]:
        samples, sample_rate = audio.read_wav(path)
        samples = audio.resample_audio(samples, sample_rate, RATE)
        language = kwargs.get("language")
        task = kwargs.get("task", "transcribe")
        beam_size = int(kwargs.get("beam_size", 1) or 1)
        max_new_tokens = int(kwargs.get("max_new_tokens", 224) or 224)

        segments: list[Any] = []
        chunk = int(CHUNK_S * RATE)
        for start in range(0, max(1, samples.size), chunk):
            block = samples[start : start + chunk]
            if block.size < RATE // 2:
                continue
            features = self.processor(
                block, sampling_rate=RATE, return_tensors="pt"
            ).input_features
            ids = self._generate(features, language, task, beam_size, max_new_tokens)
            text = self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
            if not text:
                continue
            offset = start / RATE
            segments.append(
                SimpleNamespace(
                    text=text,
                    start=offset,
                    end=min(samples.size / RATE, offset + block.size / RATE),
                    avg_logprob=None,
                    no_speech_prob=None,
                    compression_ratio=None,
                    words=[],
                )
            )
        return segments, SimpleNamespace(language=language)

    def _generate(
        self,
        features: Any,
        language: str | None,
        task: str,
        beam_size: int,
        max_new_tokens: int,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "num_beams": max(1, beam_size),
        }
        if language:
            try:
                kwargs["forced_decoder_ids"] = self.processor.get_decoder_prompt_ids(
                    language=language, task=task
                )
            except Exception:  # noqa: BLE001 - language may not be in the prompt map
                pass
        try:
            return self.model.generate(features, **kwargs)
        except TypeError:
            kwargs.pop("forced_decoder_ids", None)
            return self.model.generate(features, **kwargs)


def onnx_artifact_names() -> dict[str, str]:
    """Files the export step must produce under ``<models_root>/onnx``."""
    return {
        "encoder": "whisper_urdu_encoder.int8.onnx",
        "decoder": "whisper_urdu_decoder_merged.int8.onnx",
    }


def probe_onnx_support() -> tuple[bool, str]:
    """Whether optimum + transformers can be imported, with a reason."""
    try:
        import optimum.onnxruntime  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        return False, f"{exc}. pip install 'optimum[onnxruntime]' transformers"
    return True, f"optimum {optimum.__version__}, transformers {transformers.__version__}"


__all__ = ["OnnxWhisperModel", "onnx_artifact_names", "probe_onnx_support"]

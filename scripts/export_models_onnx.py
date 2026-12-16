#!/usr/bin/env python
"""Export and quantize every audio model for the 12-core CPU stack.

Usage::

    python scripts/export_models_onnx.py --model all
    python scripts/export_models_onnx.py --model mossformer2 --force
    python scripts/export_models_onnx.py --model whisper --dry-run

Design rules:

* **Idempotent.** A target that already exists is skipped unless ``--force``.
  The export is the expensive, failure-prone step; a restart must not redo it.
* **Honest.** Each exporter either writes a verified artifact or reports the
  exact missing upstream package. Exit code 2 means "some models were skipped",
  never "all good".
* **CPU-only verification.** Every artifact is loaded through
  :func:`src.runtime.ort_session.create_cpu_session`, which forces
  ``CPUExecutionProvider`` and 12 intra-op threads. A file that loads with a
  GPU provider, or with the wrong thread count, fails the run.
* **Memory guarded.** Whisper + MossFormer exports need several GB of
  transient RAM; the script refuses to start an export that cannot fit.

Output layout (``<models_root>/onnx`` by default)::

    mossformer2_se_48k.int8.onnx
    wespeaker_resnet34.int8.onnx
    tiger_speech.onnx
    pyannote_community1_seg.onnx
    whisper_urdu_encoder.int8.onnx
    whisper_urdu_decoder_merged.int8.onnx
    faster-whisper-large-v3-urdu-int8/        # CTranslate2 fallback
    qwen3-32b-int4-cpu/                       # optional ort-genai LLM
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

# The CLI runs from the repo root; make `src` importable without installing.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.runtime.features import fbank, stack_deltas  # noqa: E402


class ExportSkipped(RuntimeError):
    """A model cannot be exported on this host; the reason is actionable."""


class ExportFailed(RuntimeError):
    """The export ran and produced something unusable."""


def log(message: str) -> None:
    print(message, flush=True)


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------
def _onnx():
    try:
        import onnx
    except ImportError as exc:  # pragma: no cover - dev dependency
        raise ExportSkipped("pip install onnx (needed to write the graph)") from exc
    return onnx


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise ExportSkipped("pip install torch (CPU wheel is enough)") from exc
    return torch


def _quantize(source: Path, destination: Path) -> Path:
    """Dynamic INT8 quantization; weights only, no calibration data needed."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    if destination.exists() and destination.stat().st_size > 0:
        return destination
    quantize_dynamic(
        model_input=str(source),
        model_output=str(destination),
        weight_type=QuantType.QInt8,
        per_channel=False,
        reduce_range=False,
    )
    if not destination.is_file() or destination.stat().st_size == 0:
        raise ExportFailed(f"quantization produced no file: {destination}")
    return destination


def _export_torch(
    module: Any,
    args: tuple[Any, ...],
    destination: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]] | None = None,
    opset: int = 17,
) -> Path:
    torch = _torch()
    destination.parent.mkdir(parents=True, exist_ok=True)
    module.eval()
    with torch.no_grad():
        torch.onnx.export(
            module,
            args,
            str(destination),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes or {},
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    return destination


def _cosine(left: Any, right: Any) -> float:
    import numpy as np

    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    if a.size != b.size:
        length = min(a.size, b.size)
        a, b = a[:length], b[:length]
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 0.0 if denominator <= 1e-12 else float(np.dot(a, b) / denominator)


def verify_artifact(path: Path, threads: int = 12) -> dict[str, float]:
    """Load on CPUExecutionProvider and report the real thread settings."""
    from src.runtime.ort_session import create_cpu_session, session_metrics

    session = create_cpu_session(path, threads)
    metrics = session_metrics(session)
    providers = list(session.get_providers())
    if providers != ["CPUExecutionProvider"]:
        raise ExportFailed(f"{path.name} loaded providers {providers}")
    if int(metrics["intra_op_threads"]) != threads:
        raise ExportFailed(
            f"{path.name} uses {metrics['intra_op_threads']} intra-op threads, expected {threads}"
        )
    del session
    gc.collect()
    return {"providers": 1.0, **metrics}


def _available_ram_gb() -> float | None:
    try:
        if sys.platform.startswith("linux"):
            pages = os.sysconf("SC_AVPHYS_PAGES")
            size = os.sysconf("SC_PAGE_SIZE")
            return pages * size / (1024**3)
        if sys.platform == "win32":  # pragma: no cover - host specific
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = Status()
            status.dwLength = ctypes.sizeof(Status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.ullAvailPhys / (1024**3)
    except Exception:  # noqa: BLE001 - reporting only
        return None
    return None


def memory_guard(required_gb: float, label: str) -> None:
    available = _available_ram_gb()
    if available is not None and available < required_gb:
        raise ExportSkipped(
            f"{label} needs about {required_gb:.1f} GB of free RAM, {available:.1f} GB available"
        )


# --------------------------------------------------------------------------
# exporters
# --------------------------------------------------------------------------
def _import_package_module(folder: Path, package: str, module: str, attribute: str) -> Any:
    """Import ``folder/module.py`` as ``package.module`` without installing it."""
    import importlib
    import importlib.util

    if package in sys.modules:
        return getattr(importlib.import_module(f"{package}.{module}"), attribute)
    spec = importlib.util.spec_from_file_location(
        package, folder / "__init__.py", submodule_search_locations=[str(folder)]
    )
    if spec is None or spec.loader is None:
        raise ExportSkipped(f"cannot load package from {folder}")
    package_module = importlib.util.module_from_spec(spec)
    sys.modules[package] = package_module
    spec.loader.exec_module(package_module)
    return getattr(importlib.import_module(f"{package}.{module}"), attribute)


def _load_mossformer_class() -> Any:
    """TestNet from ClearerVoice, installed or pointed at by MOSSFORMER2_SRC."""
    try:
        from clearvoice.models.mossformer2_se.mossformer2_se_wrapper import TestNet

        return TestNet
    except Exception:  # noqa: BLE001 - the package may be absent or half-installed
        source = os.getenv("MOSSFORMER2_SRC")
        if not source:
            raise ExportSkipped(
                "MossFormer2_SE_48K ships weights only. Install the ClearerVoice "
                "package, or set MOSSFORMER2_SRC to "
                "ClearerVoice-Studio/clearvoice/clearvoice/models/mossformer2_se"
            )
        return _import_package_module(
            Path(source), "mossformer2_se", "mossformer2_se_wrapper", "TestNet"
        )


def export_mossformer2(models_root: Path, onnx_dir: Path, force: bool) -> Path:
    """MossFormer2_SE_48K mask network -> fbanks[1,T,180] -> mask[1,T,961].

    Dynamic INT8 is attempted, then measured. On this transformer it drifts
    (cosine 0.55 against PyTorch), so the FP32 graph is what the stage loads
    unless the quantized graph passes the 0.99 check.
    """
    fp32 = onnx_dir / "mossformer2_se_48k.onnx"
    target = onnx_dir / "mossformer2_se_48k.int8.onnx"
    if fp32.exists() and not force:
        return target if target.exists() else fp32
    test_net_class = _load_mossformer_class()

    torch = _torch()
    import numpy as np

    checkpoint = models_root / "denoise" / "MossFormer2_SE_48K" / "last_best_checkpoint.pt"
    if not checkpoint.is_file():
        raise ExportSkipped(f"checkpoint not found: {checkpoint}")
    memory_guard(3.0, "MossFormer2 export")

    # The checkpoint is TestNet's state dict (keys start with ``mossformer.``).
    # TestNet.forward returns ``[mask]``; the ONNX graph returns the mask only.
    net = test_net_class()
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model" in state and hasattr(state["model"], "keys"):
        state = state["model"]
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing:
        raise ExportFailed(
            f"checkpoint does not match TestNet: {len(missing)} missing keys "
            f"(e.g. {missing[:3]}), {len(unexpected)} unexpected"
        )
    net.eval()

    class MaskNet(torch.nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, fbanks: Any) -> Any:
            return self.inner(fbanks)[0]

    net = MaskNet(net)
    dummy = torch.from_numpy(np.zeros((1, 100, 180), dtype=np.float32))
    _export_torch(
        net,
        (dummy,),
        fp32,
        ["fbanks"],
        ["mask"],
        {"fbanks": {1: "frames"}, "mask": {1: "frames"}},
    )
    # 4 s synthetic clip: the graph must reproduce the PyTorch mask.
    from src.runtime.ort_session import create_cpu_session

    rng = np.random.default_rng(0)
    clip = (0.2 * rng.standard_normal(4 * 48_000)).astype(np.float32) * 32768.0
    features = stack_deltas(
        fbank(clip, 48_000, n_mels=60, frame_len=1920, frame_shift=384, n_fft=1920)
    )[None, :, :]
    with torch.no_grad():
        reference = net(torch.from_numpy(features)).numpy()
    fp32_out = create_cpu_session(fp32).run(None, {"fbanks": features})[0]
    fp32_similarity = _cosine(reference, fp32_out)
    log(f"  mossformer FP32 vs PyTorch cosine: {fp32_similarity:.6f}")
    if fp32_similarity < 0.999:
        raise ExportFailed(
            f"FP32 graph does not match PyTorch (cosine {fp32_similarity:.4f})"
        )

    _quantize(fp32, target)
    quantized = create_cpu_session(target).run(None, {"fbanks": features})[0]
    similarity = _cosine(reference, quantized)
    log(f"  mossformer INT8 vs PyTorch cosine: {similarity:.5f}")
    if similarity < 0.99:
        target.unlink(missing_ok=True)
        log(
            "  INT8 drift above 0.01: dynamic quantization breaks this mask "
            "network, keeping the FP32 graph"
        )
        return fp32
    return target


def export_wespeaker(models_root: Path, onnx_dir: Path, force: bool) -> Path:
    """WeSpeaker ResNet34-LM -> waveform[1,1,samples] -> 256-dim embedding.

    ``WeSpeakerResNet34.forward`` takes a waveform and runs its own fbank, so
    the graph takes the waveform too: that keeps the feature extraction exactly
    as pyannote computes it for the checkpoint.
    """
    target = onnx_dir / "wespeaker_resnet34.int8.onnx"
    if target.exists() and not force:
        return target
    fp32 = onnx_dir / "wespeaker_resnet34.onnx"
    try:
        from pyannote.audio.models.embedding import WeSpeakerResNet34
    except ImportError as exc:
        raise ExportSkipped(
            "pip install 'pyannote.audio>=4.0' to load "
            "embeddings/wespeaker-resnet34/config.yaml (_target_: WeSpeakerResNet34)"
        ) from exc

    torch = _torch()
    import numpy as np

    model_dir = models_root / "embeddings" / "wespeaker-resnet34"
    weights = model_dir / "pytorch_model.bin"
    if not weights.is_file():
        raise ExportSkipped(f"weights not found: {weights}")
    model = WeSpeakerResNet34(sample_rate=16_000, num_channels=1, num_mel_bins=80)
    # The checkpoint carries a ``torch.torch_version.TorchVersion`` global, so
    # weights_only=True (the 2.6+ default) refuses it. The file is local.
    state = torch.load(str(weights), map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("state_dict", state), strict=False)
    model.eval()

    class Embedding(torch.nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, features: Any) -> Any:
            # ``resnet`` takes [batch, frames, mel] and returns (x, embedding).
            # Its own fbank uses torch.vmap, which does not trace, so the stage
            # computes the Kaldi fbank and the graph starts at the resnet.
            return self.inner(features)[1].reshape(features.shape[0], -1)

    net = Embedding(model.resnet)
    dummy = torch.from_numpy(np.zeros((1, 200, 80), dtype=np.float32))
    _export_torch(
        net,
        (dummy,),
        fp32,
        ["features"],
        ["embedding"],
        {"features": {1: "frames"}, "embedding": {0: "batch"}},
    )
    # Dynamic INT8 is not an option here: the quantized graph uses ConvInteger,
    # and ONNX Runtime's CPUExecutionProvider has no kernel for it, so the graph
    # fails to load. The FP32 resnet is 26 MB, which is small enough.
    target.unlink(missing_ok=True)
    log("  dynamic INT8 needs ConvInteger, which the CPU provider lacks; keeping FP32")
    return fp32


def _load_tiger_class() -> Any:
    """TIGER from the upstream repo, installed or pointed at by TIGER_SRC."""
    try:
        from look2hear.models.tiger import TIGER

        return TIGER
    except Exception:  # noqa: BLE001 - namespace package, may be absent
        source = os.getenv("TIGER_SRC")
        if not source:
            raise ExportSkipped(
                "TIGER-speech ships config.json + model.safetensors only. Clone "
                "github.com/JusperLee/TIGER and set TIGER_SRC to that folder"
            )
        root = Path(source)
        import importlib.util
        import types

        # The repo has no look2hear/__init__.py and its models/__init__.py pulls
        # in every model, so build the two packages by hand and load only the
        # modules tiger.py needs.
        for name, path in (
            ("look2hear", root / "look2hear"),
            ("look2hear.layers", root / "look2hear" / "layers"),
            ("look2hear.models", root / "look2hear" / "models"),
        ):
            package = types.ModuleType(name)
            package.__path__ = [str(path)]  # type: ignore[attr-defined]
            sys.modules[name] = package
        for module in ("activations", "normalizations"):
            spec = importlib.util.spec_from_file_location(
                f"look2hear.layers.{module}", root / "look2hear" / "layers" / f"{module}.py"
            )
            if spec is None or spec.loader is None:
                raise ExportSkipped(f"cannot load look2hear/layers/{module}.py")
            loaded = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = loaded
            spec.loader.exec_module(loaded)
            setattr(sys.modules["look2hear.layers"], module, loaded)
        spec = importlib.util.spec_from_file_location(
            "look2hear.models.tiger", root / "look2hear" / "models" / "tiger.py"
        )
        if spec is None or spec.loader is None:
            raise ExportSkipped("cannot load look2hear/models/tiger.py")
        loaded = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = loaded
        spec.loader.exec_module(loaded)
        return loaded.TIGER


def _adaptive_pool(torch: Any) -> Any:
    """``F.adaptive_avg_pool1d`` written as static slices, so ONNX can trace it.

    The torch exporter refuses the operator unless the input length is an exact
    multiple of the output size in every traced call. The slice version is the
    same function (uneven bins and all) with constant indices.
    """

    def adaptive_avg_pool1d(x: Any, output_size: int) -> Any:
        length = x.shape[-1]
        bins = []
        for index in range(output_size):
            start = (index * length) // output_size
            end = -(-((index + 1) * length) // output_size)
            bins.append(x[..., start:end].mean(dim=-1, keepdim=True))
        return torch.cat(bins, dim=-1)

    return adaptive_avg_pool1d


def _tiger_mask_net(torch: Any, model: Any) -> Any:
    """TIGER from complex spectrum to per-source complex masks.

    ``torch.stft``/``torch.istft`` do not export to ONNX (aten::stft and
    aten::istft have no exporter), so the graph starts after the STFT and ends
    before the iSTFT. The stage does those two steps in NumPy with the same
    centred, reflect-padded, periodic-hann framing.
    """

    class TigerMaskNet(torch.nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.m = inner

        def forward(self, spec_ri: Any) -> Any:  # [B, 2, F, T]
            m = self.m
            batch = spec_ri.shape[0]
            # Keep real and imaginary as plain tensors: aten::complex has no
            # ONNX exporter, and every step here is real arithmetic anyway.
            subband_ri = []
            band_idx = 0
            for width in m.band_width:
                subband_ri.append(spec_ri[:, :, band_idx : band_idx + width].contiguous())
                band_idx += width
            features = [
                m.BN[i](subband_ri[i].reshape(batch, width * 2, -1))
                for i, width in enumerate(m.band_width)
            ]
            features = torch.stack(features, 1)  # B, nband, N, T
            separated = m.separator(features.view(batch, m.nband, m.feature_dim, -1))
            separated = separated.view(batch, m.nband, m.feature_dim, -1)
            estimates = []
            for i, width in enumerate(m.band_width):
                this = m.mask[i](separated[:, i]).view(
                    batch, 2, 2, m.num_output, width, -1
                )
                mask = this[:, 0] * torch.sigmoid(this[:, 1])  # B, 2, K, BW, T
                mask_real = mask[:, 0]
                mask_imag = mask[:, 1]
                mask_real = mask_real - (mask_real.sum(1).unsqueeze(1) - 1) / m.num_output
                mask_imag = mask_imag - mask_imag.sum(1).unsqueeze(1) / m.num_output
                real = subband_ri[i][:, 0].unsqueeze(1)
                imag = subband_ri[i][:, 1].unsqueeze(1)
                est_real = real * mask_real - imag * mask_imag
                est_imag = real * mask_imag + imag * mask_real
                estimates.append(torch.stack([est_real, est_imag], dim=2))  # B,K,2,BW,T
            return torch.cat(estimates, dim=3)  # B, K, 2, F, T

    return TigerMaskNet(model)


def export_tiger(models_root: Path, onnx_dir: Path, force: bool) -> Path:
    """TIGER-speech mask net: spec[1,2,F,T] -> estimates[1,2,2,F,T]."""
    target = onnx_dir / "tiger_speech.onnx"
    if target.exists() and not force:
        return target
    tiger_class = _load_tiger_class()

    torch = _torch()
    import inspect
    import json

    import numpy as np
    from safetensors.torch import load_file

    model_dir = models_root / "separate" / "TIGER-speech"
    weights = model_dir / "model.safetensors"
    if not weights.is_file():
        raise ExportSkipped(f"weights not found: {weights}")
    memory_guard(2.0, "TIGER export")
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    allowed = set(inspect.signature(tiger_class.__init__).parameters)
    model = tiger_class(**{key: value for key, value in config.items() if key in allowed})
    missing, unexpected = model.load_state_dict(load_file(str(weights)), strict=False)
    if missing:
        raise ExportFailed(
            f"TIGER checkpoint missing {len(missing)} keys (e.g. {missing[:3]}), "
            f"{len(unexpected)} unexpected"
        )
    model.eval()
    win = int(config.get("win", 640))
    bins = win // 2 + 1
    net = _tiger_mask_net(torch, model)
    # TIGER pools the time axis with adaptive_avg_pool1d, which the ONNX
    # exporter only traces when that axis is a constant. Export the 4 s block
    # the model was trained on; the stage feeds fixed-size blocks.
    frames = 400
    dummy = torch.from_numpy(np.zeros((1, 2, bins, frames), dtype=np.float32))

    # The exporter refuses adaptive_avg_pool1d on this graph; the static-slice
    # version is the same function and traces cleanly.
    functional = torch.nn.functional
    original_pool = functional.adaptive_avg_pool1d
    functional.adaptive_avg_pool1d = _adaptive_pool(torch)
    try:
        sample = torch.randn(4, 7, 335)
        with torch.no_grad():
            patched = functional.adaptive_avg_pool1d(sample, 5)
            matching = original_pool(sample, 5)
        drift = float((patched - matching).abs().max())
        if drift > 1e-5:
            raise ExportFailed(f"adaptive-pool rewrite differs by {drift:.2e}")
        log(f"  adaptive-pool rewrite max abs diff: {drift:.2e}")
        _export_torch(net, (dummy,), target, ["spec"], ["estimates"], {})

        from src.runtime.ort_session import create_cpu_session

        probe = np.random.default_rng(0).normal(
            size=(1, 2, bins, frames)
        ).astype(np.float32)
        output = create_cpu_session(target).run(None, {"spec": probe})[0]
        expected = (1, 2, 2, bins, frames)
        check_output = output
        with torch.no_grad():
            check_reference = net(torch.from_numpy(probe)).numpy()
    finally:
        functional.adaptive_avg_pool1d = original_pool
    output = check_output
    expected = (1, 2, 2, bins, frames)
    if tuple(output.shape) != expected:
        raise ExportFailed(f"TIGER output shape {output.shape}, expected {expected}")
    similarity = _cosine(check_reference, output)
    log(f"  TIGER ONNX vs PyTorch cosine: {similarity:.6f}, shape {tuple(output.shape)}")
    if similarity < 0.99:
        raise ExportFailed(f"TIGER ONNX drifted from PyTorch (cosine {similarity:.4f})")
    return target


def export_pyannote(models_root: Path, onnx_dir: Path, force: bool) -> Path:
    """community-1 segmentation -> waveform[1,1,samples] -> powerset scores."""
    target = onnx_dir / "pyannote_community1_seg.onnx"
    if target.exists() and not force:
        return target
    try:
        from pyannote.audio import Model
    except ImportError as exc:
        raise ExportSkipped(
            "pip install 'pyannote.audio>=4.0'; the segmentation checkpoint has no "
            "standalone graph, so pyannote.audio is what can trace it"
        ) from exc

    torch = _torch()
    import numpy as np

    model_dir = models_root / "diarize" / "pyannote-community-1" / "segmentation"
    if not model_dir.is_dir():
        raise ExportSkipped(f"segmentation checkpoint not found: {model_dir}")
    model = Model.from_pretrained(str(model_dir))
    model.eval()
    sample_count = 16_000 * 10

    class Segmentation(torch.nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, waveform: Any) -> Any:
            output = self.inner(waveform)
            if isinstance(output, (tuple, list)):
                output = output[0]
            return output

    dummy = torch.from_numpy(np.zeros((1, 1, sample_count), dtype=np.float32))
    try:
        _export_torch(
            Segmentation(model),
            (dummy,),
            target,
            ["waveform"],
            ["scores"],
            {"waveform": {2: "samples"}, "scores": {1: "frames"}},
        )
    except Exception as exc:  # noqa: BLE001 - custom ops are expected here
        raise ExportSkipped(
            f"pyannote segmentation did not trace cleanly ({exc}); Stage 3 keeps "
            "pyannote.audio 4.x for segmentation and uses ONNX WeSpeaker for "
            "embeddings (the documented fallback)"
        ) from exc
    return target


def export_whisper(
    models_root: Path, onnx_dir: Path, force: bool, threads: int = 12
) -> list[Path]:
    """whisper-large-v3-urdu encoder + merged decoder, INT8 dynamic."""
    encoder = onnx_dir / "whisper_urdu_encoder.int8.onnx"
    decoder = onnx_dir / "whisper_urdu_decoder_merged.int8.onnx"
    if encoder.exists() and decoder.exists() and not force:
        return [encoder, decoder]
    try:
        from optimum.exporters.onnx import main_export
    except ImportError as exc:
        raise ExportSkipped(
            "pip install 'optimum[onnxruntime]' transformers; then scripts can "
            "export the checkpoint with optimum"
        ) from exc

    source = models_root / "asr" / "whisper-large-v3-urdu"
    tokenizer_source = models_root / "asr" / "faster-whisper-large-v3"
    if not source.is_dir():
        raise ExportSkipped(f"checkpoint not found: {source}")
    memory_guard(9.0, "Whisper large-v3 ONNX export")

    staging = onnx_dir / "whisper_urdu_fp32"
    # optimum writes external weights next to each graph; leftovers from an
    # earlier exporter version make it fail on a missing ``*.onnx.data``.
    if staging.exists() and force:
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "preprocessor_config.json"):
        origin = tokenizer_source / name
        if origin.is_file():
            shutil.copy2(origin, staging / name)
    # The torch-dynamo exporter writes the encoder's external weights as
    # ``encoder_model.onnx_data`` but the graph points at
    # ``encoder_model.onnx.data``, so optimum fails while optimizing it. The
    # torchscript exporter writes the names consistently.
    import torch.onnx

    torch_export = torch.onnx.export

    def _legacy_torch_export(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("dynamo", False)
        return torch_export(*args, **kwargs)

    torch.onnx.export = _legacy_torch_export  # type: ignore[assignment]
    try:
        main_export(
            model_name_or_path=str(source),
            output=str(staging),
            task="automatic-speech-recognition",
            opset=17,
            no_post_process=False,
            legacy=True,
        )
    finally:
        torch.onnx.export = torch_export  # type: ignore[assignment]
    produced_encoder = staging / "encoder_model.onnx"
    produced_decoder = staging / "decoder_model_merged.onnx"
    for artifact in (produced_encoder, produced_decoder):
        if not artifact.is_file():
            raise ExportFailed(f"optimum did not produce {artifact.name}")
    _quantize(produced_encoder, encoder)
    _quantize(produced_decoder, decoder)
    return [encoder, decoder]


def export_ct2(models_root: Path, onnx_dir: Path, force: bool) -> Path:
    """CTranslate2 INT8 copy of whisper-large-v3-urdu (fast low-RAM path)."""
    target = onnx_dir / "faster-whisper-large-v3-urdu-int8"
    if (target / "model.bin").is_file() and not force:
        return target
    try:
        import ctranslate2
    except ImportError as exc:
        raise ExportSkipped("pip install ctranslate2") from exc

    source = models_root / "asr" / "whisper-large-v3-urdu"
    if not source.is_dir():
        raise ExportSkipped(f"checkpoint not found: {source}")
    memory_guard(6.0, "CTranslate2 conversion")
    converter = ctranslate2.converters.TransformersConverter(str(source))
    # ``force`` also overwrites the empty directory this exporter used to make
    # before converting; the converter creates the directory itself.
    converter.convert(str(target), quantization="int8", force=True)
    if not (target / "model.bin").is_file():
        raise ExportFailed(f"CTranslate2 produced no model.bin in {target}")
    return target


def export_qwen_cpu(models_root: Path, onnx_dir: Path, force: bool) -> Path:
    """Optional Qwen3-32B INT4 CPU folder for onnxruntime-genai."""
    target = onnx_dir / "qwen3-32b-int4-cpu"
    if target.is_dir() and any(target.iterdir()) and not force:
        return target
    source = models_root / "llm" / "Qwen3-32B-AWQ"
    code = (
        f"python -m onnxruntime_genai.models.builder -m {source} "
        f"-o {target} -p int4 -e cpu"
    )
    try:
        import onnxruntime_genai.models.builder  # noqa: F401
    except ImportError:
        raise ExportSkipped(
            "pip install onnxruntime-genai; then run: " + code
        )
    memory_guard(30.0, "Qwen3-32B INT4 conversion")
    target.mkdir(parents=True, exist_ok=True)
    raise ExportSkipped(
        "conversion needs the model-builder cache and about 30 GB free disk; run: " + code
    )


EXPORTERS: dict[str, Callable[..., Any]] = {
    "mossformer2": export_mossformer2,
    "wespeaker": export_wespeaker,
    "tiger": export_tiger,
    "pyannote": export_pyannote,
    "whisper": export_whisper,
    "ct2": export_ct2,
    "qwen3": export_qwen_cpu,
}

ARTIFACTS: dict[str, tuple[str, ...]] = {
    "mossformer2": ("mossformer2_se_48k.onnx",),
    "wespeaker": ("wespeaker_resnet34.onnx",),
    "tiger": ("tiger_speech.onnx",),
    "pyannote": ("pyannote_community1_seg.onnx",),
    "whisper": (
        "whisper_urdu_encoder.int8.onnx",
        "whisper_urdu_decoder_merged.int8.onnx",
    ),
    "ct2": ("faster-whisper-large-v3-urdu-int8/model.bin",),
    "qwen3": ("qwen3-32b-int4-cpu",),
}


def run(args: argparse.Namespace) -> int:
    models_root = Path(args.models_root)
    onnx_dir = Path(args.onnx_dir) if args.onnx_dir else models_root / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    names = list(EXPORTERS) if args.model == ["all"] else args.model

    log(f"models root : {models_root}")
    log(f"onnx output : {onnx_dir}")
    log(f"threads     : {args.threads}")
    skipped: list[tuple[str, str]] = []
    failed: list[tuple[str, str]] = []
    done: list[Path] = []

    for name in names:
        exporter = EXPORTERS[name]
        log(f"\n[{name}]")
        if args.dry_run:
            present = [str(onnx_dir / rel) for rel in ARTIFACTS[name]]
            state = "present" if all(Path(p).exists() for p in present) else "missing"
            log(f"  would export -> {present} ({state})")
            continue
        try:
            kwargs: dict[str, Any] = {"force": args.force}
            if name == "whisper":
                kwargs["threads"] = args.threads
            result = exporter(models_root, onnx_dir, **kwargs)
        except ExportSkipped as exc:
            log(f"  SKIPPED: {exc}")
            skipped.append((name, str(exc)))
            continue
        except ExportFailed as exc:
            log(f"  FAILED: {exc}")
            failed.append((name, str(exc)))
            continue
        except Exception as exc:  # noqa: BLE001 - report, never crash the whole run
            log(f"  FAILED: {type(exc).__name__}: {exc}")
            failed.append((name, f"{type(exc).__name__}: {exc}"))
            continue

        paths = result if isinstance(result, list) else [result]
        for path in paths:
            path = Path(path)
            if not args.no_verify and path.suffix == ".onnx":
                metrics = verify_artifact(path, args.threads)
                log(
                    f"  OK {path.name} [{path.stat().st_size / 1e6:.1f} MB] "
                    f"intra_op={metrics['intra_op_threads']:.0f} provider=CPU"
                )
            else:
                log(f"  OK {path}")
            done.append(path)

    log("\n--- summary ---")
    log(f"exported/verified: {len(done)}")
    for name, reason in skipped:
        log(f"skipped {name}: {reason}")
    for name, reason in failed:
        log(f"failed  {name}: {reason}")
    if failed:
        return 1
    if skipped:
        log(
            "Some models were skipped. Stage 3 can run pyannote 4.x for segmentation, "
            "and Stage 2/4 need their ONNX artifacts before the pipeline can run."
        )
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        choices=[*EXPORTERS, "all"],
        default=None,
        help="model to export (repeatable, default: all)",
    )
    parser.add_argument("--force", action="store_true", help="re-export existing files")
    parser.add_argument("--models-root", default=os.getenv("AI_MODELS_ROOT", "/app/models"))
    parser.add_argument("--onnx-dir", default=None)
    parser.add_argument("--threads", type=int, default=int(os.getenv("AI_CPU_THREADS", "12")))
    parser.add_argument("--no-verify", action="store_true", help="skip the CPU load check")
    parser.add_argument("--dry-run", action="store_true", help="show the plan only")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.model:
        args.model = ["all"]
    return run(args)


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())

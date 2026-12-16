from __future__ import annotations

import pytest

from src.pipeline.vram import VRAMConflictError, VRAMError, VRAMManager


def test_second_stage_cannot_take_the_gpu():
    manager = VRAMManager(device="cpu", strict=True)
    with manager.lease("denoise", ("demucs",)):
        with pytest.raises(VRAMConflictError):
            with manager.lease("diarize"):
                pass
    assert manager.owner is None


def test_leaked_model_fails_the_lease():
    manager = VRAMManager(device="cpu", strict=True)
    with pytest.raises(VRAMError):
        with manager.lease("diarize", ("pyannote",)):
            manager.register("pyannote", object())
    assert manager.resident == ()
    assert manager.owner is None


def test_non_strict_mode_preempts_instead_of_failing():
    manager = VRAMManager(device="cpu", strict=False)
    with manager.lease("a"):
        manager.register("m", object())
        with manager.lease("b"):
            assert manager.resident == ()
    assert manager.owner is None


def test_cpu_snapshot_exposes_no_gpu_metrics():
    manager = VRAMManager(device="cpu")
    snapshot = manager.snapshot()
    assert snapshot.allocated_mb is None
    assert snapshot.as_metrics() == {}


def test_registration_outside_a_lease_is_rejected():
    with pytest.raises(VRAMError):
        VRAMManager(device="cpu").register("m", object())


def test_release_is_idempotent():
    manager = VRAMManager(device="cpu")
    manager.release()
    manager.release()
    assert manager.resident == ()

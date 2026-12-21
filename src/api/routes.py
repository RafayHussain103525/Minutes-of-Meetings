"""HTTP API: upload a meeting, poll it, fetch transcript / diarization / minutes."""

from __future__ import annotations

import ipaddress
import re
import uuid
from pathlib import Path
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse

from config.settings import Settings
from src.api.deps import DispatchFn, dispatch_dep, repo_dep, settings_dep
from src.db import JobRepository
from src.schemas.diarization import DiarizationResult
from src.schemas.jobs import JobAccepted, JobFromUrl, JobRecord, JobStatus
from src.schemas.mom import MinutesOfMeeting
from src.llm.client import LLMError
from src.schemas.transcript import MergedDialogue, RawTranscript
from src.stages.llm_postprocess import regenerate_minutes
from src.utils.logging import get_logger

log = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["jobs"])

_SPEAKER_ID = re.compile(r"^SPK_\d{2,3}$")

# Recordings are fetched from Zoom / Drive style share links. Keep the API from
# being used as a proxy into the host's own network.
_CONTENT_TYPE_SUFFIX = {
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/flac": ".flac",
    "audio/ogg": ".ogg",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/x-matroska": ".mkv",
}


def _get_or_404(repo: JobRepository, job_id: str) -> JobRecord:
    record = repo.get(job_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"unknown job {job_id}")
    return record


def _validate_remote_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="url must start with http:// or https://"
        )
    host = (parsed.hostname or "").strip()
    if not host:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="url has no host")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return  # a DNS name: resolution happens in httpx
    if address.is_private or address.is_loopback or address.is_link_local or address.is_reserved:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="refusing to fetch a recording from a private address",
        )


async def download_to_file(
    url: str, destination: Path, limit: int, token: str | None = None
) -> str:
    """Stream a remote recording to ``destination``; return the content type."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    timeout = httpx.Timeout(60.0, connect=30.0, read=300.0, write=60.0)
    content_type = ""
    written = 0
    async with httpx.AsyncClient(follow_redirects=True, timeout=timeout) as client:
        async with client.stream("GET", url, headers=headers) as response:
            response.raise_for_status()
            content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
            with destination.open("wb") as stream:
                async for chunk in response.aiter_bytes(1024 * 1024):
                    written += len(chunk)
                    if limit > 0 and written > limit:
                        raise HTTPException(
                            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            detail=f"recording exceeds the configured limit",
                        )
                    stream.write(chunk)
    if written == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="empty recording")
    return content_type


def _queue_job(
    *,
    repo: JobRepository,
    dispatch: DispatchFn,
    settings: Settings,
    destination: Path,
    filename: str,
) -> JobAccepted:
    job_id = destination.stem
    record = JobRecord(
        id=job_id,
        source_filename=filename,
        source_path=str(destination),
        work_dir=str(settings.job_dir(job_id)),
    )
    repo.create(record)
    try:
        dispatch(job_id, str(destination))
    except Exception as exc:  # broker down / misconfigured queue
        log.error("job.dispatch_failed", job_id=job_id, error=str(exc))
        repo.update(
            job_id,
            status=JobStatus.FAILED,
            error=f"could not queue job: {exc}",
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="job queue unavailable; the upload was stored but not processed",
        ) from exc

    log.info("job.accepted", job_id=job_id, filename=filename)
    return JobAccepted(job_id=job_id, status=JobStatus.QUEUED, detail="queued on the GPU worker")


def _artifact_path(record: JobRecord, name: str) -> Path:
    path = Path(record.work_dir) / name
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"{name} is not available (job status: {record.status.value})",
        )
    return path


@router.post("/jobs", response_model=JobAccepted, status_code=status.HTTP_202_ACCEPTED)
async def create_job(
    file: UploadFile = File(...),
    settings: Settings = Depends(settings_dep),
    repo: JobRepository = Depends(repo_dep),
    dispatch: DispatchFn = Depends(dispatch_dep),
) -> JobAccepted:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in settings.audio.allowed_suffixes:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"unsupported file type {suffix!r}; allowed: {list(settings.audio.allowed_suffixes)}",
        )

    settings.ensure_directories()
    job_id = uuid.uuid4().hex
    destination = settings.uploads_dir / f"{job_id}{suffix}"
    limit = settings.api.max_upload_mb * 1024 * 1024
    written = 0
    try:
        with destination.open("wb") as stream:
            while chunk := await file.read(settings.api.upload_chunk_bytes):
                written += len(chunk)
                if limit > 0 and written > limit:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"upload exceeds {settings.api.max_upload_mb} MB",
                    )
                stream.write(chunk)
    except HTTPException:
        destination.unlink(missing_ok=True)
        raise
    except OSError as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_507_INSUFFICIENT_STORAGE,
            detail=f"could not store upload: {exc}",
        ) from exc
    finally:
        await file.close()

    if written == 0:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="empty upload")

    return _queue_job(
        repo=repo,
        dispatch=dispatch,
        settings=settings,
        destination=destination,
        filename=file.filename or destination.name,
    )


@router.post("/jobs/from-url", response_model=JobAccepted, status_code=status.HTTP_202_ACCEPTED)
async def create_job_from_url(
    payload: JobFromUrl,
    settings: Settings = Depends(settings_dep),
    repo: JobRepository = Depends(repo_dep),
    dispatch: DispatchFn = Depends(dispatch_dep),
) -> JobAccepted:
    """Import a recording from a link instead of an upload.

    This is how a Zoom cloud recording or a Google Meet recording already saved
    to Drive gets in: paste the share link (plus a bearer token when the link
    needs one). Joining a live meeting needs a recorder bot, which this service
    does not run, so a live Meet/Zoom call cannot be captured here.
    """
    _validate_remote_url(payload.url)
    settings.ensure_directories()

    name = payload.filename or Path(urlparse(payload.url).path).name
    suffix = Path(name).suffix.lower()
    if suffix not in settings.audio.allowed_suffixes:
        suffix = ""
    job_id = uuid.uuid4().hex
    destination = settings.uploads_dir / f"{job_id}{suffix or '.part'}"
    limit = settings.api.max_upload_mb * 1024 * 1024

    try:
        content_type = await download_to_file(payload.url, destination, limit, payload.access_token)
        if not suffix:
            suffix = _CONTENT_TYPE_SUFFIX.get(content_type, "")
            if suffix not in settings.audio.allowed_suffixes:
                raise HTTPException(
                    status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                    detail=(
                        f"could not tell the file type from the link or its content type "
                        f"({content_type or 'unknown'}); give a file name with an allowed suffix"
                    ),
                )
            renamed = destination.with_suffix(suffix)
            destination.replace(renamed)
            destination = renamed
    except HTTPException:
        destination.unlink(missing_ok=True)
        raise
    except httpx.HTTPStatusError as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"the recording host answered {exc.response.status_code}",
        ) from exc
    except (httpx.HTTPError, OSError) as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"could not fetch the recording: {exc}",
        ) from exc

    filename = payload.filename or Path(urlparse(payload.url).path).name or destination.name
    return _queue_job(
        repo=repo,
        dispatch=dispatch,
        settings=settings,
        destination=destination,
        filename=filename,
    )


@router.get("/jobs", response_model=list[JobRecord])
def list_jobs(
    limit: int = Query(default=50, ge=1, le=500),
    repo: JobRepository = Depends(repo_dep),
) -> list[JobRecord]:
    return repo.list(limit=limit)


@router.get("/jobs/{job_id}", response_model=JobRecord)
def get_job(job_id: str, repo: JobRepository = Depends(repo_dep)) -> JobRecord:
    return _get_or_404(repo, job_id)


@router.get("/jobs/{job_id}/transcript", response_model=MergedDialogue)
def get_transcript(job_id: str, repo: JobRepository = Depends(repo_dep)) -> MergedDialogue:
    record = _get_or_404(repo, job_id)
    return MergedDialogue.model_validate_json(
        _artifact_path(record, "dialogue.json").read_text(encoding="utf-8")
    )


@router.get("/jobs/{job_id}/transcript/raw", response_model=RawTranscript)
def get_raw_transcript(job_id: str, repo: JobRepository = Depends(repo_dep)) -> RawTranscript:
    record = _get_or_404(repo, job_id)
    return RawTranscript.model_validate_json(
        _artifact_path(record, "raw_transcript.json").read_text(encoding="utf-8")
    )


@router.get("/jobs/{job_id}/mom", response_model=MinutesOfMeeting)
def get_mom(job_id: str, repo: JobRepository = Depends(repo_dep)) -> MinutesOfMeeting:
    record = _get_or_404(repo, job_id)
    return MinutesOfMeeting.model_validate_json(
        _artifact_path(record, "mom.json").read_text(encoding="utf-8")
    )


@router.post("/jobs/{job_id}/minutes", response_model=MinutesOfMeeting)
def regenerate_job_minutes(
    job_id: str,
    settings: Settings = Depends(settings_dep),
    repo: JobRepository = Depends(repo_dep),
) -> MinutesOfMeeting:
    """Write the minutes again from ``dialogue.json`` (no ASR rerun).

    A finished job already holds the dialogue; only Stage 7 needs to run again, so
    fixing the LLM does not cost a full pipeline pass. The call is synchronous
    and may take minutes on a CPU model.
    """
    record = _get_or_404(repo, job_id)
    work_dir = Path(record.work_dir)
    if not (work_dir / "dialogue.json").is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"dialogue.json is not available (job status: {record.status.value})",
        )
    try:
        mom, _metrics, _warnings = regenerate_minutes(work_dir, settings)
    except LLMError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    return mom


@router.get("/jobs/{job_id}/diarization", response_model=DiarizationResult)
def get_diarization(job_id: str, repo: JobRepository = Depends(repo_dep)) -> DiarizationResult:
    record = _get_or_404(repo, job_id)
    return DiarizationResult.model_validate_json(
        _artifact_path(record, "diarization.json").read_text(encoding="utf-8")
    )


@router.get("/jobs/{job_id}/tracks/{speaker_id}")
def get_track(
    job_id: str, speaker_id: str, repo: JobRepository = Depends(repo_dep)
) -> FileResponse:
    if not _SPEAKER_ID.match(speaker_id):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="invalid speaker id")
    record = _get_or_404(repo, job_id)
    path = Path(record.work_dir) / "tracks" / f"{speaker_id}.wav"
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"track {speaker_id} not found"
        )
    return FileResponse(path, media_type="audio/wav", filename=f"{job_id}_{speaker_id}.wav")

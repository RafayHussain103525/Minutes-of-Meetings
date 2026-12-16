"""Artifact storage: local filesystem (default) or MinIO/S3 mirror."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from config.settings import Settings
from src.utils.logging import get_logger

log = get_logger(__name__)


class StorageBackend(Protocol):
    def put_file(self, local_path: Path, key: str) -> str: ...


class LocalStorage:
    """Copy artifacts into a flat, job-scoped directory tree."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def put_file(self, local_path: Path, key: str) -> str:
        destination = self.base_dir / key
        destination.parent.mkdir(parents=True, exist_ok=True)
        if local_path.resolve() != destination.resolve():
            destination.write_bytes(Path(local_path).read_bytes())
        return str(destination)


class S3Storage:
    """MinIO / S3 mirror. boto3 is imported lazily so local runs stay light."""

    def __init__(self, settings: Settings) -> None:
        import boto3  # local dependency, imported only when enabled

        self.bucket = settings.storage.bucket
        self._client = boto3.client(
            "s3",
            endpoint_url=settings.storage.endpoint_url,
            region_name=settings.storage.region,
            aws_access_key_id=(
                settings.storage.access_key.get_secret_value() if settings.storage.access_key else None
            ),
            aws_secret_access_key=(
                settings.storage.secret_key.get_secret_value() if settings.storage.secret_key else None
            ),
        )
        self._ensure_bucket()

    def _ensure_bucket(self) -> None:
        from botocore.exceptions import ClientError

        try:
            self._client.head_bucket(Bucket=self.bucket)
        except ClientError:
            log.info("storage.create_bucket", bucket=self.bucket)
            self._client.create_bucket(Bucket=self.bucket)

    def put_file(self, local_path: Path, key: str) -> str:
        self._client.upload_file(str(local_path), self.bucket, key)
        return f"s3://{self.bucket}/{key}"


def build_storage(settings: Settings) -> StorageBackend | None:
    """Return a mirror backend, or ``None`` when the work dir is the source of truth."""
    if settings.storage.backend == "local":
        return None
    try:
        return S3Storage(settings)
    except Exception as exc:  # pragma: no cover - network dependent
        log.warning("storage.unavailable", backend=settings.storage.backend, error=str(exc))
        return None

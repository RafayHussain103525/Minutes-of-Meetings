from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from config.settings import DatabaseSettings, Settings
from src.api.deps import dispatch_dep, repo_dep, settings_dep
from src.api.main import create_app
from src.schemas.jobs import JobRecord
from src.schemas.transcript import DialogueTurn, MergedDialogue


class FakeRepo:
    def __init__(self) -> None:
        self.records: dict[str, JobRecord] = {}

    def create(self, record: JobRecord) -> JobRecord:
        self.records[record.id] = record
        return record

    def get(self, job_id: str) -> JobRecord | None:
        return self.records.get(job_id)

    def list(self, limit: int = 50, status=None) -> list[JobRecord]:
        return list(self.records.values())[:limit]

    def update(self, job_id: str, **fields) -> JobRecord | None:
        record = self.records.get(job_id)
        if record is None:
            return None
        for key, value in fields.items():
            if value is not None and hasattr(record, key):
                setattr(record, key, value)
        return record


@pytest.fixture
def api(tmp_path: Path):
    settings = Settings(
        data_dir=tmp_path / "data",
        model_cache_dir=tmp_path / "models",
        device="cpu",
        log_json=False,
        database=DatabaseSettings(url=f"sqlite+pysqlite:///{(tmp_path / 'jobs.db').as_posix()}"),
    )
    repo = FakeRepo()
    dispatched: list[tuple[str, str]] = []

    def fake_dispatch(job_id: str, source_path: str) -> str:
        dispatched.append((job_id, source_path))
        return job_id

    app = create_app(settings)
    app.dependency_overrides[settings_dep] = lambda: settings
    app.dependency_overrides[repo_dep] = lambda: repo
    app.dependency_overrides[dispatch_dep] = lambda: fake_dispatch
    with TestClient(app) as client:
        yield client, repo, dispatched, settings


def test_healthz(api):
    client, _, _, _ = api
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_upload_queues_a_job(api):
    client, repo, dispatched, settings = api
    response = client.post(
        "/api/v1/jobs",
        files={"file": ("meeting.wav", b"RIFF....WAVEfmt ", "audio/wav")},
    )
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    assert len(dispatched) == 1
    assert dispatched[0][0] == job_id
    stored = settings.uploads_dir / f"{job_id}.wav"
    assert stored.is_file()
    record = repo.get(job_id)
    assert record is not None
    assert record.source_filename == "meeting.wav"


def test_upload_rejects_unknown_container(api):
    client, _, dispatched, _ = api
    response = client.post(
        "/api/v1/jobs", files={"file": ("notes.txt", b"hello", "text/plain")}
    )
    assert response.status_code == 415
    assert dispatched == []


def test_unknown_job_is_404(api):
    client, _, _, _ = api
    assert client.get("/api/v1/jobs/nope").status_code == 404


def test_transcript_unavailable_before_pipeline_runs(api):
    client, repo, _, settings = api
    record = JobRecord(
        id="job1",
        source_filename="meeting.wav",
        source_path=str(settings.uploads_dir / "job1.wav"),
        work_dir=str(settings.job_dir("job1")),
    )
    repo.create(record)
    response = client.get("/api/v1/jobs/job1/transcript")
    assert response.status_code == 404
    assert "not available" in response.json()["detail"]


def test_transcript_served_once_written(api):
    client, repo, _, settings = api
    work_dir = Path(settings.job_dir("job2"))
    work_dir.mkdir(parents=True, exist_ok=True)
    dialogue = MergedDialogue(
        audio_path="clean.wav",
        duration_s=4.0,
        speakers=["SPK_01"],
        turns=[
            DialogueTurn(
                turn_id="T0001",
                start=0.0,
                end=2.0,
                speaker_id="SPK_01",
                text_native="دفتر",
                text_roman="daftar",
            )
        ],
    )
    (work_dir / "dialogue.json").write_text(dialogue.model_dump_json(), encoding="utf-8")
    repo.create(
        JobRecord(
            id="job2",
            source_filename="meeting.wav",
            source_path=str(settings.uploads_dir / "job2.wav"),
            work_dir=str(work_dir),
        )
    )

    response = client.get("/api/v1/jobs/job2/transcript")
    assert response.status_code == 200
    body = response.json()
    assert body["turns"][0]["text_roman"] == "daftar"
    assert body["speakers"] == ["SPK_01"]


def test_dashboard_is_served_at_root(api):
    client, _, _, _ = api
    response = client.get("/")
    assert response.status_code == 200
    assert "Meeting Audio Intelligence" in response.text
    assert "from-url" in response.text


def test_import_from_url_queues_a_job(api, monkeypatch):
    client, repo, dispatched, settings = api

    async def fake_download(url: str, destination: Path, limit: int, token: str | None = None):
        destination.write_bytes(b"RIFF....WAVEfmt ")
        return "audio/wav"

    monkeypatch.setattr("src.api.routes.download_to_file", fake_download)
    response = client.post(
        "/api/v1/jobs/from-url",
        json={"url": "https://records.example.com/zoom/play", "filename": "sync.m4a"},
    )
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    assert dispatched == [(job_id, str(settings.uploads_dir / f"{job_id}.m4a"))]
    record = repo.get(job_id)
    assert record is not None
    assert record.source_filename == "sync.m4a"
    assert (settings.uploads_dir / f"{job_id}.m4a").is_file()


def test_import_from_url_uses_content_type_when_link_has_no_suffix(api, monkeypatch):
    client, repo, dispatched, settings = api

    async def fake_download(url: str, destination: Path, limit: int, token: str | None = None):
        destination.write_bytes(b"RIFF....WAVEfmt ")
        return "audio/wav"

    monkeypatch.setattr("src.api.routes.download_to_file", fake_download)
    response = client.post("/api/v1/jobs/from-url", json={"url": "https://drive.example.com/share/abc"})
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    assert (settings.uploads_dir / f"{job_id}.wav").is_file()
    assert not (settings.uploads_dir / f"{job_id}.part").exists()


def test_import_from_url_rejects_private_hosts(api):
    client, _, dispatched, _ = api
    response = client.post(
        "/api/v1/jobs/from-url", json={"url": "http://127.0.0.1:8000/secret.mp4"}
    )
    assert response.status_code == 400
    assert "private address" in response.json()["detail"]
    assert dispatched == []


def test_import_from_url_rejects_non_http_scheme(api):
    client, _, _, _ = api
    response = client.post("/api/v1/jobs/from-url", json={"url": "file:///etc/passwd"})
    assert response.status_code == 400


def test_track_path_traversal_is_rejected(api):
    client, _, _, _ = api
    response = client.get("/api/v1/jobs/job1/tracks/..%2F..%2Fetc%2Fpasswd")
    assert response.status_code in (400, 404)

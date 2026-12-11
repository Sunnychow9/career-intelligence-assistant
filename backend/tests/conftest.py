from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.embeddings import HashingEmbedder
from app.main import create_app

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "sample_data"


@pytest.fixture()
def settings() -> Settings:
    # No API key -> offline mode, so tests never hit the network or cost money.
    return replace(Settings(), anthropic_api_key=None, sample_data_dir=str(SAMPLE_DIR), load_samples_on_start=False)


@pytest.fixture()
def client(settings: Settings):
    app = create_app(settings, embedder=HashingEmbedder())
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def resume_text() -> str:
    return (SAMPLE_DIR / "resume.md").read_text()


@pytest.fixture()
def job_texts() -> list[str]:
    return [p.read_text() for p in sorted((SAMPLE_DIR / "jobs").glob("*.md"))]

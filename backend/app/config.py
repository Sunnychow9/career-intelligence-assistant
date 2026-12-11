"""Runtime configuration, read once from environment variables.

Everything tunable lives here so the rest of the code never touches os.environ.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # LLM
    anthropic_api_key: str | None = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY") or None)
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "claude-opus-5-5"))
    llm_effort: str = field(default_factory=lambda: os.getenv("LLM_EFFORT", "low"))
    llm_max_tokens: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "4000")))

    # Embeddings: "fastembed" (local ONNX model) or "hashing" (zero-dependency fallback)
    embedding_backend: str = field(default_factory=lambda: os.getenv("EMBEDDING_BACKEND", "fastembed"))
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))

    # Retrieval
    chunk_max_chars: int = field(default_factory=lambda: int(os.getenv("CHUNK_MAX_CHARS", "900")))
    top_k_resume: int = field(default_factory=lambda: int(os.getenv("TOP_K_RESUME", "4")))
    top_k_jobs: int = field(default_factory=lambda: int(os.getenv("TOP_K_JOBS", "6")))

    # Guardrails
    max_question_chars: int = field(default_factory=lambda: int(os.getenv("MAX_QUESTION_CHARS", "1000")))
    max_upload_bytes: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024))))

    # Misc
    load_samples_on_start: bool = field(default_factory=lambda: _env_bool("LOAD_SAMPLES_ON_START", False))
    sample_data_dir: str = field(default_factory=lambda: os.getenv("SAMPLE_DATA_DIR", "../sample_data"))
    cors_origins: str = field(default_factory=lambda: os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:8080"))

    @property
    def llm_enabled(self) -> bool:
        return bool(self.anthropic_api_key)


settings = Settings()

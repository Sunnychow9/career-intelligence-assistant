# Working agreement for AI coding assistants

This file is read automatically by Claude Code (and is a useful brief for any other assistant).
It's how I keep AI-generated code consistent with my own preferences across sessions.

## Project shape
- `backend/app/` FastAPI. HTTP code only in `main.py`; logic in `ingest.py`, `store.py`, `rag.py`, `skills.py`, `llm.py`, `guardrails.py`.
- `frontend/src/` React + Vite + TypeScript. All network calls go through `src/api.ts`.
- `sample_data/` fictional resume and job posts used for demos and tests.

## Rules
- Keep it simple: no new framework or dependency without a one-line justification in the PR/commit.
- Business logic must be testable without the network: tests run in offline mode with the hashing embedder.
- Every behaviour change comes with a test in `backend/tests/`. Run `make test` and `make lint` before committing.
- Never put secrets in code or logs. Log questions only through `guardrails.redact_pii`.
- Prompts live in `backend/app/llm.py` only. Changing the system prompt needs a note in the README "RAG decisions" section.
- Fit scoring stays deterministic (`skills.py`); the LLM explains numbers, it doesn't invent them.
- Python: type hints, dataclasses, ruff (line length 140). TypeScript: strict mode, no `any`.

## Don'ts
- Don't let the assistant rewrite whole files when a targeted edit will do.
- Don't accept generated tests that only assert the implementation's current output; they must encode intent.
- Don't add LangChain/LlamaIndex-style abstractions for a pipeline this small.

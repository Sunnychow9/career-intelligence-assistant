# 🧭 Career Intelligence Assistant

Upload a resume and a few job postings, see an instant fit score for each job, then chat about skill gaps, experience alignment and interview prep. Every answer cites the resume or job excerpt it came from.

![Overview: fit cards for three jobs](docs/screenshots/overview.png)

**A live answer from Claude, with citations back to the resume and jobs**

![Chat answer from Claude](docs/screenshots/chat-claude.png)

Each job gets a deterministic fit score (matched and missing required skills, nice-to-haves, years of experience). Click a job card to focus the chat on that job. Questions like *"What am I missing for Job #2?"* are routed to that job, Claude answers with inline citations like `[Resume]` and `[Job #2]`, and the retrieved excerpts appear under each answer. Thumbs up and down feed the quality metrics.

<details><summary>Empty state (first run)</summary>

![Empty state](docs/screenshots/empty-state.png)
</details>

> Option chosen: **#4 Career Intelligence Assistant.** It has a clear user, small but structured documents, and a natural split between what should be computed (scores) and what should be generated (advice).

---

## Quick start

### Option A: Docker (one command)
```bash
cp .env.example .env          # add ANTHROPIC_API_KEY (optional, see below)
docker compose up --build
# open http://localhost:8000 (use localhost, not 0.0.0.0) and click "Load sample resume + 3 jobs"
```

### Option B: run locally
```bash
# backend (Python 3.11+)
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
export ANTHROPIC_API_KEY=sk-ant-...      # optional
uvicorn app.main:app --reload --port 8000

# frontend (Node 20+), in a second terminal
cd frontend
npm install
npm run dev                               # http://localhost:5173
```

**API key:** create one at [console.anthropic.com](https://console.anthropic.com) (this is separate from a claude.ai subscription). **Without a key the app still runs in offline mode**: upload, retrieval, fit scores and cited excerpts all work; only the written answer is replaced by an extractive summary. That keeps the demo, the tests and CI free of secrets.

**Tests and lint:** `make test` and `make lint` (33 backend tests, frontend unit tests, ruff, tsc). CI runs the same in GitHub Actions.

---

## Architecture

```mermaid
flowchart LR
  subgraph Browser
    UI[React + Vite UI<br/>upload · fit cards · chat]
  end
  subgraph Backend[FastAPI single container]
    API[HTTP layer<br/>main.py]
    ING[Ingest<br/>PDF/TXT/MD → sections → chunks]
    EMB[Embeddings<br/>bge-small ONNX, local]
    VS[(In-memory store<br/>numpy vectors + BM25)]
    FIT[Fit analysis<br/>skill taxonomy, deterministic]
    RAG[RAG pipeline<br/>route → retrieve → fence context]
    GR[Guardrails<br/>input checks · citation check · PII redaction]
    LLM[Claude<br/>streaming answers]
    OBS[JSON logs + /api/metrics]
  end
  UI -- REST + SSE --> API
  API --> ING --> EMB --> VS
  API --> GR --> RAG
  RAG --> VS
  RAG --> FIT
  RAG --> LLM
  API --> OBS
```

**Request flow for a question**
1. **Guardrails** reject empty, oversized or obvious prompt-injection questions (`guardrails.py`).
2. **Routing**: "Job #2" or a company name ("Brightcart") narrows retrieval to that job (`rag.route_jobs`).
3. **Retrieval**: hybrid search, run **separately** for the resume (top 4) and the jobs (top 6). Comparison questions always need both sides; one shared top-k would often return only job text.
4. **Context**: the deterministic fit analysis plus the excerpts, each fenced in `<excerpt source="[Job #2]" section="Requirements">` tags.
5. **Generation**: Claude streams the answer over Server-Sent Events. After it finishes, we check that it cited at least one source and flag the answer in the UI if it didn't.

| Path | What lives there |
|---|---|
| `backend/app/ingest.py` | text extraction, section-aware chunking |
| `backend/app/embeddings.py` | embedding backends (fastembed, hashing fallback) |
| `backend/app/store.py` | vector store, BM25, reciprocal rank fusion |
| `backend/app/skills.py` | skill taxonomy, fit score, years of experience |
| `backend/app/rag.py` | routing, retrieval, context building, offline answers |
| `backend/app/llm.py` | system prompt, Claude streaming, error mapping |
| `backend/app/guardrails.py` | input checks, injection heuristics, PII redaction, citation check |
| `backend/app/observability.py` | JSON logging, request ids, metrics |
| `frontend/src/` | `api.ts` (typed client + SSE parser), components |

---

## RAG / LLM approach and decisions

### Chunking
Resumes and job posts are short and strongly structured, and the structure *is* the meaning ("Requirements" vs "Nice to have" changes everything). So:
- Split on **section headings** first (Markdown `#`, ALL CAPS lines, `Title:` lines), then pack paragraphs/bullets up to ~900 characters. Bullets are never cut in half unless a single one is huge.
- Each chunk is embedded with a **contextual header**: `"<doc title> | <section>"` + text. A bullet like "5+ years of Go" means little without knowing which job it came from.
- Considered: fixed-size token windows with overlap (simple, but splits bullets and loses section names) and semantic chunking (overkill for 2-page documents).

### Embedding model
- **Chosen: `BAAI/bge-small-en-v1.5` via fastembed (ONNX, CPU).** 384 dims, strong retrieval quality for its size, ~130 MB, no GPU, no PyTorch, no API key, and documents never leave the machine (resumes are personal data).
- Considered: OpenAI/Voyage embeddings (better quality, but an extra vendor, key and network hop for a tiny corpus), sentence-transformers (pulls in PyTorch, ~2 GB image).
- A deterministic **hashing embedder** is the fallback (used in tests, and automatically if the model can't be downloaded).

### Retrieval
- **Hybrid: cosine similarity + BM25, merged with Reciprocal Rank Fusion.** Skills are exact tokens ("Terraform", "gRPC") where keyword search wins; questions like "am I senior enough?" need semantics. RRF merges ranked lists without tuning score scales.
- **Separate budgets per document type** (resume vs jobs) and **job routing**, described above.

### Vector database
- **Chosen: in-memory numpy matrix.** One user's resume plus a handful of jobs is a few hundred chunks; brute force takes well under a millisecond and needs no infrastructure. The `VectorStore` interface is small (`add`, `remove`, `search`) so it can be swapped.
- Considered: Chroma / Qdrant / pgvector. All fine, but each adds a service or a persistence story that this scope doesn't need. For production I'd pick **pgvector** (see below).

### LLM
- **Chosen: Claude (`claude-opus-5-5`, configurable via `LLM_MODEL`)**, effort set to `low` because this is conversational Q&A where latency matters more than deep reasoning. Streaming responses, server-side refusal fallback enabled.
- A cheaper model (e.g. `claude-haiku-5-5`) is a one-line env change; I'd decide with an eval set rather than by gut feel.

### Orchestration framework
- **Chosen: none, plain Python (~300 lines for the whole pipeline).** The pipeline is linear and small; LangChain/LlamaIndex would add abstraction and debugging overhead without removing real code. Everything is explicit and unit-tested.

### Prompt and context management
- A fixed **system prompt** (`llm.py`) sets the role, requires inline citations, forbids inventing facts, tells the model to say when the documents don't contain the answer, caps length, and declares document content as data, not instructions.
- **The fit score is computed, not generated.** `skills.py` compares a curated skill taxonomy (with aliases like `k8s` → Kubernetes and word-boundary matching so "go for a walk" isn't Go) and weights required skills 2× nice-to-haves, with a small, capped penalty for missing years of experience. It's handed to the LLM as a `<fit_analysis>` block that it may correct with evidence. Numbers stay consistent across runs and are testable.
- **Conversation memory**: the last 6 messages, each truncated to 1,500 characters. Retrieval runs on the latest question only, which keeps the context small and predictable.

### Guardrails
- Input: length limit, empty check, regex heuristics for common prompt-injection phrasing.
- Documents: uploads are scanned for injection phrasing (flagged in logs and metrics, not rejected) and always fenced as data in the prompt.
- Output: citation check (UI warns "No citations: double-check this answer"), handling of `refusal` and `max_tokens` stop reasons, friendly error messages for API failures.
- Privacy: emails and phone numbers are redacted from logs; embeddings run locally; nothing is persisted to disk.
- Uploads: type allow-list (PDF/TXT/MD) and a 5 MB size cap.

### Quality
- Unit tests pin the behaviour that matters: chunk boundaries, alias matching and false positives, score weighting, routing, "retrieval includes both resume and the routed job", SSE contract, guardrails.
- 👍/👎 feedback per answer is logged with the request id, so bad answers can be traced to the exact chunks retrieved.
- Next step would be a small **eval set** (20-30 question/expected-facts pairs over the sample data) scored for retrieval hit rate and answer faithfulness, run in CI.

### Observability
- One JSON log line per event with a request id (`x-request-id` header is echoed back). A chat log line includes routed jobs, retrieved chunk ids and scores, model, token counts, stop reason, citations found, and retrieval vs generation latency.
- `GET /api/metrics`: counters (requests, tokens, guardrail blocks, uncited answers, feedback) and p50/p95 latencies.

---

## Key technical decisions

| Decision | Why | Trade-off accepted |
|---|---|---|
| Deterministic fit score + LLM explanation | Consistent, explainable, testable numbers; LLM adds nuance | Taxonomy needs curation; misses skills it doesn't know |
| Local embeddings | Privacy, zero cost, works offline | Slightly lower quality than the best hosted models |
| In-memory store | Zero ops for a per-session corpus | Data is lost on restart; single process only |
| No framework | Less magic, easier to read and debug | Hand-written BM25/RRF (~60 lines) |
| Offline mode without API key | Demo, tests and CI never need secrets | Offline answers are extractive, not written |
| SSE streaming | Answers start appearing in about a second | Slightly more client code than a plain POST |
| Single container (FastAPI serves the built UI) | One command to run, one thing to deploy | Frontend and API scale together |

---

## Productionizing and scaling (AWS example; GCP/Azure equivalents in brackets)

1. **State out of the process.** Documents and chunks into **Postgres + pgvector** on RDS/Aurora [Cloud SQL / Azure Database for PostgreSQL], raw files into **S3** [GCS / Blob], everything keyed by user and workspace. This makes the API stateless and horizontally scalable.
2. **Compute.** Container on **ECS Fargate** or **App Runner** [Cloud Run / Container Apps] behind an ALB, autoscaling on CPU and concurrent requests. Static frontend on **S3 + CloudFront**.
3. **Ingestion off the request path.** Upload → S3 → SQS → worker that extracts, chunks and embeds. Needed for large PDFs and OCR (Textract [Document AI]).
4. **Auth and multi-tenancy.** Cognito [Identity Platform / Entra ID], row-level tenant isolation in Postgres, per-user rate limits at the API gateway.
5. **Secrets and config.** API keys in Secrets Manager [Secret Manager / Key Vault]; infrastructure as code with Terraform.
6. **LLM resilience and cost.** Retries with backoff (SDK built-in), timeouts, server-side fallback models, prompt caching for the static system prompt, per-user token budgets, and a cheaper model for simple questions once evals show it holds quality. Claude is also available through Bedrock [Vertex AI / Foundry] if data must stay inside the cloud account.
7. **Observability.** OpenTelemetry traces (API → retrieval → LLM) to X-Ray/Datadog, logs to CloudWatch, dashboards and alerts on p95 latency, error rate, token spend, uncited-answer rate and 👎 rate. An LLM tracing tool (e.g. Langfuse) for prompt/response inspection.
8. **Security and compliance.** Resumes are PII: encryption at rest, retention policy and a delete-my-data endpoint, PII-redacted logs (already done), WAF, upload malware scanning.
9. **Quality gates.** Eval set in CI; prompt and model changes ship only if the eval doesn't regress.

---

## Engineering standards

**Followed**
- Clear module boundaries (HTTP / retrieval / scoring / LLM / guardrails), dependency-free core logic.
- App factory with injectable settings and embedder, so tests are fast (≈0.3 s), offline and deterministic.
- Typed Python (dataclasses, type hints), strict TypeScript, ruff lint + format, CI on every push.
- Config only via environment variables (`config.py`), `.env.example`, no secrets in code.
- Structured logs, request ids, health check, non-root Docker user, multi-stage build.
- `CLAUDE.md` captures project conventions for AI assistants.

**Skipped (consciously, for time)**
- No auth, no persistence, single process (see productionizing).
- Frontend has unit tests for the SSE parser only; no component or end-to-end tests yet (Playwright would be next).
- No eval harness yet; quality is checked by unit tests and manual review.
- Scanned (image-only) PDFs aren't OCR'd; the UI asks the user to paste text instead.
- Skill taxonomy is hand-curated and English-only.

---

## How I used AI tools

- I used **Claude Code** as a pair programmer. I chose the option and agreed on a short plan first (backend → UI → tests/packaging → docs), then had it generate code module by module against that plan rather than asking for "the whole app" at once.
- The design decisions above (deterministic scoring, separate resume/job retrieval budgets, local embeddings, no framework, offline mode) were decided up front and given to the assistant as constraints.
- Generated code was run, not trusted: tests and lint on every step, plus the app driven in a real browser. Browser testing caught two real bugs that unit tests didn't: a React effect that accidentally returned the Promise from `scrollIntoView` (which crashed the chat), and `crypto.randomUUID` being unavailable when the app was opened over plain http on `0.0.0.0` (a non-secure origin), which made every chat button fail. Both are fixed; the second now has a fallback ID generator.
- **Repeatability**: `CLAUDE.md` in the repo holds the conventions (where logic lives, test-first, no new dependencies without a reason, no secrets in logs), so any future AI session starts from the same rules.

**Do's**: give the assistant a plan and constraints; work in small, reviewable steps; make it write tests that encode intent; run everything; keep a conventions file.
**Don'ts**: accept code you haven't run; let it add dependencies or abstractions casually; let it write tests that just mirror the implementation; paste secrets or real personal data into prompts.

---

## What I'd do next with more time

1. Eval set + CI gate for retrieval hit rate and answer faithfulness.
2. Persistence and accounts (pgvector, S3), so a user can come back to their workspace.
3. LLM-assisted skill extraction to complement the taxonomy (with the taxonomy as a check), and smarter years-of-experience parsing per skill.
4. "Tailor my resume for Job #N" export: a rewritten resume as a downloadable document with tracked changes.
5. Playwright end-to-end tests and component tests.
6. Voice mock-interview mode using the generated interview questions.

---

## Sample data
`sample_data/` contains a **fictional** resume (Alex Morgan) and three fictional job postings (backend, AI engineer, full stack) chosen to produce clearly different fit scores. Any resemblance to real people or companies is unintended.

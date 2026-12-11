"""The retrieval-augmented question answering pipeline.

question
  -> guardrail check
  -> route: which job(s) does the question mention? (e.g. "Job #2", a company name)
  -> retrieve: top-k resume chunks + top-k job chunks (separate budgets, so a
     comparison question always sees both sides)
  -> context: fit analysis + fenced, labelled excerpts
  -> generate (Claude, streaming) or extractive fallback
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import Settings
from .skills import FitReport, analyze_fit
from .store import Document, ScoredChunk, VectorStore

_JOB_REF_RE = re.compile(r"\b(?:job|role|posting|position)\s*#?\s*(\d+)\b", re.I)
_TITLE_SPLIT_RE = re.compile(r"\s+(?:-|–|—|at|@|\|)\s+|,\s*")

MAX_HISTORY_MESSAGES = 6
MAX_HISTORY_CHARS = 1500


@dataclass
class RetrievalContext:
    target_jobs: list[Document]
    chunks: list[ScoredChunk]
    fit_reports: list[FitReport]
    documents_block: str
    fit_block: str


def route_jobs(question: str, jobs: list[Document]) -> list[Document]:
    """Return the jobs a question explicitly refers to; empty list means 'all jobs'."""
    q = question.lower()
    picked: list[Document] = []
    numbers = {int(n) for n in _JOB_REF_RE.findall(question)}
    for i, job in enumerate(jobs, start=1):
        if i in numbers:
            picked.append(job)
            continue
        parts = [p.strip().lower() for p in _TITLE_SPLIT_RE.split(job.title) if len(p.strip()) >= 4]
        if any(p in q for p in parts):
            picked.append(job)
    return picked


def fit_reports(store: VectorStore, jobs: list[Document] | None = None) -> list[FitReport]:
    resume = store.resume
    if resume is None:
        return []
    return [analyze_fit(j.id, j.label, j.title, j.text, resume.text) for j in (jobs if jobs is not None else store.jobs)]


def _format_excerpts(chunks: list[ScoredChunk]) -> str:
    out = []
    for sc in chunks:
        c = sc.chunk
        out.append(f'<excerpt source="[{sc.label}]" title="{c.doc_title}" section="{c.section}">\n{c.text}\n</excerpt>')
    return "\n".join(out)


def retrieve(store: VectorStore, question: str, settings: Settings) -> RetrievalContext:
    jobs = store.jobs
    targets = route_jobs(question, jobs)
    job_ids = {j.id for j in targets} if targets else None

    resume_hits = store.search(question, k=settings.top_k_resume, kind="resume")
    job_hits = store.search(question, k=settings.top_k_jobs, kind="job", doc_ids=job_ids)
    chunks = resume_hits + job_hits

    reports = fit_reports(store, targets or jobs)
    fit_block = "\n".join(r.as_context() for r in reports) or "No resume uploaded yet, so no fit analysis."
    return RetrievalContext(
        target_jobs=targets,
        chunks=chunks,
        fit_reports=reports,
        documents_block=_format_excerpts(chunks) or "(no documents uploaded)",
        fit_block=fit_block,
    )


def trim_history(history: list[dict]) -> list[dict]:
    """Keep the last few turns, truncated, so context stays small and predictable."""
    clean = [
        {"role": m["role"], "content": str(m.get("content", ""))[:MAX_HISTORY_CHARS]}
        for m in history
        if m.get("role") in {"user", "assistant"} and str(m.get("content", "")).strip()
    ][-MAX_HISTORY_MESSAGES:]
    while clean and clean[0]["role"] != "user":  # the API requires the first message to be from the user
        clean.pop(0)
    # roles must alternate; drop a trailing user message (the new question is appended later)
    if clean and clean[-1]["role"] == "user":
        clean.pop()
    return clean


def offline_answer(ctx: RetrievalContext) -> str:
    """Extractive answer used when no LLM is configured. Honest about what it is."""
    lines = ["**Offline mode:** no `ANTHROPIC_API_KEY` is set, so here is what retrieval found instead of a written answer.\n"]
    for r in ctx.fit_reports:
        lines.append(f"**{r.job_label} · {r.job_title}: fit {r.score}/100**")
        if r.missing_required:
            lines.append(f"- Missing required skills: {', '.join(r.missing_required)}")
        if r.matched_required:
            lines.append(f"- Matching required skills: {', '.join(r.matched_required)}")
        if r.missing_preferred:
            lines.append(f"- Missing nice-to-haves: {', '.join(r.missing_preferred)}")
        lines.append("")
    if ctx.chunks:
        lines.append("**Most relevant excerpts**")
        resume_hits = [sc for sc in ctx.chunks if sc.label == "Resume"][:2]
        job_hits = [sc for sc in ctx.chunks if sc.label != "Resume"][:3]
        for sc in resume_hits + job_hits:
            snippet = sc.chunk.text.replace("\n", " ")
            snippet = snippet[:220] + ("…" if len(snippet) > 220 else "")
            lines.append(f"- [{sc.label}] _{sc.chunk.section}_: {snippet}")
    return "\n".join(lines).strip()

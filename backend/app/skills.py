"""Deterministic resume-vs-job fit analysis.

The LLM is good at nuance but bad at being consistent with numbers. The fit
score shown in the UI is therefore computed here, from a curated skill
taxonomy, and handed to the LLM as grounded facts. Same inputs -> same score,
and it's unit-testable and works without an API key.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

# canonical skill -> aliases (lowercase). Kept deliberately small and editable.
SKILL_TAXONOMY: dict[str, dict[str, list[str]]] = {
    "Languages": {
        "Python": ["python"],
        "JavaScript": ["javascript", "js", "es6"],
        "TypeScript": ["typescript"],
        "Java": ["java"],
        "Go": ["golang"],
        "C#": ["c#", ".net", "dotnet"],
        "SQL": ["sql"],
        "Rust": ["rust"],
    },
    "Frontend": {
        "React": ["react", "react.js", "reactjs"],
        "Next.js": ["next.js", "nextjs"],
        "Vue": ["vue", "vue.js"],
        "Angular": ["angular"],
        "HTML/CSS": ["html", "css", "tailwind"],
    },
    "Backend": {
        "Node.js": ["node.js", "nodejs", "node"],
        "FastAPI": ["fastapi"],
        "Django": ["django"],
        "Flask": ["flask"],
        "Spring": ["spring boot"],
        "REST APIs": ["restful", "rest api", "rest apis"],
        "GraphQL": ["graphql"],
        "gRPC": ["grpc"],
        "Microservices": ["microservices", "microservice"],
    },
    "Data & ML": {
        "PostgreSQL": ["postgresql", "postgres"],
        "MySQL": ["mysql"],
        "MongoDB": ["mongodb", "mongo"],
        "Redis": ["redis"],
        "Kafka": ["kafka"],
        "Spark": ["spark", "pyspark"],
        "Airflow": ["airflow"],
        "dbt": ["dbt"],
        "Machine Learning": ["machine learning", "ml"],
        "PyTorch": ["pytorch"],
        "TensorFlow": ["tensorflow"],
        "LLMs": ["llm", "llms", "large language models", "generative ai", "genai"],
        "RAG": ["rag", "retrieval augmented generation", "retrieval-augmented generation"],
        "Vector Databases": ["vector database", "vector databases", "pgvector", "pinecone", "weaviate", "qdrant", "chroma"],
    },
    "Cloud & DevOps": {
        "AWS": ["aws", "amazon web services", "lambda", "ec2", "s3"],
        "GCP": ["gcp", "google cloud"],
        "Azure": ["azure"],
        "Docker": ["docker", "containers", "containerization"],
        "Kubernetes": ["kubernetes", "k8s", "eks", "gke"],
        "Terraform": ["terraform", "infrastructure as code", "iac"],
        "CI/CD": ["ci/cd", "github actions", "jenkins", "gitlab ci", "continuous integration"],
        "Observability": ["observability", "prometheus", "grafana", "datadog", "opentelemetry"],
    },
    "Practices": {
        "Testing": ["unit testing", "pytest", "jest", "tdd", "test-driven", "automated testing"],
        "System Design": ["system design", "distributed systems"],
        "Security": ["security", "oauth", "soc 2", "owasp"],
        "Agile": ["agile", "scrum", "kanban"],
        "Leadership": ["mentoring", "mentored", "led a team", "tech lead", "team lead", "leadership"],
    },
}

_PREFERRED_SECTION_RE = re.compile(r"nice|prefer|bonus|plus|desired|good to have", re.I)


def _alias_pattern(alias: str) -> re.Pattern[str]:
    # word-ish boundaries that also work for tokens like "c#", "ci/cd", "node.js"
    return re.compile(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", re.I)


_COMPILED: list[tuple[str, str, list[re.Pattern[str]]]] = [
    (category, skill, [_alias_pattern(a) for a in aliases])
    for category, skills in SKILL_TAXONOMY.items()
    for skill, aliases in skills.items()
]


def extract_skills(text: str) -> set[str]:
    return {skill for _, skill, pats in _COMPILED if any(p.search(text) for p in pats)}


def skill_category(skill: str) -> str:
    return next((cat for cat, s, _ in _COMPILED if s == skill), "Other")


def required_years(job_text: str) -> int | None:
    m = re.findall(r"(\d{1,2})\s*\+?\s*(?:-\s*\d+\s*)?years", job_text, re.I)
    return max(int(x) for x in m) if m else None


_RANGE_RE = re.compile(r"((?:19|20)\d{2})\s*(?:-|–|—|to)\s*((?:19|20)\d{2}|present|current|now)", re.I)


def resume_years(resume_text: str, today: date | None = None) -> float | None:
    """Rough total experience: earliest start year to latest end year in date ranges."""
    from .ingest import split_sections

    today = today or date.today()
    work_text = "\n".join(
        f"{name}\n{body}" for name, body in split_sections(resume_text) if not re.search(r"educat|degree|school", name, re.I)
    )
    ranges = _RANGE_RE.findall(work_text)
    if not ranges:
        return None
    starts = [int(s) for s, _ in ranges]
    ends = [today.year if e.lower() in {"present", "current", "now"} else int(e) for _, e in ranges]
    return float(max(ends) - min(starts))


@dataclass
class FitReport:
    job_id: str
    job_label: str
    job_title: str
    score: int  # 0-100
    matched_required: list[str] = field(default_factory=list)
    missing_required: list[str] = field(default_factory=list)
    matched_preferred: list[str] = field(default_factory=list)
    missing_preferred: list[str] = field(default_factory=list)
    extra_skills: list[str] = field(default_factory=list)  # on resume, not asked for
    years_required: int | None = None
    years_candidate: float | None = None

    def as_context(self) -> str:
        def fmt(xs: list[str]) -> str:
            return ", ".join(xs) if xs else "none"

        years = ""
        if self.years_required is not None:
            years = f"\n  Experience: job asks for {self.years_required}+ years; resume shows ~{self.years_candidate or 'unknown'} years"
        return (
            f"{self.job_label} ({self.job_title}): keyword fit score {self.score}/100\n"
            f"  Required skills matched: {fmt(self.matched_required)}\n"
            f"  Required skills missing: {fmt(self.missing_required)}\n"
            f"  Nice-to-have matched: {fmt(self.matched_preferred)}\n"
            f"  Nice-to-have missing: {fmt(self.missing_preferred)}{years}"
        )


def split_required_preferred(job_text: str) -> tuple[str, str]:
    """Split job text into (required-ish, preferred) by section headings."""
    from .ingest import split_sections

    required, preferred = [], []
    for name, body in split_sections(job_text):
        (preferred if _PREFERRED_SECTION_RE.search(name) else required).append(f"{name}\n{body}")
    return "\n".join(required), "\n".join(preferred)


def analyze_fit(job_id: str, job_label: str, job_title: str, job_text: str, resume_text: str) -> FitReport:
    resume_skills = extract_skills(resume_text)
    req_text, pref_text = split_required_preferred(job_text)
    required = extract_skills(req_text)
    preferred = extract_skills(pref_text) - required

    matched_req = sorted(required & resume_skills)
    missing_req = sorted(required - resume_skills)
    matched_pref = sorted(preferred & resume_skills)
    missing_pref = sorted(preferred - resume_skills)

    # Required skills weigh 2x nice-to-haves. A job with no recognised skills scores 0 rather than 100.
    total = 2 * len(required) + len(preferred)
    got = 2 * len(matched_req) + len(matched_pref)
    score = round(100 * got / total) if total else 0

    yrs_req = required_years(job_text)
    yrs_cand = resume_years(resume_text)
    if yrs_req and yrs_cand is not None and yrs_cand < yrs_req:
        score = max(0, score - min(15, round(5 * (yrs_req - yrs_cand))))  # small, capped experience penalty

    return FitReport(
        job_id=job_id,
        job_label=job_label,
        job_title=job_title,
        score=score,
        matched_required=matched_req,
        missing_required=missing_req,
        matched_preferred=matched_pref,
        missing_preferred=missing_pref,
        extra_skills=sorted(resume_skills - required - preferred),
        years_required=yrs_req,
        years_candidate=yrs_cand,
    )

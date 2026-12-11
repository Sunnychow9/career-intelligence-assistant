from app.config import Settings
from app.embeddings import HashingEmbedder
from app.ingest import chunk_document, guess_title
from app.rag import retrieve, route_jobs, trim_history
from app.store import Document, VectorStore, new_doc_id


def _store(resume_text, job_texts) -> VectorStore:
    store = VectorStore(embedder=HashingEmbedder())
    for kind, text in [("resume", resume_text)] + [("job", t) for t in job_texts]:
        doc = Document(new_doc_id(), guess_title(text, "x"), kind, "x.md", text)
        store.add(doc, chunk_document(doc.id, doc.title, kind, text))
    return store


def test_jobs_are_labelled_in_upload_order(resume_text, job_texts):
    store = _store(resume_text, job_texts)
    assert [j.label for j in store.jobs] == ["Job #1", "Job #2", "Job #3"]
    assert store.resume.label == "Resume"


def test_only_one_resume_is_kept(resume_text, job_texts):
    store = _store(resume_text, job_texts)
    new = Document(new_doc_id(), "Other Person", "resume", "b.md", "## Skills\nRust and Go everywhere")
    store.add(new, chunk_document(new.id, new.title, "resume", new.text))
    assert store.resume.id == new.id
    assert all(c.doc_id != "old" for c in store.chunks)
    assert len([d for d in store.documents.values() if d.kind == "resume"]) == 1


def test_removing_a_job_relabels_the_rest(resume_text, job_texts):
    store = _store(resume_text, job_texts)
    store.remove(store.jobs[0].id)
    assert [j.label for j in store.jobs] == ["Job #1", "Job #2"]
    assert len(store._matrix) == len(store.chunks)


def test_route_jobs_by_number_and_by_company(resume_text, job_texts):
    jobs = _store(resume_text, job_texts).jobs
    assert [j.label for j in route_jobs("How do I fit job #2?", jobs)] == ["Job #2"]
    assert [j.label for j in route_jobs("Am I ready for Brightcart?", jobs)] == ["Job #3"]
    assert route_jobs("Which role suits me best?", jobs) == []


def test_retrieval_always_includes_both_resume_and_routed_job(resume_text, job_texts):
    store = _store(resume_text, job_texts)
    ctx = retrieve(store, "What skills am I missing for Job #1?", Settings())
    labels = {sc.label for sc in ctx.chunks}
    assert labels == {"Resume", "Job #1"}
    assert len(ctx.fit_reports) == 1


def test_keyword_search_finds_exact_skill(resume_text, job_texts):
    store = _store(resume_text, job_texts)
    top = store.search("Terraform", k=1, kind="job")[0]
    assert "Terraform" in top.chunk.text
    assert top.label == "Job #1"


def test_trim_history_keeps_alternating_recent_turns():
    history = (
        [{"role": "assistant", "content": "hi"}]
        + [{"role": r, "content": f"m{i}"} for i, r in enumerate(["user", "assistant"] * 5)]
        + [{"role": "user", "content": "dangling"}, {"role": "system", "content": "nope"}]
    )
    out = trim_history(history)
    assert out[0]["role"] == "user"
    assert out[-1]["role"] == "assistant"
    assert len(out) <= 6

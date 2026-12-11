from datetime import date

from app.skills import analyze_fit, extract_skills, required_years, resume_years


def test_extract_skills_uses_aliases_and_boundaries():
    skills = extract_skills("Built services in Golang on k8s with Postgres and node.js")
    assert {"Go", "Kubernetes", "PostgreSQL", "Node.js"} <= skills


def test_extract_skills_avoids_common_word_false_positives():
    # "go", "rest" and "spring" are ordinary English words and must not count as skills
    assert extract_skills("I like to go for a rest in spring") == set()


def test_required_years_takes_the_largest_number():
    assert required_years("3+ years Python, 5+ years of backend experience") == 5
    assert required_years("No experience requirement") is None


def test_resume_years_ignores_education_dates():
    text = "## Experience\nEngineer (2019 - Present)\n## Education\nBSc (2010 - 2014)"
    assert resume_years(text, today=date(2026, 1, 1)) == 7.0


def test_fit_separates_required_and_nice_to_have():
    job = "# Backend Engineer\n## Requirements\n- Python\n- Kafka\n## Nice to have\n- gRPC\n- Docker"
    resume = "Python developer using Docker."
    r = analyze_fit("j", "Job #1", "Backend Engineer", job, resume)
    assert r.matched_required == ["Python"]
    assert r.missing_required == ["Kafka"]
    assert r.matched_preferred == ["Docker"]
    assert r.missing_preferred == ["gRPC"]
    # required weigh 2x: (2*1 + 1) / (2*2 + 2) = 50
    assert r.score == 50


def test_fit_scores_sample_jobs_in_a_sensible_order(resume_text, job_texts):
    scores = [analyze_fit(str(i), f"Job #{i}", "t", t, resume_text).score for i, t in enumerate(job_texts, 1)]
    backend, ai, fullstack = scores
    # The sample resume has shipped RAG + FastAPI but has no Go/Kubernetes/Terraform
    assert ai > backend
    assert all(0 <= s <= 100 for s in scores)


def test_job_with_no_known_skills_scores_zero():
    assert analyze_fit("j", "Job #1", "t", "## Requirements\nBe nice", "Python").score == 0

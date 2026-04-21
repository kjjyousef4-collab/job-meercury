"""
Tests for the Job Matcher API.
Run: pytest test_main.py -v
"""
import pytest
from fastapi.testclient import TestClient

from main import app, jobs_db, _refit_vectorizer

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def reset_store():
    """Clear global state before every test."""
    jobs_db.clear()
    import main
    main.vectorizer = None
    main.tfidf_matrix = None
    yield
    jobs_db.clear()
    main.vectorizer = None
    main.tfidf_matrix = None


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def _add_job(client, title: str, description: str):
    return client.post("/jobs", json={"title": title, "description": description})


# ---------------------------------------------------------------------------
# POST /jobs
# ---------------------------------------------------------------------------

class TestCreateJob:
    def test_create_returns_201(self, client):
        res = _add_job(client, "Python Engineer", "FastAPI microservices experience.")
        assert res.status_code == 201

    def test_create_returns_correct_fields(self, client):
        res = _add_job(client, "Data Scientist", "Machine learning and NLP.")
        body = res.json()
        assert "id" in body
        assert body["title"] == "Data Scientist"
        assert body["description"] == "Machine learning and NLP."

    def test_create_empty_title_returns_400(self, client):
        res = client.post("/jobs", json={"title": "", "description": "Some desc"})
        assert res.status_code == 422  # FastAPI validation

    def test_create_empty_description_returns_422(self, client):
        res = client.post("/jobs", json={"title": "Title", "description": "   "})
        assert res.status_code == 422

    def test_create_missing_fields_returns_422(self, client):
        res = client.post("/jobs", json={"title": "Only title"})
        assert res.status_code == 422

    def test_create_multiple_jobs_have_unique_ids(self, client):
        ids = [
            _add_job(client, f"Job {i}", f"Description {i}").json()["id"]
            for i in range(5)
        ]
        assert len(set(ids)) == 5

    def test_create_strips_whitespace(self, client):
        res = _add_job(client, "  Trimmed Title  ", "  Trimmed Desc  ")
        body = res.json()
        assert body["title"] == "Trimmed Title"
        assert body["description"] == "Trimmed Desc"


# ---------------------------------------------------------------------------
# GET /jobs
# ---------------------------------------------------------------------------

class TestListJobs:
    def _seed(self, client, n: int):
        for i in range(n):
            _add_job(client, f"Job {i}", f"Description for job number {i}.")

    def test_empty_store(self, client):
        res = client.get("/jobs")
        assert res.status_code == 200
        body = res.json()
        assert body["total"] == 0
        assert body["jobs"] == []

    def test_default_pagination(self, client):
        self._seed(client, 15)
        res = client.get("/jobs")
        body = res.json()
        assert body["total"] == 15
        assert body["page"] == 1
        assert body["per_page"] == 10
        assert len(body["jobs"]) == 10

    def test_second_page(self, client):
        self._seed(client, 15)
        res = client.get("/jobs?page=2")
        body = res.json()
        assert body["page"] == 2
        assert len(body["jobs"]) == 5

    def test_custom_per_page(self, client):
        self._seed(client, 20)
        res = client.get("/jobs?per_page=5")
        body = res.json()
        assert len(body["jobs"]) == 5
        assert body["pages"] == 4

    def test_per_page_max_50(self, client):
        res = client.get("/jobs?per_page=51")
        assert res.status_code == 422

    def test_page_below_1_rejected(self, client):
        res = client.get("/jobs?page=0")
        assert res.status_code == 422

    def test_pages_count(self, client):
        self._seed(client, 23)
        res = client.get("/jobs?per_page=10")
        body = res.json()
        assert body["pages"] == 3


# ---------------------------------------------------------------------------
# POST /match
# ---------------------------------------------------------------------------

class TestMatch:
    """TF-IDF / cosine similarity matching tests."""

    JOBS = [
        ("Python Backend Engineer",
         "FastAPI REST API microservices Docker Python Kubernetes CI/CD"),
        ("Data Scientist",
         "Machine learning scikit-learn pandas numpy statistics regression"),
        ("Frontend Developer",
         "React TypeScript CSS HTML JavaScript UI UX animations"),
        ("DevOps Engineer",
         "Kubernetes Docker Terraform AWS CI/CD pipeline infrastructure"),
        ("NLP Researcher",
         "Natural language processing transformers BERT GPT text classification"),
        ("Android Developer",
         "Kotlin Java Android SDK mobile app development Jetpack Compose"),
    ]

    def _seed_all(self, client):
        for title, desc in self.JOBS:
            _add_job(client, title, desc)

    def test_match_no_jobs_returns_404(self, client):
        res = client.post("/match", json={"resume": "Python developer"})
        assert res.status_code == 404

    def test_match_returns_200(self, client):
        self._seed_all(client)
        res = client.post("/match", json={"resume": "Python FastAPI developer"})
        assert res.status_code == 200

    def test_match_returns_at_most_5(self, client):
        self._seed_all(client)
        res = client.post("/match", json={"resume": "developer engineer"})
        assert len(res.json()) <= 5

    def test_match_sorted_descending(self, client):
        self._seed_all(client)
        res = client.post("/match", json={"resume": "Python FastAPI microservices Docker"})
        results = res.json()
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_match_best_result_for_python_resume(self, client):
        self._seed_all(client)
        resume = "Python FastAPI REST API Docker microservices CI/CD backend"
        res = client.post("/match", json={"resume": resume})
        results = res.json()
        assert results[0]["title"] == "Python Backend Engineer"

    def test_match_best_result_for_ml_resume(self, client):
        self._seed_all(client)
        resume = "Machine learning scikit-learn pandas regression classification statistics"
        res = client.post("/match", json={"resume": resume})
        results = res.json()
        assert results[0]["title"] == "Data Scientist"

    def test_match_best_result_for_frontend_resume(self, client):
        self._seed_all(client)
        resume = "React TypeScript JavaScript CSS HTML animations UI UX"
        res = client.post("/match", json={"resume": resume})
        results = res.json()
        assert results[0]["title"] == "Frontend Developer"

    def test_match_empty_resume_returns_422(self, client):
        self._seed_all(client)
        res = client.post("/match", json={"resume": ""})
        assert res.status_code == 422

    def test_match_result_has_required_fields(self, client):
        self._seed_all(client)
        res = client.post("/match", json={"resume": "Python developer machine learning"})
        for item in res.json():
            assert "id" in item
            assert "title" in item
            assert "description" in item
            assert "score" in item

    def test_match_score_between_0_and_1(self, client):
        self._seed_all(client)
        res = client.post("/match", json={"resume": "Python developer"})
        for item in res.json():
            assert 0.0 <= item["score"] <= 1.0

    def test_vectorizer_not_refit_on_match(self, client):
        """Confirm the fitted vectorizer is REUSED (not replaced) on match."""
        import main
        self._seed_all(client)
        vectorizer_before = main.vectorizer
        client.post("/match", json={"resume": "Python developer"})
        assert main.vectorizer is vectorizer_before  # same object

    def test_fewer_than_5_jobs_returns_all(self, client):
        _add_job(client, "Job A", "Python FastAPI developer backend API")
        _add_job(client, "Job B", "React frontend JavaScript TypeScript developer")
        res = client.post("/match", json={"resume": "developer software engineer"})
        assert len(res.json()) <= 2

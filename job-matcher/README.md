# Job Matcher API

A FastAPI service that matches resumes to job postings using **TF-IDF** and **Cosine Similarity** via scikit-learn. The vectorizer is fitted **only** when a job is added, never at match time.

---

## Requirements

- Python 3.9+
- pip

---

## Local Setup

```bash
# 1. Clone / navigate to the project directory
cd job-matcher

# 2. Create & activate virtual environment
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows
.venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the server
uvicorn main:app --reload --port 8000
```

Interactive docs: http://localhost:8000/docs

---

## Running Tests

```bash
pytest test_main.py -v
```

---

## Docker

```bash
# Build
docker build -t job-matcher .

# Run
docker run -p 8000:8000 job-matcher
```

---

## API Reference & curl Examples

### `POST /jobs` — Add a job

```bash
curl -s -X POST http://localhost:8000/jobs \
  -H "Content-Type: application/json" \
  -d '{"title": "Python Backend Engineer", "description": "FastAPI REST API microservices Docker Python Kubernetes CI/CD"}' \
  | python -m json.tool
```

**Response 201:**
```json
{
  "id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "title": "Python Backend Engineer",
  "description": "FastAPI REST API microservices Docker Python Kubernetes CI/CD"
}
```

**Error 422** (empty field):
```bash
curl -s -X POST http://localhost:8000/jobs \
  -H "Content-Type: application/json" \
  -d '{"title": "", "description": "Some description"}'
```

---

### `GET /jobs` — List jobs (paginated)

```bash
# Default: page=1, per_page=10
curl -s "http://localhost:8000/jobs" | python -m json.tool

# Custom page & size
curl -s "http://localhost:8000/jobs?page=2&per_page=5" | python -m json.tool
```

**Response 200:**
```json
{
  "total": 25,
  "page": 2,
  "per_page": 5,
  "pages": 5,
  "jobs": [...]
}
```

---

### `POST /match` — Match a resume to jobs

```bash
curl -s -X POST http://localhost:8000/match \
  -H "Content-Type: application/json" \
  -d '{"resume": "Python FastAPI microservices REST API Docker CI/CD backend developer"}' \
  | python -m json.tool
```

**Response 200 — top-5 ranked jobs:**
```json
[
  {
    "id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
    "title": "Python Backend Engineer",
    "description": "FastAPI REST API microservices Docker Python Kubernetes CI/CD",
    "score": 0.812345
  },
  ...
]
```

---

## Seed & full demo (bash)

```bash
BASE=http://localhost:8000

# Add several jobs
curl -s -X POST $BASE/jobs -H "Content-Type: application/json" \
  -d '{"title":"Python Backend Engineer","description":"FastAPI REST API microservices Docker Python Kubernetes CI/CD"}' > /dev/null

curl -s -X POST $BASE/jobs -H "Content-Type: application/json" \
  -d '{"title":"Data Scientist","description":"Machine learning scikit-learn pandas numpy statistics regression"}' > /dev/null

curl -s -X POST $BASE/jobs -H "Content-Type: application/json" \
  -d '{"title":"Frontend Developer","description":"React TypeScript CSS HTML JavaScript UI UX animations"}' > /dev/null

curl -s -X POST $BASE/jobs -H "Content-Type: application/json" \
  -d '{"title":"DevOps Engineer","description":"Kubernetes Docker Terraform AWS CI/CD pipeline infrastructure"}' > /dev/null

curl -s -X POST $BASE/jobs -H "Content-Type: application/json" \
  -d '{"title":"NLP Researcher","description":"Natural language processing transformers BERT GPT text classification"}' > /dev/null

# Match a resume
curl -s -X POST $BASE/match -H "Content-Type: application/json" \
  -d '{"resume":"Python developer with FastAPI Docker and Kubernetes experience"}' \
  | python -m json.tool
```

---

## Design Notes

| Concern | Decision |
|---|---|
| Storage | In-memory (`list`). Swap `jobs_db` for SQLite/JSON for persistence. |
| Vectorizer fit | Triggered **only** on `POST /jobs`, never on `POST /match`. |
| Scoring | TF-IDF + Cosine Similarity; zero-score matches excluded. |
| Pagination | `page` ≥ 1, `per_page` 1–50. |
| Validation | Pydantic v2 validators strip whitespace and reject blanks. |

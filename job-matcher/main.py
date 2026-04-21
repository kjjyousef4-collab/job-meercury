import logging
import math
import uuid
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, field_validator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# In-memory store
# ---------------------------------------------------------------------------
jobs_db: List[dict] = []          # [{id, title, description}, ...]
vectorizer: Optional[TfidfVectorizer] = None
tfidf_matrix = None                # scipy sparse matrix | None

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _refit_vectorizer() -> None:
    """Re-fit TF-IDF on the current job corpus. Call ONLY when jobs change."""
    global vectorizer, tfidf_matrix
    if not jobs_db:
        vectorizer = None
        tfidf_matrix = None
        return
    corpus = [f"{j['title']} {j['description']}" for j in jobs_db]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus)


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class JobCreate(BaseModel):
    title: str
    description: str

    @field_validator("title", "description")
    @classmethod
    def not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Field must not be empty.")
        return v.strip()


class JobResponse(BaseModel):
    id: str
    title: str
    description: str


class JobsPage(BaseModel):
    total: int
    page: int
    per_page: int
    pages: int
    jobs: List[JobResponse]


class MatchRequest(BaseModel):
    resume: str

    @field_validator("resume")
    @classmethod
    def not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Resume must not be empty.")
        return v.strip()


class MatchResult(BaseModel):
    id: str
    title: str
    description: str
    score: float


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Job Matcher API",
    description="TF-IDF / Cosine Similarity based job matching service.",
    version="1.0.0",
)


@app.on_event("startup")
async def startup_event() -> None:
    logger.info("Job Matcher API starting – jobs in store: %d", len(jobs_db))


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/jobs", response_model=JobResponse, status_code=201)
def create_job(payload: JobCreate) -> JobResponse:
    """Add a new job and refit the TF-IDF vectorizer."""
    job = {
        "id": str(uuid.uuid4()),
        "title": payload.title,
        "description": payload.description,
    }
    jobs_db.append(job)
    _refit_vectorizer()                   # fit ONLY when a job is added
    logger.info("Job added. Total jobs: %d", len(jobs_db))
    return JobResponse(**job)


@app.get("/jobs", response_model=JobsPage)
def list_jobs(
    page: int = Query(default=1, ge=1, description="Page number (1-indexed)"),
    per_page: int = Query(default=10, ge=1, le=50, description="Items per page (max 50)"),
) -> JobsPage:
    """Return a paginated list of all jobs."""
    total = len(jobs_db)
    pages = max(1, math.ceil(total / per_page))
    start = (page - 1) * per_page
    end = start + per_page
    slice_ = jobs_db[start:end]
    return JobsPage(
        total=total,
        page=page,
        per_page=per_page,
        pages=pages,
        jobs=[JobResponse(**j) for j in slice_],
    )


@app.post("/match", response_model=List[MatchResult])
def match_resume(payload: MatchRequest) -> List[MatchResult]:
    """Return top-5 jobs ranked by cosine similarity against the provided resume."""
    if vectorizer is None or tfidf_matrix is None:
        raise HTTPException(status_code=404, detail="No jobs available for matching.")

    # Transform resume using the ALREADY-FITTED vectorizer (no re-fit)
    resume_vec = vectorizer.transform([payload.resume])
    scores = cosine_similarity(resume_vec, tfidf_matrix).flatten()

    # Build ranked results
    indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    top_5 = indexed[:5]

    return [
        MatchResult(
            id=jobs_db[i]["id"],
            title=jobs_db[i]["title"],
            description=jobs_db[i]["description"],
            score=round(float(score), 6),
        )
        for i, score in top_5
        if score > 0.0   # omit zero-score jobs
    ]

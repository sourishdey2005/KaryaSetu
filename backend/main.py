import gc
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from backend.db import (
    fetch_all_jobs,
    get_cached_ats,
    get_cached_resume,
    init_db,
    save_cached_ats,
    save_cached_resume,
    sha256_text,
)
from backend.nvidia_ai import cosine_similarity, get_embedding, run_ats_evaluation
from backend.parser import extract_resume_text
from backend.scraper import scrape_live_jobs

app = FastAPI(title="KaryaSetu — Career Telemetry & ATS Intelligence")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={"detail": f"Server processing error: {str(exc)}"},
    )


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    ui_path = Path(__file__).resolve().parent.parent / "frontend" / "index.html"
    return ui_path.read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


def _resolve_resume(filename: str, raw_bytes: bytes) -> tuple[str, str, list[float], bool]:
    if len(raw_bytes) > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File exceeds 5 MB limit.")

    resume_text = extract_resume_text(filename, raw_bytes)
    if len(resume_text) < 50:
        raise HTTPException(status_code=400, detail="Insufficient readable text extracted from file.")

    r_hash = sha256_text(resume_text)
    cached = get_cached_resume(r_hash)
    if cached:
        return r_hash, cached["extracted_text"], cached["embedding"], True

    emb = get_embedding(resume_text, input_type="query")
    save_cached_resume(r_hash, resume_text, emb)
    return r_hash, resume_text, emb, False


@app.post("/api/ats-audit")
async def ats_audit(
    resume: UploadFile = File(...),
    job_description: str = Form(""),
    mode: str = Form("targeted"),
) -> dict:
    raw_bytes = await resume.read()
    try:
        r_hash, resume_text, res_emb, resume_cached = await run_in_threadpool(
            _resolve_resume, resume.filename or "resume.pdf", raw_bytes
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Resume parsing error: {exc}")
    finally:
        del raw_bytes
        gc.collect()

    use_jd = mode == "targeted" and bool(job_description.strip())
    jd_clean = job_description.strip() if use_jd else ""
    jd_hash = sha256_text(jd_clean) if use_jd else "GENERAL_AUDIT_V1"
    cache_key = f"{r_hash}:{jd_hash}"

    cached_result = get_cached_ats(cache_key)
    if cached_result:
        cached_result.pop("model_used", None)
        return {
            "filename": resume.filename,
            "cache_hit": True,
            "resume_cached": resume_cached,
            "analysis": cached_result,
        }

    try:
        sem_sim = 0.0
        if use_jd:
            jd_emb = get_embedding(jd_clean, input_type="passage")
            sem_sim = cosine_similarity(res_emb, jd_emb)

        analysis = await run_in_threadpool(run_ats_evaluation, resume_text, jd_clean, sem_sim)
        save_cached_ats(cache_key, analysis)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Evaluation error: {exc}")
    finally:
        gc.collect()

    return {
        "filename": resume.filename,
        "cache_hit": False,
        "resume_cached": resume_cached,
        "analysis": analysis,
    }


@app.post("/api/scrape")
async def scrape_endpoint(role_filter: str = Form("")) -> dict:
    try:
        stats = await scrape_live_jobs(role_filter=role_filter, limit_per_board=3)
        gc.collect()
        return {"status": "ok", **stats}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Role sync error: {exc}")


@app.get("/api/jobs")
def list_jobs() -> dict:
    jobs = fetch_all_jobs(limit=80)
    sanitized = [
        {
            "id": j["id"],
            "company": j["company"],
            "title": j["title"],
            "location": j["location"],
            "url": j["url"],
            "source": j["source"],
            "description": j["description"],
        }
        for j in jobs
    ]
    return {"jobs": sanitized}


@app.post("/api/rank-jobs")
async def rank_jobs(resume: UploadFile = File(...)) -> dict:
    raw_bytes = await resume.read()
    try:
        _, _, res_emb, resume_cached = await run_in_threadpool(
            _resolve_resume, resume.filename or "resume.pdf", raw_bytes
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Resume parsing error: {exc}")
    finally:
        del raw_bytes
        gc.collect()

    jobs = fetch_all_jobs(limit=120)
    if not jobs:
        return {"matches": [], "message": "No opportunities indexed yet. Run 'Sync Live Roles' first."}

    ranked = []
    for j in jobs:
        sim = cosine_similarity(res_emb, j["embedding"])
        score = round(min(max(sim * 125, 0), 99.2), 1)
        ranked.append(
            {
                "id": j["id"],
                "company": j["company"],
                "title": j["title"],
                "location": j["location"],
                "url": j["url"],
                "source": j["source"],
                "match_score": score,
                "description": j["description"],
            }
        )

    ranked.sort(key=lambda x: x["match_score"], reverse=True)
    gc.collect()
    return {"matches": ranked[:30], "resume_cached": resume_cached}

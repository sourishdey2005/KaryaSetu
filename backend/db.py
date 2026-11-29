import hashlib
import json
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "karyasetu.db"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8", errors="ignore")).hexdigest()


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA cache_size=-4000;")
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                company TEXT NOT NULL,
                title TEXT NOT NULL,
                location TEXT NOT NULL,
                url TEXT NOT NULL,
                source TEXT NOT NULL,
                description TEXT NOT NULL,
                embedding TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS resume_cache (
                resume_hash TEXT PRIMARY KEY,
                extracted_text TEXT NOT NULL,
                embedding TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS ats_cache (
                cache_key TEXT PRIMARY KEY,
                payload TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )


def get_cached_resume(resume_hash: str) -> dict | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT extracted_text, embedding FROM resume_cache WHERE resume_hash = ?",
            (resume_hash,),
        ).fetchone()
    if not row:
        return None
    return {
        "extracted_text": row["extracted_text"],
        "embedding": json.loads(row["embedding"]),
    }


def save_cached_resume(resume_hash: str, extracted_text: str, embedding: list[float]) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO resume_cache (resume_hash, extracted_text, embedding)
            VALUES (?, ?, ?)
            """,
            (resume_hash, extracted_text, json.dumps(embedding)),
        )


def get_cached_ats(cache_key: str) -> dict | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT payload FROM ats_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
    return json.loads(row["payload"]) if row else None


def save_cached_ats(cache_key: str, payload: dict) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO ats_cache (cache_key, payload)
            VALUES (?, ?)
            """,
            (cache_key, json.dumps(payload)),
        )


def job_exists(job_id: str) -> bool:
    with get_conn() as conn:
        row = conn.execute("SELECT 1 FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return row is not None


def insert_job(job: dict) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO jobs (id, company, title, location, url, source, description, embedding)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job["id"],
                job["company"],
                job["title"],
                job["location"],
                job["url"],
                job["source"],
                job["description"],
                json.dumps(job["embedding"]),
            ),
        )


def fetch_all_jobs(limit: int = 120) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, company, title, location, url, source, description, embedding
            FROM jobs
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        item["embedding"] = json.loads(item["embedding"])
        out.append(item)
    return out

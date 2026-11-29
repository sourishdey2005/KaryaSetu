import asyncio
import html
import re
import httpx
from backend.db import insert_job, job_exists
from backend.nvidia_ai import get_embedding

GREENHOUSE_BOARDS = [
    ("figma", "Figma"),
    ("databricks", "Databricks"),
    ("scaleai", "Scale AI"),
    ("anthropic", "Anthropic"),
    ("stripe", "Stripe"),
    ("cloudflare", "Cloudflare"),
]

LEVER_BOARDS = [
    ("mistral", "Mistral AI"),
    ("plaid", "Plaid"),
]


def _clean_html(raw: str) -> str:
    text = html.unescape(raw or "")
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


async def scrape_live_jobs(role_filter: str = "", limit_per_board: int = 3) -> dict:
    added = 0
    cached = 0
    filt = role_filter.strip().lower()

    async with httpx.AsyncClient(timeout=15.0) as client:
        for slug, company in GREENHOUSE_BOARDS:
            url = f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true"
            try:
                resp = await client.get(url)
                if resp.status_code != 200:
                    continue
                jobs = resp.json().get("jobs", [])
                count = 0
                for j in jobs:
                    title = j.get("title", "")
                    if filt and filt not in title.lower():
                        continue
                    job_id = f"gh_{slug}_{j.get('id')}"
                    if job_exists(job_id):
                        cached += 1
                        continue
                    desc = _clean_html(j.get("content", ""))
                    if len(desc) < 100:
                        continue
                    loc = (j.get("location") or {}).get("name", "Global / Remote")
                    emb = get_embedding(f"{title} at {company}. {desc[:2800]}", input_type="passage")
                    insert_job(
                        {
                            "id": job_id,
                            "company": company,
                            "title": title,
                            "location": loc,
                            "url": j.get("absolute_url", ""),
                            "source": "Greenhouse",
                            "description": desc[:6000],
                            "embedding": emb,
                        }
                    )
                    added += 1
                    count += 1
                    await asyncio.sleep(0.35)
                    if count >= limit_per_board:
                        break
            except Exception:
                continue

        for slug, company in LEVER_BOARDS:
            url = f"https://api.lever.co/v0/postings/{slug}?mode=json"
            try:
                resp = await client.get(url)
                if resp.status_code != 200:
                    continue
                jobs = resp.json()
                count = 0
                for j in jobs:
                    title = j.get("text", "")
                    if filt and filt not in title.lower():
                        continue
                    job_id = f"lv_{slug}_{j.get('id')}"
                    if job_exists(job_id):
                        cached += 1
                        continue
                    desc = _clean_html(j.get("descriptionPlain", "") or j.get("description", ""))
                    if len(desc) < 100:
                        continue
                    loc = (j.get("categories") or {}).get("location", "Global / Remote")
                    emb = get_embedding(f"{title} at {company}. {desc[:2800]}", input_type="passage")
                    insert_job(
                        {
                            "id": job_id,
                            "company": company,
                            "title": title,
                            "location": loc,
                            "url": j.get("hostedUrl", ""),
                            "source": "Lever",
                            "description": desc[:6000],
                            "embedding": emb,
                        }
                    )
                    added += 1
                    count += 1
                    await asyncio.sleep(0.35)
                    if count >= limit_per_board:
                        break
            except Exception:
                continue

    return {"newly_added": added, "already_cached": cached}

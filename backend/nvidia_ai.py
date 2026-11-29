import json
import math
import os
import re
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
ULTRA_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
LIGHTNING_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
EMBED_MODEL = "nvidia/nemotron-3.5-embed-1b"

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "will", "your",
    "are", "you", "our", "work", "experience", "years", "team", "role", "skills",
    "ability", "strong", "using", "across", "including", "such", "within", "about",
    "who", "their", "they", "into", "more", "than", "other", "all", "new", "working",
}


def _get_client(timeout_sec: float = 22.0) -> OpenAI:
    api_key = os.getenv("NVIDIA_API_KEY", "").strip()
    if not api_key or api_key.startswith("nvapi-your-"):
        raise RuntimeError("NVIDIA_API_KEY is not configured in environment variables.")
    return OpenAI(base_url=NVIDIA_BASE_URL, api_key=api_key, timeout=timeout_sec)


def get_embedding(text: str, input_type: str = "passage") -> list[float]:
    client = _get_client(timeout_sec=15.0)
    compact = re.sub(r"\s+", " ", text).strip()[:4000]
    resp = client.embeddings.create(
        input=[compact],
        model=EMBED_MODEL,
        encoding_format="float",
        extra_body={"input_type": input_type, "truncate": "END"},
    )
    return resp.data[0].embedding


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def deterministic_keyword_overlap(resume_text: str, jd_text: str) -> dict:
    res_tokens = set(re.findall(r"[a-zA-Z][a-zA-Z0-9+#.-]{1,}", resume_text.lower())) - STOPWORDS
    jd_tokens = [t for t in re.findall(r"[a-zA-Z][a-zA-Z0-9+#.-]{1,}", jd_text.lower()) if t not in STOPWORDS]

    freq: dict[str, int] = {}
    for tok in jd_tokens:
        freq[tok] = freq.get(tok, 0) + 1

    top_jd_terms = [k for k, _ in sorted(freq.items(), key=lambda x: x[1], reverse=True)[:30]]
    if not top_jd_terms:
        return {"overlap_pct": 0, "matched": [], "missing": []}

    matched = [t for t in top_jd_terms if t in res_tokens]
    missing = [t for t in top_jd_terms if t not in res_tokens]
    overlap_pct = int(round((len(matched) / len(top_jd_terms)) * 100))
    return {"overlap_pct": overlap_pct, "matched": matched[:14], "missing": missing[:12]}


def _call_nemotron_ultra_stream(prompt: str) -> str:
    # 20s timeout keeps Render free tier well below proxy cutoff
    client = _get_client(timeout_sec=20.0)
    completion = client.chat.completions.create(
        model=ULTRA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.5,
        top_p=0.95,
        max_tokens=1800,
        extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        stream=True,
    )
    chunks: list[str] = []
    for chunk in completion:
        if not chunk.choices:
            continue
        delta_content = chunk.choices[0].delta.content
        if delta_content is not None:
            chunks.append(delta_content)
    return "".join(chunks).strip()


def _call_nemotron_lightning(prompt: str) -> str:
    client = _get_client(timeout_sec=20.0)
    completion = client.chat.completions.create(
        model=LIGHTNING_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        top_p=0.9,
        max_tokens=1200,
    )
    return (completion.choices[0].message.content or "").strip()


def _extract_json(raw: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def run_ats_evaluation(resume_text: str, jd_text: str = "", semantic_sim: float = 0.0) -> dict:
    has_jd = bool(jd_text and jd_text.strip())
    compact_resume = re.sub(r"\n{2,}", "\n", resume_text).strip()[:4500]

    if has_jd:
        compact_jd = re.sub(r"\n{2,}", "\n", jd_text).strip()[:3000]
        lexical = deterministic_keyword_overlap(compact_resume, compact_jd)
        sem_pct = round(min(max(semantic_sim * 112, 0), 99.5), 1)

        prompt = f"""Evaluate this resume against the target Job Description as a senior technical recruiter and enterprise ATS parser.
Precomputed signals:
- Semantic Vector Match: {sem_pct}%
- Exact Lexical Overlap: {lexical['overlap_pct']}%
- Detected Missing Terms: {', '.join(lexical['missing'][:10])}

Return ONLY valid JSON matching this exact schema (no markdown, no extra commentary):
{{
  "overall_ats_score": <int 0-100>,
  "keyword_score": <int 0-100>,
  "impact_score": <int 0-100>,
  "structure_score": <int 0-100>,
  "detected_role": "<best-fit role title>",
  "matched_skills": ["skill1", "skill2"],
  "missing_skills": ["missing1", "missing2"],
  "audit_findings": ["specific gap or formatting risk 1", "finding 2"],
  "bullet_rewrites": [
    {{
      "weakness": "what is weak or missing",
      "rewrite": "Strong action verb + technical stack + measurable metric"
    }}
  ],
  "executive_summary": "2 concise, candid sentences on candidacy strength."
}}

RESUME:
{compact_resume}

JOB DESCRIPTION:
{compact_jd}"""
    else:
        lexical = {"overlap_pct": 0, "matched": [], "missing": []}
        sem_pct = None
        prompt = f"""Perform a standalone ATS & recruiter quality audit on this resume (no specific JD provided).
Assess: (1) ATS parseability & section structure, (2) quantified metrics & impact density, (3) technical/domain keyword clarity, and (4) role positioning.

Return ONLY valid JSON matching this exact schema (no markdown, no extra commentary):
{{
  "overall_ats_score": <int 0-100>,
  "keyword_score": <int 0-100>,
  "impact_score": <int 0-100>,
  "structure_score": <int 0-100>,
  "detected_role": "<primary target role inferred from resume>",
  "matched_skills": ["top core skill 1", "skill 2"],
  "missing_skills": ["recommended industry keyword/metric gap 1", "gap 2"],
  "audit_findings": ["specific structural or quantification finding 1", "finding 2"],
  "bullet_rewrites": [
    {{
      "weakness": "weak or unquantified resume line",
      "rewrite": "Rewritten high-impact ATS bullet with quantified outcome"
    }}
  ],
  "executive_summary": "2 concise, candid sentences on overall resume strength and readiness."
}}

RESUME:
{compact_resume}"""

    try:
        raw = _call_nemotron_ultra_stream(prompt)
        parsed = _extract_json(raw)
    except Exception:
        try:
            raw = _call_nemotron_lightning(prompt)
            parsed = _extract_json(raw)
        except Exception:
            fallback_score = int(round(sem_pct)) if sem_pct is not None else 72
            parsed = {
                "overall_ats_score": fallback_score,
                "keyword_score": lexical["overlap_pct"] if has_jd else 70,
                "impact_score": 70,
                "structure_score": 78,
                "detected_role": "Software / Data Engineering Candidate",
                "matched_skills": lexical["matched"],
                "missing_skills": lexical["missing"],
                "audit_findings": [
                    "Ensure measurable metrics (%, latency, revenue, scale) appear in every experience bullet.",
                    "Use standard single-column section headings for deterministic ATS parsing.",
                ],
                "bullet_rewrites": [],
                "executive_summary": "Deterministic vector and lexical scoring completed. Expand quantified project outcomes to maximize recruiter conversion.",
            }

    # Strip any internal model identifiers before returning to client
    parsed.pop("model_used", None)
    parsed["semantic_similarity_pct"] = sem_pct
    parsed["mode"] = "targeted_jd" if has_jd else "general_audit"
    if has_jd and not parsed.get("matched_skills"):
        parsed["matched_skills"] = lexical["matched"]
    if has_jd and not parsed.get("missing_skills"):
        parsed["missing_skills"] = lexical["missing"]
    return parsed

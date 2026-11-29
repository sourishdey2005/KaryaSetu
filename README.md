
# KaryaSetu

**Career Telemetry, Deterministic ATS Benchmarking & Live Role Indexing Engine**

KaryaSetu is a lightweight, full-stack career intelligence and Applicant Tracking System (ATS) auditing web application. Built on FastAPI and NVIDIA NIM inference endpoints, it parses candidate resumes across multiple document formats, computes multi-signal compatibility against specific Job Descriptions or standalone industry benchmarks, and continuously indexes live openings from direct corporate ATS feeds.

---

## Core Capabilities

- **Multi-Format Resume Parsing:** Extracts structured text and tabular sections from `.pdf`, `.docx`, and legacy `.doc` files.
- **Dual-Mode ATS Diagnostics:**
  - **Targeted JD Comparison:** Combines sublinear TF-IDF cosine vector similarity, exact lexical keyword overlap, and LLM rubric reasoning to score candidate fit, surface missing signals, and generate quantified bullet refinements.
  - **General ATS Benchmark:** Evaluates standalone resume parseability, structural hygiene, impact density, and primary role alignment without requiring a job description.
- **Live Opportunity Indexer:** Asynchronously collects active postings directly from public **Greenhouse** and **Lever** career boards, deduplicates entries, and ranks roles against the uploaded resume.
- **SHA-256 Deterministic Caching:** Hashes parsed resumes and `(resume_hash : jd_hash)` audit pairs in SQLite (WAL mode) to eliminate redundant API calls, minimize token consumption, and deliver instant repeat evaluations.
- **Low-Footprint Architecture:** Engineered without heavy numerical dependencies (`numpy`/`torch`) to operate comfortably within a **512 MB RAM** container ceiling.

---

## Architecture Overview

```text
karyasetu/
├── backend/
│   ├── __init__.py      # Package initializer
│   ├── main.py          # FastAPI routes, threadpool execution & error handling
│   ├── db.py            # SQLite WAL persistence & SHA-256 response/vector cache
│   ├── parser.py        # Lightweight .pdf, .docx, and .doc extraction engine
│   ├── nvidia_ai.py     # Hybrid lexical-vector scorer & NVIDIA NIM reasoning client
│   └── scraper.py       # Async Greenhouse & Lever job board collector
├── frontend/
│   └── index.html       # Responsive Swiss-grid workspace (Tailwind CSS + Vanilla JS)
├── .env.example         # Environment variable template
├── .gitignore           # Excludes secrets, virtual environments & SQLite artifacts
├── render.yaml          # Infrastructure-as-Code blueprint for Render (512 MB Free Plan)
└── requirements.txt     # Minimal Python dependencies

```

---

## Technology Stack

| Layer | Technologies |
| --- | --- |
| **Backend & API** | Python 3.11, FastAPI, Uvicorn, HTTPX, Starlette Threadpool |
| **AI & Scoring Engine** | NVIDIA NIM API (`nemotron-3.5-lightning-30b-a3b` & `nemotron-3-ultra-550b-a55b`), Sublinear TF-IDF Cosine Similarity, Deterministic Lexical Overlap |
| **Document Processing** | `pypdf`, `python-docx`, OLE2/LibreOffice legacy `.doc` fallback |
| **Storage & Caching** | SQLite 3 (`WAL` mode, 4 MB page cache cap, SHA-256 deduplication) |
| **Frontend** | HTML5, Tailwind CSS, Plus Jakarta Sans & JetBrains Mono |
| **Deployment** | Render Web Service (`render.yaml`) |

---

## Local Development Setup

### 1. Clone the Repository

```bash
git clone [https://github.com/sourishdey2005/KaryaSetu.git](https://github.com/sourishdey2005/KaryaSetu.git)
cd KaryaSetu

```

### 2. Create & Activate a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows

```

### 3. Install Dependencies

```bash
pip install --no-cache-dir -r requirements.txt

```

### 4. Configure Environment Variables

Create a `.env` file from the provided template and add your NVIDIA API key from [build.nvidia.com](https://build.nvidia.com):

```bash
cp .env.example .env

```

```env
NVIDIA_API_KEY=nvapi-your-actual-key-here
PORT=8000

```

### 5. Start the Application

```bash
uvicorn backend.main:app --reload --port 8000

```

Open `http://localhost:8000` in your browser.

---

## Cloud Deployment (Render)

This repository includes a pre-configured `render.yaml` optimized for Render's **Free Tier (512 MB RAM, 0.1 CPU)**:

1. Push the repository to GitHub.
2. In the [Render Dashboard](https://dashboard.render.com), select **New → Web Service** and connect your repository.
3. Configure the service settings:
* **Build Command:** `pip install --no-cache-dir -r requirements.txt`
* **Start Command:** `MALLOC_ARENA_MAX=2 uvicorn backend.main:app --host 0.0.0.0 --port $PORT --workers 1 --limit-concurrency 10`
* **Health Check Path:** `/health`


4. Add `NVIDIA_API_KEY` under **Environment Variables** and deploy.

---

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the single-page web interface. |
| `GET` | `/health` | Lightweight container health check endpoint. |
| `POST` | `/api/ats-audit` | Accepts `resume` file (`.pdf`/`.docx`/`.doc`), `job_description`, and `mode` (`targeted` or `general`) to return structured ATS metrics and bullet rewrites. |
| `POST` | `/api/scrape` | Collects and indexes live job postings from Greenhouse and Lever feeds with optional `role_filter`. |
| `GET` | `/api/jobs` | Returns cached job postings stored in SQLite. |
| `POST` | `/api/rank-jobs` | Ranks all indexed opportunities by semantic cosine similarity against the uploaded resume. |

---

## License

This project is open-source and available under the [MIT License](https://www.google.com/search?q=LICENSE).

---

**Made by Sourish Dey**


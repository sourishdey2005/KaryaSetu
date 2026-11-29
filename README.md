<div align="center">

<!-- Custom Minimalist Brand Mark & Header -->
<svg width="64" height="64" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
  <rect width="64" height="64" rx="12" fill="#141518"/>
  <rect x="4" y="4" width="56" height="56" rx="9" stroke="#2D3139" stroke-width="1.5"/>
  <path d="M18 20V44M18 32L30 20M24 26L31 44" stroke="#F8F7F4" stroke-width="3.2" stroke-linecap="square"/>
  <path d="M46 23.5C46 21.567 44.2091 20 42 20H38C35.7909 20 34 21.567 34 23.5C34 25.433 35.7909 27 38 27H42C44.2091 27 46 28.567 46 30.5V40.5C46 42.433 44.2091 44 42 44H37C34.7909 44 33 42.433 33 40.5" stroke="#10B981" stroke-width="3.2" stroke-linecap="square"/>
</svg>

# KaryaSetu

**Career Telemetry, Deterministic ATS Benchmarking & Live Role Indexing Engine**

[![Live Demo](https://img.shields.io/badge/Live_Demo-karyasetu--h3ma.onrender.com-1B4332?style=flat-square&logo=render&logoColor=white)](https://karyasetu-h3ma.onrender.com/)
[![Python](https://img.shields.io/badge/Python-3.11-141518?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![NVIDIA NIM](https://img.shields.io/badge/NVIDIA-NIM%20Inference-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://build.nvidia.com/)
[![SQLite](https://img.shields.io/badge/SQLite-WAL%20Cache-003B57?style=flat-square&logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Render](https://img.shields.io/badge/Render-512MB%20Optimized-46E3B7?style=flat-square&logo=render&logoColor=141518)](https://render.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-5C5F66?style=flat-square)](LICENSE)

[**Live Application →**](https://karyasetu-h3ma.onrender.com/) • [Overview](#overview) • [System Architecture](#system-architecture) • [Tech Stack](#technology-stack) • [Local Setup](#local-development-setup) • [Cloud Deployment](#cloud-deployment-render) • [API Reference](#api-reference)

</div>

---

## Overview

<img width="1915" height="850" alt="KaryaSetu Workspace" src="https://github.com/user-attachments/assets/c427a8fb-7dae-4ad1-92ff-6da40edac719" />

**KaryaSetu** (*"Bridge to Work"*) — live at **[karyasetu-h3ma.onrender.com](https://karyasetu-h3ma.onrender.com/)** — is an editorial-grade, low-footprint career intelligence and Applicant Tracking System (ATS) diagnostic engine. Built on **FastAPI** and **NVIDIA NIM** inference endpoints, it parses multi-format resumes, computes multi-signal compatibility against specific Job Descriptions or standalone industry rubrics, and continuously indexes live openings from direct corporate ATS feeds.

Engineered specifically to operate comfortably inside a **512 MB RAM** cloud container without heavy numerical dependencies (`numpy`/`torch`), KaryaSetu combines deterministic lexical-vector scoring with SHA-256 response caching to eliminate redundant inference calls and deliver sub-second repeat evaluations.

### Core Capabilities

| Capability | Description |
| :--- | :--- |
| **Multi-Format Document Parser** | Extracts structured text and tabular layouts cleanly from **`.pdf`**, **`.docx`**, and legacy binary **`.doc`** resumes. |
| **Targeted JD Comparison** | Fuses sublinear TF-IDF cosine vector similarity, exact lexical keyword overlap, and LLM recruiter reasoning to score alignment, surface missing signals, and generate quantified bullet rewrites. |
| **General ATS Benchmark** | Audits standalone resume parseability, structural hygiene, metric density, and primary role positioning when no target Job Description is supplied. |
| **Live Opportunity Indexer** | Asynchronously collects active postings directly from public **Greenhouse** and **Lever** career boards, deduplicates records, and ranks opportunities against the candidate's profile. |
| **SHA-256 Deterministic Cache** | Hashes parsed resumes and `(resume_hash : jd_hash)` evaluation pairs in SQLite (`WAL` mode) to minimize token consumption and prevent duplicate processing. |

---

## System Architecture

```mermaid
flowchart LR
    subgraph Client ["Frontend Workspace (Swiss-Grid UI)"]
        UI["HTML5 + Tailwind CSS + Vanilla JS"]
    end

    subgraph Core ["FastAPI Backend (Single Worker / 512MB Cap)"]
        API["REST Endpoints (/api/*)"]
        Parser["Document Extractor (.pdf / .docx / .doc)"]
        Vector["256-Dim Sublinear TF-IDF & Lexical Engine"]
        Scraper["Async Greenhouse & Lever Collector"]
    end

    subgraph Storage ["Persistence & Caching"]
        DB[("SQLite 3 (WAL Mode)\nSHA-256 Resume & Audit Cache")]
    end

    subgraph Inference ["NVIDIA NIM Cloud"]
        NIM["Nemotron-3.5-Lightning / Nemotron-3-Ultra"]
    end

    UI <-->|Multipart / JSON| API
    API --> Parser
    Parser --> Vector
    Vector <--> DB
    API <--> DB
    API <-->|Structured JSON Audit| NIM
    Scraper -->|Deduplicated Roles| DB

```

### Repository Structure

```text
KaryaSetu/
├── backend/
│   ├── __init__.py      # Package initializer
│   ├── main.py          # FastAPI routes, threadpool execution & global error handlers
│   ├── db.py            # SQLite WAL persistence & SHA-256 response/vector cache
│   ├── parser.py        # Lightweight .pdf, .docx, and .doc extraction engine
│   ├── nvidia_ai.py     # Hybrid lexical-vector scorer & NVIDIA NIM reasoning client
│   └── scraper.py       # Async Greenhouse & Lever job board collector
├── frontend/
│   └── index.html       # Responsive Swiss-grid workspace (zero build step)
├── .env.example         # Environment variable template
├── .gitignore           # Excludes secrets, virtual environments & SQLite artifacts
├── render.yaml          # Infrastructure-as-Code blueprint for Render (512 MB Free Plan)
└── requirements.txt     # Minimal Python dependencies

```

---

## Technology Stack

| Layer | Technologies & Tools |
| --- | --- |
| **Backend Runtime** |     |
| **AI & Scoring** |  `nemotron-3.5-lightning-30b-a3b` • `nemotron-3-ultra-550b-a55b` • Pure-Python TF-IDF Cosine Similarity |
| **Document Parsing** | `pypdf` • `python-docx` • OLE2 / Headless LibreOffice `.doc` extraction |
| **Database & Cache** |  `WAL` Journal Mode • 4 MB Page Cache Ceiling • SHA-256 Deduplication |
| **Frontend UI** |   `Plus Jakarta Sans` & `JetBrains Mono` |
| **Infrastructure** |  Blueprint (`render.yaml`) with `MALLOC_ARENA_MAX=2` memory tuning |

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

Copy `.env.example` to `.env` and add your free API key from [build.nvidia.com](https://build.nvidia.com):

```bash
cp .env.example .env

```

```env
NVIDIA_API_KEY=nvapi-your-actual-key-here
PORT=8000

```

### 5. Launch the Server

```bash
uvicorn backend.main:app --reload --port 8000

```

Navigate to `http://localhost:8000` in your browser.

---

## Cloud Deployment (Render)

This repository ships with a production-ready `render.yaml` tuned for Render's **Free Tier (512 MB RAM, 0.1 CPU)**:

1. Push your fork or repository to GitHub.
2. Open the [Render Dashboard](https://dashboard.render.com), select **New → Web Service**, and connect the repository.
3. Verify the runtime parameters:
* **Build Command:** `pip install --no-cache-dir -r requirements.txt`
* **Start Command:** `MALLOC_ARENA_MAX=2 uvicorn backend.main:app --host 0.0.0.0 --port $PORT --workers 1 --limit-concurrency 10`
* **Health Check Path:** `/health`


4. Add `NVIDIA_API_KEY` under **Environment Variables** and trigger deployment.

---

## API Reference

| Method | Endpoint | Payload / Params | Description |
| --- | --- | --- | --- |
| `GET` | `/` | — | Serves the single-page Swiss-grid web workspace. |
| `GET` | `/health` | — | Lightweight health-check probe for container orchestration. |
| `POST` | `/api/ats-audit` | `resume` (File), `job_description` (str), `mode` (`targeted` | `general`) | Parses resume, checks SHA-256 cache, and returns composite ATS metrics, skill gaps, and bullet rewrites. |
| `POST` | `/api/scrape` | `role_filter` (optional str) | Collects, deduplicates, and vector-indexes live openings from Greenhouse and Lever feeds. |
| `GET` | `/api/jobs` | — | Retrieves cached opportunities from the local SQLite index. |
| `POST` | `/api/rank-jobs` | `resume` (File) | Computes cosine similarity across all indexed roles and returns ranked matches. |

---

## License

Distributed under the [MIT License](https://www.google.com/search?q=LICENSE). See `LICENSE` for more information.

---

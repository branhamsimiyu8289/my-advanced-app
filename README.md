# AI Content Pipeline (`my-advanced-app`)

**What it does:** Turns a topic or article into a blog post, five tweets, a LinkedIn post, and a Facebook post.

**Who it helps:** Kenyan digital marketing agencies and small-business marketing teams.

**Problem it solves:** Replaces manually researching a topic and rewriting it for each social platform.

**Stack:** Python, Flask, Google Gemini API, deployed on Render.

**Live demo:** [AI Content Pipeline](https://ai-content-pipeline-gfvi.onrender.com/)

---

## Project Structure

```text
my-advanced-app/
├── app.py              # Main Flask web app, API routes, error handlers, and logging setup
├── pipeline.py         # Multi-step AI workflow functions & Gemini REST client
├── requirements.txt    # Python dependencies (including gunicorn)
├── .env.example        # Safe environment template (never commit .env)
├── .gitignore          # Excludes .env, *.log, caches, and virtual environments
├── README.md           # Setup & usage guide
├── logs/
│   └── app.log         # Rotating application logs
├── templates/
│   └── index.html      # Interactive web dashboard UI
└── tests/
    └── test_pipeline.py # Automated unit & integration tests
```

---

## Setup Guide

### 1. Prerequisites
- Python **3.10+**
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/)

### 2. Create a Virtual Environment & Install Dependencies

```powershell
# From inside my-advanced-app/
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(On macOS/Linux, activate with `source .venv/bin/activate`.)*

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and add your Gemini API key:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
LOG_LEVEL=INFO
LOG_FILE=logs/app.log
PORT=5000
```

> **Security Note:** Never commit `.env` or API keys to version control. `.gitignore` already excludes `.env` and `*.log`.

### 4. Run the Application

**Local Development (Windows / macOS / Linux):**

```powershell
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

Enter this topic to test the app:

```text
How solar-powered cold storage can reduce food waste for small farms in Kenya
```

**Production Deployment (Linux / Render / Docker with Gunicorn):**

```bash
gunicorn -w 2 -b 0.0.0.0:5000 app:app
```

---

## API Reference

### `GET /healthz`
Health check endpoint for monitoring.

```json
{
  "status": "ok",
  "service": "content-pipeline",
  "api_configured": true,
}
```

### `POST /api/generate`
Runs the 4-step content pipeline for a topic or URL.

**Request:**

```json
{
  "input": "How solar-powered cold storage can reduce food waste for small farms in Kenya",
  "audience": "Software engineers and product managers",
  "tone": "clear, insightful, and practical"
}
```

**Success Response (`200 OK`):**

```json
{
  "success": true,
  "elapsed_ms": 1840,
  "package": {
    "input_value": "https://example.com/article",
    "input_type": "url",
    "source_title": "Article title",
    "insights": { "core_thesis": "...", "key_points": ["..."] },
    "blog_post": "# Title\n...",
    "tweets": ["Tweet 1...", "Tweet 2...", "Tweet 3...", "Tweet 4...", "Tweet 5..."],
    "linkedin_post": "...",
    "facebook_post": "..."
  }
}
```

---

## Error Handling & Logging

- **Input & SSRF Validation (`400`):** Empty input, overly long input (> 2,000 chars), unsupported URL schemes (`ftp://`, `file://`), and local/private IP addresses are rejected cleanly.
- **URL Fetch Resilience (`502`):** Network timeouts, unreachable domains, and HTTP 4xx/5xx responses return clear JSON error messages.
- **LLM Retries & Model Fallback (`401` / `502`):** `pipeline.py` sends `GEMINI_API_KEY` via the `x-goog-api-key` header (never in query URLs), fails fast on `401/403` auth errors, and applies exponential backoff + fallback across configured Gemini models on `429` or `5xx` errors.
- **Rotating File Logs:** Every request, pipeline step, retry, and error is recorded in `logs/app.log` via `RotatingFileHandler` (1 MB max per file, 3 backups).

---

## Running Tests

Run the automated test suite with `unittest` (built-in) or `pytest`:

```powershell
python -m unittest discover -s tests -v
```

Or with `pytest`:

```powershell
pytest -v
```

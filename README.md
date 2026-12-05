# InternDhundo

**Live Deployment:** [https://interndhundo.onrender.com/](https://interndhundo.onrender.com/)

PM Internship Allocation Scheme web application that matches applicants to internships using a two-stage **LangChain + Gemini (`gemini-4-hydrogen`)** recommendation pipeline, built with **Django 5.2**, **Uvicorn (ASGI)**, **WhiteNoise**, **PostgreSQL (Supabase)**, and **`uv`**.

---

## Evolution of the AI Recommendation System

### Before (Legacy Pipeline)
- **Startup-coupled loading:** `InterndhundoConfig.ready()` in `Interndhundo/apps.py` eagerly imported `torch`, `spacy`, `sentence_transformers`, and `dill` at Django boot, blocking and breaking management commands (`check`, `migrate`, `test`).
- **Static hybrid scoring:** Combined `spacy` (`en_core_web_sm`) POS/lemma extraction, `scikit-learn 1.5.0` pickled TF-IDF artifacts (`tfidf_vectorizer.pkl`, `tfidf_vectors.pkl`), and `sentence-transformers` (`all-mpnet-base-v2`) + `torch` embeddings (`semantic_embeddings.pt`) with fixed weights (`optimal_weights.json`).
- **Ephemeral results:** Recommendations were passed via `request.session.pop("recommendations", None)`, disappearing on the first dashboard refresh.
- **No quota protection:** No rate limiting or structured explanation of *why* an internship matched or which skills were missing.

### After (Current Two-Stage GenAI Pipeline)
- **Stage 1 — Fast In-Memory Candidate Retrieval ([`matcher.py`](Interndhundo/ml_model/matcher.py)):** Lazily loads `indexed_internships.csv` (1,000 internships) and builds an in-memory `TfidfVectorizer(stop_words="english", ngram_range=(1, 2))` index on first use—eliminating `torch`, `spacy`, `sentence-transformers`, `dill`, and stale pickle version warnings. Narrowed to the top `20` candidates in milliseconds.
- **Stage 2 — LangChain + Gemini Structured Reranking ([`matcher.py`](Interndhundo/ml_model/matcher.py)):** Uses `langchain_core.prompts.ChatPromptTemplate` piped into `langchain_google_genai.ChatGoogleGenerativeAI` (`gemini-4-hydrogen`) with `.with_structured_output(RecommendationResponse)` (Pydantic) to rank the top `5` internships and return:
  - `match_score` / `match_score_pct` (0–100%)
  - `match_reason` (personalized 1–2 sentence explanation)
  - `skill_gaps` (up to 3 skills to strengthen)
- **Quota & Rate Limiting ([`rate_limiter.py`](Interndhundo/ml_model/rate_limiter.py)):** `GeminiRateLimiter` enforces thread-safe per-minute (`GEMINI_RPM_LIMIT`), persistent global daily (`GEMINI_RPD_LIMIT`), and per-user daily (`GEMINI_USER_RPD_LIMIT`) limits.
- **Graceful Fallback:** If `GEMINI_API_KEY` is unset, rate-limited, or an API call fails, the pipeline falls back to Stage 1 TF-IDF ranking without crashing.
- **Database Persistence:** Recommendations are saved to PostgreSQL/SQLite via the `Recommendation` model ([`models.py`](Interndhundo/models.py)), persist across refreshes/logins, and can be refreshed anytime via **Regenerate AI Matches** on the dashboard.

---

## Key Features & Fixes
- **Auth & Validation ([`forms.py`](Interndhundo/forms.py), [`views.py`](Interndhundo/views.py)):**
  - `RegisterForm` enforces unique usernames/emails (case-insensitive), matching passwords, and Django's `validate_password` rules.
  - `ApplicationForm` validates required fields, normalizes scheme-less LinkedIn URLs (`https://`), safely handles optional `dob`, and rejects future dates.
  - Pre-fills existing application profiles on edit and updates in place instead of creating duplicate records.
  - Django built-in password reset routes (`/password-reset/`) and safe `next` redirects on login.
- **Clean URLs & Auth-Aware Navigation ([`urls.py`](Interndhundo/urls.py), [`script.js`](Interndhundo/static/js/script.js)):**
  - Clean routes (`/login/`, `/register/`, `/dashboard/`, `/application/`, `/health/`) with backward-compatible redirects from legacy `Pages/*.html` paths.
  - Landing page CTAs automatically route authenticated users to `/dashboard/` and guests to `/login/`.
- **Production Readiness ([`settings.py`](SIH/settings.py), [`Dockerfile`](Dockerfile)):**
  - Environment-driven `SECRET_KEY` (fail-fast in production), `DEBUG`, `ALLOWED_HOSTS`, `CSRF_TRUSTED_ORIGINS` (with automatic `RENDER_EXTERNAL_HOSTNAME` / `RENDER_EXTERNAL_URL` support), `DATABASE_URL` parsing with `CONN_MAX_AGE=600`, WhiteNoise `CompressedStaticFilesStorage`, proxy SSL headers, and HSTS.

---

## Project Structure

```text
InternDhundo/
├── manage.py
├── pyproject.toml                  # Project metadata & dependencies (managed by uv)
├── uv.lock                         # Reproducible dependency lockfile (auto-updated by uv add)
├── Dockerfile                      # Production ASGI container (uv + collectstatic + migrate + uvicorn)
├── .dockerignore
├── .python-version
├── .env.example
├── SIH/                            # Django project configuration
│   ├── settings.py
│   ├── urls.py
│   ├── asgi.py
│   └── wsgi.py
└── Interndhundo/                   # Core application
    ├── admin.py
    ├── apps.py
    ├── forms.py                    # RegisterForm & ApplicationForm validation
    ├── models.py                   # Application & Recommendation models
    ├── urls.py
    ├── views.py
    ├── tests.py                    # 14 unit & integration tests
    ├── migrations/
    ├── ml_model/
    │   ├── matcher.py              # Two-stage TF-IDF + LangChain/Gemini matcher
    │   ├── rate_limiter.py         # Thread-safe RPM & persistent daily RPD limiter
    │   └── model_components/
    │       └── indexed_internships.csv
    ├── static/
    │   ├── css/
    │   ├── js/
    │   └── images/
    └── templates/
```

---

## Local Setup (`uv` + Uvicorn)

1. **Install dependencies from `uv.lock`**
   ```bash
   uv sync
   ```
   To add a new dependency and automatically update both `pyproject.toml` and `uv.lock`:
   ```bash
   uv add <package-name>
   ```

2. **Configure environment**
   ```bash
   cp .env.example .env
   ```
   - Set `GEMINI_API_KEY` in `.env` to enable LangChain + Gemini reranking (without it, the app uses Stage 1 TF-IDF fallback).
   - By default, `.env.example` uses local SQLite (`db.sqlite3`). Set `DATABASE_URL` (or `DB_ENGINE=postgres` with `DB_*` credentials) to connect to PostgreSQL / Supabase.

3. **Run migrations, collect static files & start Uvicorn**
   ```bash
   uv run python manage.py migrate
   uv run python manage.py collectstatic --noinput
   uv run uvicorn SIH.asgi:application --reload
   ```

4. **Run tests**
   ```bash
   uv run python manage.py check
   uv run python manage.py test
   ```

---

## Environment Variables

| Variable | Description | Default |
|---|---|---|
| `DJANGO_SECRET_KEY` | Django cryptographic secret key (required when `DJANGO_DEBUG=False`) | Dev-only fallback |
| `DJANGO_DEBUG` | Enable debug mode (`True` / `False`) | `True` |
| `DJANGO_ALLOWED_HOSTS` | Comma-separated allowed hostnames | `127.0.0.1,localhost` |
| `DJANGO_CSRF_TRUSTED_ORIGINS` | Comma-separated HTTPS origins for CSRF | *(empty)* |
| `DATABASE_URL` | PostgreSQL connection URI (e.g., Supabase Session Pooler `?sslmode=require`) | *(empty -> SQLite)* |
| `GEMINI_API_KEY` | Google Gemini API key for LangChain reranking | *(empty -> TF-IDF fallback)* |
| `GEMINI_MODEL` | Gemini model name | `gemini-4-hydrogen` |
| `GEMINI_RPM_LIMIT` | Max Gemini calls per minute | `15` |
| `GEMINI_RPD_LIMIT` | Max global Gemini calls per day (UTC) | `250` |
| `GEMINI_USER_RPD_LIMIT` | Max Gemini calls per user per day (UTC) | `20` |

---

## Deployment

Deployed via **Docker + Uvicorn** on **Render** ([https://interndhundo.onrender.com/](https://interndhundo.onrender.com/)) backed by **Supabase PostgreSQL** (Session Pooler on port `5432` with `sslmode=require`) and health checks on `/health/`.

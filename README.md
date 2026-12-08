# InternDhundo

**Live Deployment:** [https://interndhundo.onrender.com/](https://interndhundo.onrender.com/)

PM Internship Allocation Scheme web application that matches applicants to internships using a two-stage **LangChain + Gemini (`gemini-4-hydrogen`)** recommendation pipeline, **Clerk Core 3** authentication, PDF resume auto-fill, and a full internship browse & application tracker—built with **Django 5.2**, **Uvicorn (ASGI)**, **WhiteNoise**, **PostgreSQL (Supabase)**, and **`uv`**.

---

## Evolution of the AI Recommendation System

### Before (Legacy Pipeline)
- **Startup-coupled loading:** `InterndhundoConfig.ready()` in `Interndhundo/apps.py` eagerly imported `torch`, `spacy`, `sentence_transformers`, and `dill` at Django boot, blocking and breaking management commands (`check`, `migrate`, `test`).
- **Static hybrid scoring:** Combined `spacy` (`en_core_web_sm`) POS/lemma extraction, `scikit-learn 1.5.0` pickled TF-IDF artifacts (`tfidf_vectorizer.pkl`, `tfidf_vectors.pkl`), and `sentence-transformers` (`all-mpnet-base-v2`) + `torch` embeddings (`semantic_embeddings.pt`) with fixed weights (`optimal_weights.json`).
- **Ephemeral results:** Recommendations were passed via `request.session.pop("recommendations", None)`, disappearing on the first dashboard refresh.
- **No quota protection:** No rate limiting or structured explanation of *why* an internship matched or which skills were missing.

### After (Current Two-Stage GenAI Pipeline)
- **Stage 1 — Fast In-Memory Candidate Retrieval ([`matcher.py`](Interndhundo/ml_model/matcher.py)):** Loads active `Internship` rows from PostgreSQL/SQLite (with automatic fallback to `indexed_internships.csv` if unseeded), pre-filters by applicant work preference (`remote` vs. `offline` + `city`), and builds an in-memory `TfidfVectorizer(stop_words="english", ngram_range=(1, 2))` index—eliminating `torch`, `spacy`, `sentence-transformers`, `dill`, and stale pickle version warnings.
- **Stage 2 — LangChain + Gemini Structured Reranking ([`matcher.py`](Interndhundo/ml_model/matcher.py)):** Uses `langchain_core.prompts.ChatPromptTemplate` piped into `langchain_google_genai.ChatGoogleGenerativeAI` (`gemini-4-hydrogen`) with `.with_structured_output(RecommendationResponse)` (Pydantic) to rank the top `5` internships and return:
  - `match_score` / `match_score_pct` (0–100%)
  - `match_reason` (personalized 1–2 sentence explanation)
  - `skill_gaps` (up to 3 skills to strengthen)
- **Non-Blocking Async Execution:** Provides both synchronous (`chain.invoke`) and async (`await chain.ainvoke` via `recommend_internships_async` and `POST /recommendations/generate/`) paths for Uvicorn ASGI workers.
- **Quota & Profile-Hash Caching ([`rate_limiter.py`](Interndhundo/ml_model/rate_limiter.py), [`views.py`](Interndhundo/views.py)):**
  - `GeminiRateLimiter` enforces thread-safe per-minute (`GEMINI_RPM_LIMIT`), persistent global daily (`GEMINI_RPD_LIMIT`), and per-user daily (`GEMINI_USER_RPD_LIMIT`) limits.
  - `Application.profile_hash` caches recommendations when matching profile fields haven't changed, while **Regenerate AI Matches** forces a fresh run on demand.
- **Graceful Fallback:** If `GEMINI_API_KEY` is unset, rate-limited, or an API call fails, the pipeline falls back to Stage 1 TF-IDF ranking without crashing.

---

## Features

- **Clerk Core 3 Authentication ([`clerk_auth.py`](Interndhundo/clerk_auth.py)):**
  - Mounts Clerk's `@clerk/clerk-js@6` + `@clerk/ui@1` `SignIn` and `SignUp` components on `/login/` and `/register/`, verifies RS256 session JWTs via JWKS (`PyJWT[crypto]`) at `POST /auth/clerk/callback/`, and syncs/links Django `User` accounts (with automatic fallback to Django auth forms when Clerk keys are unset).
- **Database Internship Catalog & Seeder ([`models.py`](Interndhundo/models.py), [`seed_internships.py`](Interndhundo/management/commands/seed_internships.py)):**
  - `Internship` model stores `company`, `location`, `is_remote`, `stipend`, `duration`, `apply_url`, `required_skills`, and `description`.
  - `python manage.py seed_internships` idempotently imports CSV/JSON feeds using batched `bulk_create(..., update_conflicts=True)`.
- **Browse & Application Tracker ([`internships.html`](Interndhundo/templates/internships.html), [`dashboard.html`](Interndhundo/templates/dashboard.html)):**
  - `/internships/` provides paginated search (`q`), `Remote only`, and `city` filtering.
  - `InternshipTracker` lets users **Save**, **Mark Applied**, update statuses (`Saved`, `Applied`, `Interviewing`, `Offer`, `Rejected`), or **Remove** internships directly from the dashboard or browse page.
- **PDF Resume Auto-Fill ([`resume_parser.py`](Interndhundo/ml_model/resume_parser.py), [`application.html`](Interndhundo/templates/application.html)):**
  - Upload a PDF resume (max 2 MB, processed in-memory via `pypdf`) at `POST /application/parse-resume/` to auto-populate `fullName`, `email`, `phone`, `linkedin`, `degree`, `skills`, `interestedRoles`, `experience`, and `achievements` via LangChain + Gemini.
- **Validation, Email & UI/UX:**
  - `ApplicationForm` & `RegisterForm` validation, profile pre-fill & in-place updates, production SMTP email support for password resets, responsive mobile navigation, match badges, skill-gap chips, and status pills.

---

## Project Structure

```text
InternDhundo/
├── manage.py
├── pyproject.toml                      # Project metadata & dependencies (managed by uv)
├── uv.lock                             # Reproducible dependency lockfile (auto-updated by uv add)
├── Dockerfile                          # Production ASGI container (uv + collectstatic + migrate + uvicorn)
├── .dockerignore
├── .python-version
├── .env.example
├── SIH/                                # Django project configuration
│   ├── settings.py
│   ├── urls.py
│   ├── asgi.py
│   └── wsgi.py
└── Interndhundo/                       # Core application
    ├── admin.py
    ├── apps.py
    ├── clerk_auth.py                   # Clerk JWKS verification & Django User sync
    ├── forms.py                        # RegisterForm & ApplicationForm validation
    ├── models.py                       # Application, Internship, Recommendation, InternshipTracker
    ├── urls.py
    ├── views.py
    ├── tests.py                        # 28 unit & integration tests
    ├── management/
    │   └── commands/
    │       └── seed_internships.py     # Batched CSV/JSON catalog seeder
    ├── migrations/
    ├── ml_model/
    │   ├── matcher.py                  # Two-stage TF-IDF + LangChain/Gemini matcher (sync & async)
    │   ├── rate_limiter.py             # Thread-safe RPM & persistent daily RPD limiter
    │   ├── resume_parser.py            # In-memory PDF extraction + Gemini structured parser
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
   - Set `GEMINI_API_KEY` in `.env` to enable LangChain + Gemini reranking and PDF resume auto-fill.
   - Set `CLERK_PUBLISHABLE_KEY` and `CLERK_SECRET_KEY` to enable Clerk SignIn/SignUp (optional locally; falls back to Django auth when unset).
   - By default, `.env.example` uses local SQLite (`db.sqlite3`). Set `DATABASE_URL` (or `DB_ENGINE=postgres` with `DB_*` credentials) to connect to PostgreSQL / Supabase.

3. **Run migrations, seed internships, collect static files & start Uvicorn**
   ```bash
   uv run python manage.py migrate
   uv run python manage.py seed_internships
   uv run python manage.py collectstatic --noinput
   uv run uvicorn SIH.asgi:application --reload
   ```

4. **Run checks & tests**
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
| `GEMINI_API_KEY` | Google Gemini API key for LangChain reranking & resume parsing | *(empty -> TF-IDF fallback)* |
| `GEMINI_MODEL` | Gemini model name | `gemini-4-hydrogen` |
| `GEMINI_RPM_LIMIT` | Max Gemini calls per minute | `15` |
| `GEMINI_RPD_LIMIT` | Max global Gemini calls per day (UTC) | `250` |
| `GEMINI_USER_RPD_LIMIT` | Max Gemini calls per user per day (UTC) | `20` |
| `CLERK_PUBLISHABLE_KEY` | Clerk Publishable Key (`pk_test_...` / `pk_live_...`) | *(empty -> Django auth)* |
| `CLERK_SECRET_KEY` | Clerk Secret Key (`sk_test_...` / `sk_live_...`) | *(empty)* |
| `EMAIL_HOST` | SMTP host for production password reset emails | *(empty -> console)* |
| `EMAIL_PORT` | SMTP port | `587` |
| `EMAIL_HOST_USER` | SMTP username | *(empty)* |
| `EMAIL_HOST_PASSWORD` | SMTP password | *(empty)* |
| `EMAIL_USE_TLS` | Enable TLS for SMTP (`True` / `False`) | `True` |
| `DEFAULT_FROM_EMAIL` | Sender address for outgoing emails | `noreply@interndhundo.local` |

---

## Deployment

Deployed via **Docker + Uvicorn** on **Render** ([https://interndhundo.onrender.com/](https://interndhundo.onrender.com/)) backed by **Supabase PostgreSQL** (Session Pooler on port `5432` with `sslmode=require`), **Clerk** authentication, and health checks on `/health/`.

# InternDhundo — Production Upgrade Plan

Goal: Turn [https://interndhundo.onrender.com/](https://interndhundo.onrender.com/) into a real-world usable internship platform **one phase at a time**, keeping the live Render + Supabase deployment working at every step.

---

## Safe Deployment Rules (Apply to Every Phase)
1. **Backward-compatible migrations only:** New fields on existing models (`Application`, `Recommendation`) must be nullable or have safe defaults so `migrate` never fails on live Supabase data.
2. **Zero-downtime fallbacks:** New data sources (like the `Internship` DB table) must fall back to `indexed_internships.csv` if empty, so the app works immediately after deploy before seeding.
3. **Pre-push gate:** Before every `git push` to `main`:
   ```powershell
   uv lock
   uv run python manage.py check --deploy
   uv run python manage.py test
   ```
4. **Auto-deploy flow:** Push to GitHub -> Render builds `Dockerfile` -> runs `migrate --noinput` against Supabase -> passes `/health/` -> switches live traffic.

---

## Phase 1 — Real `Internship` Catalog & Location/Remote Filtering
**Why:** Currently `indexed_internships.csv` is static and lacks company name, location, remote flag, stipend, duration, and apply URL.

- **Model (`Interndhundo/models.py`):**
  - Add `Internship` (`external_id`, `title`, `company`, `location`, `is_remote`, `stipend`, `duration`, `required_skills`, `description`, `apply_url`, `source`, `is_active`, `posted_at`).
  - Add optional `company`, `location`, `is_remote`, `stipend`, `apply_url` fields (with defaults/nullable) to `Recommendation`.
- **Management Command (`Interndhundo/management/commands/seed_internships.py`):**
  - Idempotently import `indexed_internships.csv` or external JSON/CSV feeds into `Internship` (`update_or_create` on `external_id`).
- **Matcher (`Interndhundo/ml_model/matcher.py`):**
  - Load active `Internship` rows from DB (fallback to `indexed_internships.csv` if table is empty).
  - Pre-filter candidates by applicant `preference` (`remote` vs `offline`) and `city` when matches exist.
- **Verification:** Tests for DB catalog loading, remote/city filtering, and fallback; run `seed_internships` on Render/Supabase after deploy.

---

## Phase 2 — Save, Apply & Track Workflow + `/internships/` Browse Page
**Why:** Users currently only see a read-only list of 5 recommendations on the dashboard.

- **Model (`Interndhundo/models.py`):**
  - Add `InternshipTracker` (`user`, `internship`, `status`: `saved` / `applied` / `interviewing` / `offer` / `rejected`, `notes`, `updated_at`).
- **Views & Routes (`Interndhundo/views.py`, `Interndhundo/urls.py`):**
  - `POST /internships/<id>/track/` to save, mark applied, or update status.
  - `GET /internships/` searchable/filterable catalog page (query by keyword/skill, remote-only, city).
- **Templates (`dashboard.html`, `internships.html`):**
  - Add **Save**, **Apply** (external link if `apply_url` exists), and status selector on dashboard cards.
  - Add **Saved & Applied** tracker section on dashboard.

---

## Phase 3 — Resume Upload (PDF) & Gemini Auto-Fill
**Why:** Manually typing 20 fields in `application.html` causes user drop-off.

- **Dependencies:** `uv add pypdf` (updates `pyproject.toml` and `uv.lock`).
- **Extractor (`Interndhundo/ml_model/resume_parser.py`):**
  - Extract text from uploaded PDF (size-capped, e.g. 2 MB, in-memory—no disk persistence needed on ephemeral Render containers).
  - Use LangChain + `ChatGoogleGenerativeAI` structured output (`ParsedResume` Pydantic model) to extract `fullName`, `email`, `phone`, `degree`, `skills`, `interestedRoles`, `experience`, `achievements`.
  - Respect `GeminiRateLimiter` so resume parsing shares quota protection.
- **UI (`application.html`):**
  - Add **Upload Resume (PDF) to Auto-Fill** button that populates form fields for user review before submitting.

---

## Phase 4 — Production Email & Quota Caching
**Why:** Password reset currently only logs to console in `DEBUG=True`, and repeated clicks on "Regenerate AI Matches" without profile edits spend Gemini quota.

- **SMTP Config (`SIH/settings.py`, `.env.example`):**
  - Support `EMAIL_HOST`, `EMAIL_PORT`, `EMAIL_HOST_USER`, `EMAIL_HOST_PASSWORD`, `EMAIL_USE_TLS`, `DEFAULT_FROM_EMAIL` when `DEBUG=False` (compatible with Resend, Brevo, or Gmail SMTP).
- **Profile-Hash Caching (`Interndhundo/models.py`, `views.py`):**
  - Store `profile_hash` on `Application` / `Recommendation`; if the profile hasn't changed and cached `genai` recommendations exist, skip redundant Gemini calls (unless user explicitly forces refresh).

---

## Phase 5 — Non-Blocking Async Matching UX
**Why:** Synchronous LLM calls during form `POST` can feel slow under load.

- **Async / Polling Flow:**
  - Save the `Application` immediately and redirect to `/dashboard/` with a loading indicator if matching is triggered asynchronously, or run LangChain `ainvoke` inside an async Django view under Uvicorn.

# InternDhundo

PM Internship Allocation Scheme web application powered by a two-stage LangChain + Gemini (`gemini-4-hydrogen`) recommendation pipeline, served via Django + Uvicorn (ASGI).

## Project Structure

```
InternDhundo/
├── manage.py
├── pyproject.toml              # Project metadata & dependencies (managed by uv)
├── uv.lock                     # Reproducible dependency lockfile (auto-updated by uv add)
├── .python-version
├── .env.example
├── SIH/                        # Django project configuration (ASGI/WSGI/settings)
│   ├── settings.py
│   ├── urls.py
│   ├── asgi.py
│   └── wsgi.py
└── Interndhundo/               # Core application
    ├── admin.py
    ├── apps.py
    ├── models.py
    ├── urls.py
    ├── views.py
    ├── tests.py
    ├── migrations/
    ├── ml_model/
    │   ├── matcher.py          # Two-stage TF-IDF + LangChain/Gemini matcher
    │   └── model_components/   # Pre-trained TF-IDF artifacts & internship catalog
    ├── static/
    │   ├── css/
    │   ├── js/
    │   └── images/
    └── templates/
```

## Quick Start (uv + Uvicorn)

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
   Set `GEMINI_API_KEY` in `.env` to enable LangChain + Gemini reranking (without it, the pipeline falls back to local TF-IDF ranking). By default, `.env.example` uses SQLite (`db.sqlite3`); set `DB_ENGINE=postgres` and database credentials to use PostgreSQL.

3. **Run migrations & start Uvicorn**
   ```bash
   uv run python manage.py migrate
   uv run uvicorn SIH.asgi:application --reload
   ```

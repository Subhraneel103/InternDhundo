"""Thread-safe RPM and daily RPD rate limiter for Gemini API calls."""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_STATE_FILE = Path(__file__).resolve().parent.parent.parent / ".gemini_ratelimit.json"


class GeminiRateLimiter:
    """Enforces per-minute (RPM), global daily (RPD), and per-user daily limits."""

    def __init__(
        self,
        rpm_limit: int | None = None,
        rpd_limit: int | None = None,
        user_rpd_limit: int | None = None,
        state_file: Path | None = None,
    ) -> None:
        self.rpm_limit = (
            rpm_limit
            if rpm_limit is not None
            else int(os.environ.get("GEMINI_RPM_LIMIT", "15"))
        )
        self.rpd_limit = (
            rpd_limit
            if rpd_limit is not None
            else int(os.environ.get("GEMINI_RPD_LIMIT", "250"))
        )
        self.user_rpd_limit = (
            user_rpd_limit
            if user_rpd_limit is not None
            else int(os.environ.get("GEMINI_USER_RPD_LIMIT", "20"))
        )
        self.state_file = state_file or DEFAULT_STATE_FILE
        self._lock = threading.Lock()
        self._minute_window: deque[float] = deque()

    @staticmethod
    def _today_utc() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _load_daily_state(self, today: str) -> dict:
        if self.state_file.exists():
            try:
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
                if data.get("date") == today:
                    return {
                        "date": today,
                        "global_count": int(data.get("global_count", 0)),
                        "users": dict(data.get("users", {})),
                    }
            except (OSError, ValueError, TypeError):
                pass
        return {"date": today, "global_count": 0, "users": {}}

    def _save_daily_state(self, state: dict) -> None:
        try:
            self.state_file.write_text(json.dumps(state), encoding="utf-8")
        except OSError:
            pass

    def acquire(self, user_id: str | int | None = None) -> tuple[bool, str]:
        """Attempt to consume 1 API quota unit.

        Returns (True, "") if allowed, or (False, reason) if a limit is reached.
        """
        now = time.monotonic()
        today = self._today_utc()

        with self._lock:
            # Prune timestamps older than 60 seconds
            while self._minute_window and now - self._minute_window[0] >= 60.0:
                self._minute_window.popleft()

            if self.rpm_limit > 0 and len(self._minute_window) >= self.rpm_limit:
                return False, f"Per-minute rate limit reached ({self.rpm_limit} RPM)."

            state = self._load_daily_state(today)
            if self.rpd_limit > 0 and state["global_count"] >= self.rpd_limit:
                return False, f"Daily global API limit reached ({self.rpd_limit} RPD)."

            user_key = str(user_id) if user_id is not None else None
            if user_key is not None and self.user_rpd_limit > 0:
                user_count = int(state["users"].get(user_key, 0))
                if user_count >= self.user_rpd_limit:
                    return (
                        False,
                        f"Daily per-user API limit reached ({self.user_rpd_limit} requests/day).",
                    )

            # Consume quota
            self._minute_window.append(now)
            state["global_count"] += 1
            if user_key is not None:
                state["users"][user_key] = int(state["users"].get(user_key, 0)) + 1
            self._save_daily_state(state)
            return True, ""


_default_limiter: GeminiRateLimiter | None = None
_limiter_lock = threading.Lock()


def get_rate_limiter() -> GeminiRateLimiter:
    """Return the process-wide GeminiRateLimiter singleton."""
    global _default_limiter
    if _default_limiter is None:
        with _limiter_lock:
            if _default_limiter is None:
                _default_limiter = GeminiRateLimiter()
    return _default_limiter

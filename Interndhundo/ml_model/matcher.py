"""Two-stage GenAI internship matching pipeline.

Stage 1: Fast local TF-IDF candidate retrieval over the internship catalog.
Stage 2: LangChain + Gemini (gemini-4-hydrogen) structured reranking and
         personalized reasoning, with graceful TF-IDF fallback.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from .rate_limiter import GeminiRateLimiter, get_rate_limiter

logger = logging.getLogger(__name__)

COMPONENTS_DIR = Path(__file__).resolve().parent / "model_components"
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"

_lock = threading.Lock()
_catalog_df: pd.DataFrame | None = None
_tfidf_vectorizer: Any = None
_tfidf_vectors: Any = None


class RankedInternship(BaseModel):
    internship_id: int = Field(description="ID of the matched internship from the candidate list.")
    match_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Normalized fit score between 0.0 and 1.0.",
    )
    match_reason: str = Field(
        description="Concise 1-2 sentence explanation of why this internship fits the applicant."
    )
    skill_gaps: list[str] = Field(
        default_factory=list,
        description="Up to 3 relevant skills the applicant may want to strengthen.",
    )


class RecommendationResponse(BaseModel):
    recommendations: list[RankedInternship] = Field(
        description="Top internship recommendations ordered from highest to lowest fit."
    )


def _load_catalog() -> tuple[pd.DataFrame, Any, Any] | None:
    """Lazily load the internship dataset and build the in-memory TF-IDF index."""
    global _catalog_df, _tfidf_vectorizer, _tfidf_vectors

    if _catalog_df is not None:
        return _catalog_df, _tfidf_vectorizer, _tfidf_vectors

    with _lock:
        if _catalog_df is not None:
            return _catalog_df, _tfidf_vectorizer, _tfidf_vectors

        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            catalog_path = COMPONENTS_DIR / "indexed_internships.csv"
            df = pd.read_csv(catalog_path)
            corpus = (
                df["title"].fillna("")
                + " "
                + df["required_skills"].fillna("")
                + " "
                + df["description"].fillna("")
            ).tolist()

            vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            vectors = vectorizer.fit_transform(corpus)

            _catalog_df = df
            _tfidf_vectorizer = vectorizer
            _tfidf_vectors = vectors

            logger.info("Indexed %d internships in-memory for matching.", len(_catalog_df))
            return _catalog_df, _tfidf_vectorizer, _tfidf_vectors
        except FileNotFoundError:
            logger.exception("Internship catalog not found in '%s'.", COMPONENTS_DIR)
        except Exception:
            logger.exception("Failed to load internship catalog.")

    return None


def _build_applicant_text(application: Any) -> str:
    parts = [
        f"Degree: {getattr(application, 'degree', '') or ''}",
        f"Interested Roles: {getattr(application, 'interested_roles', '') or ''}",
        f"Skills: {getattr(application, 'skills', '') or ''}",
        f"Experience: {getattr(application, 'experience', '') or ''}",
        f"Achievements: {getattr(application, 'achievements', '') or ''}",
        f"Preference: {getattr(application, 'preference', '') or ''}",
        f"City: {getattr(application, 'city', '') or ''}",
    ]
    return "\n".join(parts)


def retrieve_candidates(
    application: Any,
    catalog_df: pd.DataFrame,
    tfidf_vectorizer: Any = None,
    tfidf_vectors: Any = None,
    candidate_limit: int = 20,
) -> pd.DataFrame:
    """Stage 1: Retrieve top candidate internships using TF-IDF (or keyword fallback)."""
    applicant_text = _build_applicant_text(application)

    if tfidf_vectorizer is not None and tfidf_vectors is not None:
        from sklearn.metrics.pairwise import cosine_similarity

        query_vec = tfidf_vectorizer.transform([applicant_text])
        scores = cosine_similarity(query_vec, tfidf_vectors)[0]
    else:
        query_tokens = set(applicant_text.lower().split())
        scores = np.array(
            [
                len(
                    query_tokens
                    & set(
                        f"{row.get('title', '')} {row.get('required_skills', '')}".lower().split()
                    )
                )
                for _, row in catalog_df.iterrows()
            ],
            dtype=float,
        )
        if scores.max() > 0:
            scores = scores / scores.max()

    fetch_count = min(candidate_limit * 2, len(catalog_df))
    top_indices = np.argsort(scores)[-fetch_count:][::-1]
    candidates = catalog_df.iloc[top_indices].copy()
    candidates["retrieval_score"] = scores[top_indices]
    candidates.drop_duplicates(subset=["title", "required_skills"], keep="first", inplace=True)
    return candidates.head(candidate_limit)


def _rerank_with_gemini(
    application: Any,
    candidates: pd.DataFrame,
    top_n: int,
) -> list[dict[str, Any]]:
    """Stage 2: Rerank candidates and generate personalized explanations via LangChain."""
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_google_genai import ChatGoogleGenerativeAI

    model_name = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    applicant_profile = _build_applicant_text(application)

    candidate_lines = [
        (
            f"- ID {int(row['internship_id'])}: {row['title']} | "
            f"Skills: {row['required_skills']} | Description: {row['description']}"
        )
        for _, row in candidates.iterrows()
    ]

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert career counselor and internship matcher for the PM Internship Scheme. "
                "Select and rank the top {top_n} best-fitting internships from the candidate list. "
                "Only use internship_id values present in the candidate list.",
            ),
            (
                "human",
                "APPLICANT PROFILE:\n{applicant_profile}\n\n"
                "CANDIDATE INTERNSHIPS:\n{candidates_text}",
            ),
        ]
    )

    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=os.environ.get("GEMINI_API_KEY"),
        temperature=0.2,
    )
    chain = prompt | llm.with_structured_output(RecommendationResponse)

    parsed: RecommendationResponse = chain.invoke(
        {
            "top_n": top_n,
            "applicant_profile": applicant_profile,
            "candidates_text": "\n".join(candidate_lines),
        }
    )

    candidates_by_id = {
        int(row["internship_id"]): row for _, row in candidates.iterrows()
    }

    results: list[dict[str, Any]] = []
    for item in parsed.recommendations[:top_n]:
        row = candidates_by_id.get(item.internship_id)
        if row is None:
            continue
        results.append(
            {
                "internship_id": int(row["internship_id"]),
                "title": str(row["title"]),
                "description": str(row["description"]),
                "required_skills": str(row["required_skills"]),
                "match_score": round(float(item.match_score), 3),
                "match_score_pct": round(float(item.match_score) * 100),
                "match_reason": item.match_reason,
                "skill_gaps": item.skill_gaps[:3],
                "pipeline_mode": "genai",
            }
        )
    return results


def _fallback_recommendations(
    candidates: pd.DataFrame,
    top_n: int,
    reason: str | None = None,
    pipeline_mode: str = "tfidf_fallback",
) -> list[dict[str, Any]]:
    """Fallback ranking when GEMINI_API_KEY is unset, rate-limited, or fails."""
    default_reason = (
        "Matched via keyword & role similarity (configure GEMINI_API_KEY for GenAI reasoning)."
    )
    results: list[dict[str, Any]] = []
    for _, row in candidates.head(top_n).iterrows():
        score = float(row.get("retrieval_score", 0.0))
        results.append(
            {
                "internship_id": int(row["internship_id"]),
                "title": str(row["title"]),
                "description": str(row["description"]),
                "required_skills": str(row["required_skills"]),
                "match_score": round(score, 3),
                "match_score_pct": round(score * 100),
                "match_reason": reason or default_reason,
                "skill_gaps": [],
                "pipeline_mode": pipeline_mode,
            }
        )
    return results


def recommend_internships(
    application: Any,
    top_n: int = 5,
    candidate_limit: int = 20,
    user_id: str | int | None = None,
    rate_limiter: GeminiRateLimiter | None = None,
) -> list[dict[str, Any]] | None:
    """Return top matching internships for an Application, or None if catalog unavailable."""
    loaded = _load_catalog()
    if loaded is None:
        return None

    catalog_df, tfidf_vectorizer, tfidf_vectors = loaded
    candidates = retrieve_candidates(
        application=application,
        catalog_df=catalog_df,
        tfidf_vectorizer=tfidf_vectorizer,
        tfidf_vectors=tfidf_vectors,
        candidate_limit=candidate_limit,
    )

    if os.environ.get("GEMINI_API_KEY"):
        limiter = rate_limiter or get_rate_limiter()
        effective_user_id = (
            user_id if user_id is not None else getattr(application, "user_id", None)
        )
        allowed, limit_reason = limiter.acquire(user_id=effective_user_id)
        if not allowed:
            logger.warning("Gemini API call skipped: %s", limit_reason)
            return _fallback_recommendations(
                candidates,
                top_n=top_n,
                reason=f"Matched via fast local ranking ({limit_reason})",
                pipeline_mode="rate_limited",
            )

        try:
            genai_results = _rerank_with_gemini(
                application=application,
                candidates=candidates,
                top_n=top_n,
            )
            if genai_results:
                return genai_results
        except Exception:
            logger.exception("Gemini reranking failed; falling back to TF-IDF ranking.")

    return _fallback_recommendations(candidates, top_n=top_n)

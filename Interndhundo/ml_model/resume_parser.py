"""PDF resume text extraction and LangChain + Gemini structured profile parsing."""

from __future__ import annotations

import io
import os
from typing import Any

from pydantic import BaseModel, Field

from .rate_limiter import GeminiRateLimiter, get_rate_limiter

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
MAX_RESUME_BYTES = 2 * 1024 * 1024  # 2 MB
MAX_EXTRACTED_CHARS = 12000


class RateLimitExceededError(Exception):
    """Raised when Gemini API rate limit is reached."""


class ParsedResume(BaseModel):
    fullName: str = Field(default="", description="Applicant's full name.")
    email: str = Field(default="", description="Primary email address.")
    phone: str = Field(default="", description="Phone number.")
    linkedin: str = Field(default="", description="LinkedIn profile URL if present.")
    degree: str = Field(default="", description="Highest or current degree and major.")
    skills: str = Field(
        default="",
        description="Comma-separated list of technical and domain skills.",
    )
    interestedRoles: str = Field(
        default="",
        description="Comma-separated list of 1-3 suitable internship roles.",
    )
    experience: str = Field(
        default="",
        description="Concise summary of internships, projects, and work experience.",
    )
    achievements: str = Field(
        default="",
        description="Concise summary of awards, hackathons, certifications, or notable achievements.",
    )


def extract_text_from_pdf(file_obj: Any, max_bytes: int = MAX_RESUME_BYTES) -> str:
    """Read an uploaded PDF in memory and extract its plain text."""
    from pypdf import PdfReader

    if hasattr(file_obj, "seek"):
        file_obj.seek(0)
    raw_bytes = file_obj.read(max_bytes + 1)
    if not raw_bytes:
        raise ValueError("Uploaded PDF file is empty.")
    if len(raw_bytes) > max_bytes:
        raise ValueError("PDF file exceeds the 2 MB size limit.")

    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise ValueError("Could not read PDF file. Ensure it is a valid, unencrypted PDF.") from exc

    pages_text: list[str] = []
    for page in reader.pages[:10]:
        text = page.extract_text() or ""
        if text.strip():
            pages_text.append(text.strip())

    combined = "\n\n".join(pages_text).strip()
    if not combined:
        raise ValueError("No selectable text found in PDF (scanned image PDFs are not supported).")

    return combined[:MAX_EXTRACTED_CHARS]


def parse_resume_pdf(
    file_obj: Any,
    user_id: str | int | None = None,
    rate_limiter: GeminiRateLimiter | None = None,
) -> dict[str, str]:
    """Extract text from a PDF resume and parse it into application form fields."""
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not configured on the server.")

    resume_text = extract_text_from_pdf(file_obj)

    limiter = rate_limiter or get_rate_limiter()
    allowed, reason = limiter.acquire(user_id=user_id)
    if not allowed:
        raise RateLimitExceededError(reason)

    from langchain_core.prompts import ChatPromptTemplate
    from langchain_google_genai import ChatGoogleGenerativeAI

    model_name = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You extract structured internship application fields from a student's resume. "
                "Only extract facts present in the resume; leave unknown fields as empty strings.",
            ),
            ("human", "RESUME TEXT:\n{resume_text}"),
        ]
    )
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=os.environ.get("GEMINI_API_KEY"),
        temperature=0.0,
    )
    chain = prompt | llm.with_structured_output(ParsedResume)
    parsed: ParsedResume = chain.invoke({"resume_text": resume_text})
    return parsed.model_dump()

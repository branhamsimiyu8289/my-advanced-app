"""
Multi-Step AI Content Pipeline
------------------------------
Transforms a user-supplied topic or article URL into a structured content package:
  1. Input validation & source ingestion (URL scraping or topic framing)
  2. Key insight & thesis extraction (Gemini API)
  3. Long-form Markdown blog post generation (Gemini API)
  4. Social distribution assets: 5 tweets (<= 280 chars) + 1 LinkedIn post + 1 Facebook post

Includes structured error types, exponential-backoff retries, and Gemini model fallback.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from dotenv import find_dotenv, load_dotenv

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_MODELS: tuple[str, ...] = (
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemini-3.1-flash-lite-preview",
    "gemini-3-flash-preview",
)
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
AUTH_STATUS_CODES = frozenset({401, 403})

DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_URL_TIMEOUT_SECONDS = 15.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_BASE_DELAY = 1.0
MAX_SOURCE_CHARS = 12_000
MAX_INPUT_CHARS = 2_000
TWEET_MAX_CHARS = 280
REQUIRED_TWEET_COUNT = 5
USER_AGENT = "ContentPipelineBot/1.0 (+https://example.com/content-pipeline)"

logger = logging.getLogger("content_pipeline.pipeline")


class PipelineError(RuntimeError):
    """Base exception for all content pipeline failures."""

    status_code = 500

    def __init__(self, message: str, *, user_message: str | None = None) -> None:
        super().__init__(message)
        self.user_message = user_message or message


class PipelineValidationError(PipelineError):
    """Raised when the user input (topic/URL/options) fails validation."""

    status_code = 400


class SourceFetchError(PipelineError):
    """Raised when fetching or parsing a source URL fails."""

    status_code = 502


class LLMAuthError(PipelineError):
    """Raised when GEMINI_API_KEY is missing or rejected (HTTP 401/403)."""

    status_code = 401


class LLMServiceError(PipelineError):
    """Raised when the Gemini API fails across retries and fallback models."""

    status_code = 502


@dataclass
class SourceContext:
    """Normalized source material gathered in Step 1 of the pipeline."""

    raw_input: str
    input_type: str  # "url" or "topic"
    title: str
    content: str
    source_url: str | None = None
    word_count: int = 0


@dataclass
class ContentInsights:
    """Structured strategic insights extracted in Step 2."""

    core_thesis: str
    target_audience: str
    key_points: list[str] = field(default_factory=list)
    hooks: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)


@dataclass
class ContentPackage:
    """Final structured deliverable produced by the multi-step pipeline."""

    input_value: str
    input_type: str
    source_title: str
    tone: str
    audience: str
    insights: ContentInsights
    blog_post: str
    tweets: list[str]
    linkedin_post: str
    facebook_post: str = ""
    models_used: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the content package to a JSON-compatible dictionary."""
        return asdict(self)


def load_api_key() -> str:
    """Load GEMINI_API_KEY from local .env files or environment variables."""
    project_env = Path(__file__).resolve().parent / ".env"
    if project_env.is_file():
        load_dotenv(project_env, override=False)

    found_env = find_dotenv(usecwd=True)
    if found_env:
        load_dotenv(found_env, override=False)

    return os.getenv("GEMINI_API_KEY", "").strip()


def resolve_models(model_override: str | None = None) -> list[str]:
    """Return ordered Gemini model candidates from override, env, and defaults."""
    env_models = [
        m.strip()
        for m in os.getenv("GEMINI_MODELS", "").split(",")
        if m.strip()
    ]
    env_single = os.getenv("GEMINI_MODEL", "").strip()

    ordered: list[str] = []
    for candidate in (
        ([model_override.strip()] if model_override and model_override.strip() else [])
        + ([env_single] if env_single else [])
        + env_models
        + list(DEFAULT_MODELS)
    ):
        if candidate not in ordered:
            ordered.append(candidate)
    return ordered


def is_url_like(text: str) -> bool:
    """Return True if the input looks like a web URL (http/https or bare domain)."""
    stripped = text.strip()
    if not stripped or " " in stripped or "\n" in stripped:
        return False
    lower = stripped.lower()
    if lower.startswith(("http://", "https://", "ftp://", "file://", "javascript:")):
        return True
    parsed = urlparse(f"https://{stripped}")
    return bool(
        parsed.netloc
        and "." in parsed.netloc
        and re.match(r"^[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(:\d+)?(/.*)?$", stripped)
    )


def validate_url(raw_url: str) -> str:
    """
    Validate and normalize an external HTTP/HTTPS URL.

    Blocks non-HTTP(S) schemes and obvious loopback/private IP addresses.
    """
    candidate = raw_url.strip()
    if "://" not in candidate:
        candidate = f"https://{candidate}"

    parsed = urlparse(candidate)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise PipelineValidationError(
            f"Unsupported URL scheme: {scheme!r}",
            user_message="Only http:// and https:// URLs are supported.",
        )

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise PipelineValidationError(
            "URL is missing a hostname.",
            user_message="Please provide a complete URL including a domain name.",
        )

    if hostname in {"localhost", "0.0.0.0"} or hostname.endswith(
        (".localhost", ".local", ".internal")
    ):
        raise PipelineValidationError(
            f"Blocked local hostname: {hostname}",
            user_message="Local or internal hostnames cannot be fetched.",
        )

    try:
        ip_obj = ipaddress.ip_address(hostname)
    except ValueError:
        ip_obj = None

    if ip_obj is not None and (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
    ):
        raise PipelineValidationError(
            f"Blocked private/reserved IP address: {hostname}",
            user_message="Private or internal IP addresses cannot be fetched.",
        )

    return parsed.geturl()


def validate_user_input(raw_input: str) -> tuple[str, str]:
    """
    Validate user input and classify it as ('url', normalized_url) or ('topic', cleaned_topic).
    """
    if not isinstance(raw_input, str):
        raise PipelineValidationError(
            "Input must be a string.",
            user_message="Please enter a topic or URL as text.",
        )

    cleaned = raw_input.strip()
    if not cleaned:
        raise PipelineValidationError(
            "Input is empty.",
            user_message="Please enter a topic or article URL to generate content.",
        )

    if len(cleaned) > MAX_INPUT_CHARS:
        raise PipelineValidationError(
            f"Input exceeds {MAX_INPUT_CHARS} characters.",
            user_message=f"Input is too long ({len(cleaned)} chars). Maximum is {MAX_INPUT_CHARS} characters.",
        )

    if is_url_like(cleaned):
        return "url", validate_url(cleaned)

    if len(cleaned) < 3:
        raise PipelineValidationError(
            "Topic is too short.",
            user_message="Please enter a topic of at least 3 characters.",
        )

    return "topic", cleaned


def extract_readable_text_from_html(html: str, fallback_title: str = "Web Article") -> tuple[str, str]:
    """Extract a clean page title and readable body text from raw HTML."""
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "aside"]):
        tag.decompose()

    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    if not title:
        h1 = soup.find("h1")
        if h1:
            title = h1.get_text(" ", strip=True)
    title = re.sub(r"\s+", " ", title).strip() or fallback_title

    container = soup.find("article") or soup.find("main") or soup.body or soup
    paragraphs: list[str] = []
    for element in container.find_all(["h1", "h2", "h3", "p", "li"]):
        text = re.sub(r"\s+", " ", element.get_text(" ", strip=True)).strip()
        if len(text) >= 20 or element.name in {"h1", "h2", "h3"}:
            paragraphs.append(text)

    if not paragraphs:
        fallback_text = re.sub(r"\s+", " ", container.get_text(" ", strip=True)).strip()
        combined = fallback_text
    else:
        combined = "\n\n".join(paragraphs)

    combined = combined[:MAX_SOURCE_CHARS].strip()
    return title, combined


def ingest_source(
    raw_input: str,
    *,
    http_client: httpx.Client | None = None,
    url_timeout: float = DEFAULT_URL_TIMEOUT_SECONDS,
) -> SourceContext:
    """
    Step 1: Validate input and gather source text from a URL or frame a topic.
    """
    input_type, normalized_value = validate_user_input(raw_input)

    if input_type == "topic":
        logger.info("Step 1 [ingest_source]: Using topic input (%d chars)", len(normalized_value))
        return SourceContext(
            raw_input=normalized_value,
            input_type="topic",
            title=normalized_value,
            content=(
                f"Topic requested by user: {normalized_value}\n"
                "Synthesize accurate, practical, high-signal insights suitable for "
                "a detailed blog article, 5 X/Twitter posts, a LinkedIn post, and a Facebook post."
            ),
            source_url=None,
            word_count=len(normalized_value.split()),
        )

    logger.info("Step 1 [ingest_source]: Fetching URL %s", normalized_value)
    owns_client = http_client is None
    client = http_client or httpx.Client(
        timeout=url_timeout,
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    )

    try:
        response = client.get(normalized_value)
    except httpx.TimeoutException as exc:
        logger.warning("URL fetch timed out for %s: %s", normalized_value, exc)
        raise SourceFetchError(
            f"Timed out fetching {normalized_value}",
            user_message=f"Timed out while loading {normalized_value}. Please verify the URL or try again.",
        ) from exc
    except httpx.RequestError as exc:
        logger.warning("URL fetch network error for %s: %s", normalized_value, exc)
        raise SourceFetchError(
            f"Network error fetching {normalized_value}: {exc}",
            user_message=f"Could not reach {normalized_value}. Check your internet connection and the URL.",
        ) from exc
    finally:
        if owns_client:
            client.close()

    if response.status_code >= 400:
        logger.warning("URL returned HTTP %s for %s", response.status_code, normalized_value)
        raise SourceFetchError(
            f"HTTP {response.status_code} fetching {normalized_value}",
            user_message=f"The URL returned HTTP {response.status_code} and could not be read.",
        )

    content_type = response.headers.get("content-type", "").lower()
    raw_text = response.text or ""
    if "html" in content_type or "<html" in raw_text.lower() or "<body" in raw_text.lower():
        title, extracted = extract_readable_text_from_html(
            raw_text, fallback_title=normalized_value
        )
    else:
        title = normalized_value
        extracted = re.sub(r"\s+", " ", raw_text).strip()[:MAX_SOURCE_CHARS]

    if len(extracted) < 40:
        raise SourceFetchError(
            f"Insufficient readable text extracted from {normalized_value}",
            user_message="Could not extract enough readable article text from that URL. Try pasting the topic or another URL.",
        )

    word_count = len(extracted.split())
    logger.info(
        "Step 1 [ingest_source]: Extracted %d words from %s (title=%r)",
        word_count,
        normalized_value,
        title[:80],
    )
    return SourceContext(
        raw_input=normalized_value,
        input_type="url",
        title=title,
        content=extracted,
        source_url=normalized_value,
        word_count=word_count,
    )


def _extract_gemini_text(payload: dict[str, Any]) -> str:
    """Extract non-thought text parts from a Gemini generateContent JSON response."""
    candidates = payload.get("candidates") or []
    if not candidates:
        return ""
    content = candidates[0].get("content") or {}
    parts = content.get("parts") or []
    texts = [
        str(part.get("text", ""))
        for part in parts
        if part.get("text") and not part.get("thought")
    ]
    return "\n".join(texts).strip()


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, stripping optional Markdown fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object from model output.")
    return parsed


def call_gemini(
    prompt: str,
    api_key: str,
    *,
    system_instruction: str = "",
    models: Sequence[str] | None = None,
    temperature: float = 0.4,
    max_output_tokens: int = 2048,
    response_mime_type: str | None = None,
    http_client: httpx.Client | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_delay: float = DEFAULT_BASE_DELAY,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[str, str]:
    """
    Call Gemini generateContent REST API with header auth, retries, and model fallback.

    Returns (response_text, model_used).
    """
    if not api_key or not api_key.strip():
        raise LLMAuthError(
            "GEMINI_API_KEY is missing or unset.",
            user_message=(
                "GEMINI_API_KEY is not configured."
            ),
        )

    cleaned_prompt = prompt.strip()
    if not cleaned_prompt:
        raise PipelineValidationError("Prompt cannot be empty.")

    model_candidates = list(models) if models else resolve_models()
    generation_config: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_output_tokens,
    }
    if response_mime_type:
        generation_config["responseMimeType"] = response_mime_type

    payload: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": cleaned_prompt}]}],
        "generationConfig": generation_config,
    }
    if system_instruction.strip():
        payload["system_instruction"] = {
            "parts": [{"text": system_instruction.strip()}]
        }

    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=timeout_seconds)
    last_error = "Unknown Gemini API error"

    try:
        for model_name in model_candidates:
            endpoint = f"{GEMINI_API_BASE}/{model_name}:generateContent"
            for attempt in range(max_retries + 1):
                try:
                    response = client.post(
                        endpoint,
                        headers={"x-goog-api-key": api_key.strip()},
                        json=payload,
                    )
                except httpx.TimeoutException:
                    last_error = f"Request timed out ({model_name})"
                    logger.warning("%s on attempt %d/%d", last_error, attempt + 1, max_retries + 1)
                    if attempt < max_retries:
                        sleep_fn(base_delay * (2**attempt))
                        continue
                    break
                except httpx.RequestError as exc:
                    last_error = f"Network error ({model_name}): {exc}"
                    logger.warning("%s on attempt %d/%d", last_error, attempt + 1, max_retries + 1)
                    if attempt < max_retries:
                        sleep_fn(base_delay * (2**attempt))
                        continue
                    break

                if response.status_code in AUTH_STATUS_CODES:
                    logger.error("Gemini authentication rejected (HTTP %s)", response.status_code)
                    try:
                        details = response.json().get("error", {}).get("message")
                    except Exception:
                        details = (response.text or "").strip()
                    raise LLMAuthError(
                        f"Gemini API authentication failed (HTTP {response.status_code}).",
                        user_message=(
                            "Google Gemini rejected the request."
                            + (f" {details[:200]}" if details else "")
                            + " Check GEMINI_API_KEY and the API restrictions."
                        ),
                    )

                if response.status_code == 200:
                    try:
                        data = response.json()
                    except ValueError as exc:
                        last_error = f"Invalid JSON response ({model_name}): {exc}"
                        logger.warning(last_error)
                        break

                    text = _extract_gemini_text(data)
                    if text:
                        logger.info("Gemini call succeeded with model=%s", model_name)
                        return text, model_name

                    last_error = f"Gemini returned an empty response ({model_name})."
                    logger.warning(last_error)
                    break

                try:
                    err_detail = (
                        response.json().get("error", {}).get("message")
                        or response.text[:200]
                    )
                except Exception:
                    err_detail = (response.text or "")[:200]

                last_error = f"HTTP {response.status_code} ({model_name}): {err_detail}"
                logger.warning(
                    "Gemini non-200 status on attempt %d/%d: %s",
                    attempt + 1,
                    max_retries + 1,
                    last_error,
                )

                if response.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                    sleep_fn(base_delay * (2**attempt))
                    continue
                break
    finally:
        if owns_client:
            client.close()

    raise LLMServiceError(
        f"All Gemini attempts failed: {last_error}",
        user_message=(
            "The AI service is temporarily unavailable or rate-limited. "
            "Please wait a moment and try again."
        ),
    )


def extract_key_insights(
    source: SourceContext,
    api_key: str,
    *,
    audience: str = "Professionals and curious readers",
    tone: str = "clear, insightful, and practical",
    models: Sequence[str] | None = None,
    http_client: httpx.Client | None = None,
    base_delay: float = DEFAULT_BASE_DELAY,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[ContentInsights, str]:
    """
    Step 2: Distill the source material into structured thesis, key points, and hooks.
    """
    logger.info("Step 2 [extract_key_insights]: Analyzing source (%s)", source.input_type)
    system_instruction = (
        "You are an editorial strategist. Extract clear, accurate insights and return valid JSON only."
    )
    prompt = f"""Analyze the following source material and produce a structured editorial brief.

Source Type: {source.input_type}
Title/Topic: {source.title}
Target Audience: {audience}
Desired Tone: {tone}

Source Content:
{source.content}

Return a JSON object with exactly these keys:
- "core_thesis": string (1-2 crisp sentences summarizing the main takeaway)
- "target_audience": string (who benefits most from this piece)
- "key_points": array of 4 to 6 concise, factual bullet insights
- "hooks": array of 3 strong opening hooks suitable for social media
- "keywords": array of 4 to 6 topical keywords (no # symbols)"""

    raw_text, model_used = call_gemini(
        prompt,
        api_key,
        system_instruction=system_instruction,
        models=models,
        temperature=0.3,
        max_output_tokens=1024,
        response_mime_type="application/json",
        http_client=http_client,
        base_delay=base_delay,
        sleep_fn=sleep_fn,
    )

    try:
        data = _parse_json_object(raw_text)
    except (ValueError, json.JSONDecodeError) as exc:
        logger.warning("Step 2 JSON parse fallback triggered: %s", exc)
        return (
            ContentInsights(
                core_thesis=f"Key developments and practical takeaways on {source.title}.",
                target_audience=audience,
                key_points=[
                    line.strip("-* ").strip()
                    for line in raw_text.splitlines()
                    if line.strip()
                ][:5]
                or [f"Core overview of {source.title}"],
                hooks=[f"Why {source.title} matters right now."],
                keywords=[w for w in re.findall(r"[A-Za-z0-9]+", source.title)[:4]],
            ),
            model_used,
        )

    insights = ContentInsights(
        core_thesis=str(data.get("core_thesis") or "").strip()
        or f"Practical guide and analysis on {source.title}.",
        target_audience=str(data.get("target_audience") or "").strip() or audience,
        key_points=[
            str(item).strip()
            for item in (data.get("key_points") or [])
            if str(item).strip()
        ][:6]
        or [f"Understanding the fundamentals of {source.title}"],
        hooks=[
            str(item).strip()
            for item in (data.get("hooks") or [])
            if str(item).strip()
        ][:3]
        or [f"What most people miss about {source.title}."],
        keywords=[
            str(item).strip().lstrip("#")
            for item in (data.get("keywords") or [])
            if str(item).strip()
        ][:6],
    )
    return insights, model_used


def generate_blog_post(
    source: SourceContext,
    insights: ContentInsights,
    api_key: str,
    *,
    audience: str = "Professionals and curious readers",
    tone: str = "clear, insightful, and practical",
    models: Sequence[str] | None = None,
    http_client: httpx.Client | None = None,
    base_delay: float = DEFAULT_BASE_DELAY,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[str, str]:
    """
    Step 3: Draft a structured, publication-ready Markdown blog post.
    """
    logger.info("Step 3 [generate_blog_post]: Drafting blog post for %r", source.title[:80])
    system_instruction = (
        "You are an expert technical and editorial blog writer. Write engaging, "
        "well-structured Markdown articles without filler or meta-commentary."
    )
    key_points_md = "\n".join(f"- {point}" for point in insights.key_points)
    source_line = f"Reference URL: {source.source_url}\n" if source.source_url else ""

    prompt = f"""Write a comprehensive, well-structured blog post in Markdown based on the editorial brief below.

Title/Topic: {source.title}
{source_line}Core Thesis: {insights.core_thesis}
Target Audience: {audience}
Tone: {tone}

Key Insights to Cover:
{key_points_md}

Source Material Excerpt:
{source.content[:4000]}

Requirements:
1. Start with a compelling `# Title` heading.
2. Include an engaging introduction hook (2 short paragraphs).
3. Organize the body into 3-4 clear `## Subheadings` with concrete takeaways or examples.
4. End with a concise `## Key Takeaways` or `## Conclusion` section and a thoughtful closing question.
5. Target 550-850 words. Output ONLY the Markdown blog post."""

    blog_markdown, model_used = call_gemini(
        prompt,
        api_key,
        system_instruction=system_instruction,
        models=models,
        temperature=0.5,
        max_output_tokens=2048,
        http_client=http_client,
        base_delay=base_delay,
        sleep_fn=sleep_fn,
    )
    return blog_markdown.strip(), model_used


def _enforce_tweet_limit(text: str, max_chars: int = TWEET_MAX_CHARS) -> str:
    """Preserve multi-line tweet formatting and clamp to <= max_chars cleanly."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.split("\n")]
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    if len(cleaned) <= max_chars:
        return cleaned

    # Keep a trailing single hashtag intact when trimming an overlong formatted tweet.
    paragraphs = cleaned.split("\n\n")
    if len(paragraphs) >= 2 and re.fullmatch(r"#[A-Za-z0-9_]+", paragraphs[-1]):
        hashtag = paragraphs[-1]
        body = "\n\n".join(paragraphs[:-1])
        suffix = f"\n\n{hashtag}"
        body_budget = max_chars - len(suffix) - 3
        if body_budget >= 40:
            clipped = body[:body_budget]
            cut = max(clipped.rfind(" "), clipped.rfind("\n"))
            if cut > 0:
                clipped = clipped[:cut]
            clipped = clipped.rstrip(" ,;:-") or body[:body_budget]
            return f"{clipped}...{suffix}"

    truncated = cleaned[: max_chars - 3]
    cut = max(truncated.rfind(" "), truncated.rfind("\n"))
    if cut > 0:
        truncated = truncated[:cut]
    truncated = truncated.rstrip(" ,;:-")
    if not truncated:
        truncated = cleaned[: max_chars - 3]
    return f"{truncated}..."


def _normalize_tweets(
    raw_tweets: Sequence[Any],
    insights: ContentInsights,
    source_title: str,
) -> tuple[list[str], list[str]]:
    """Ensure exactly 5 tweets, each <= 280 characters, returning (tweets, warnings)."""
    warnings: list[str] = []
    normalized: list[str] = []

    for item in raw_tweets:
        text = str(item).strip()
        if not text:
            continue
        if len(text) > TWEET_MAX_CHARS:
            warnings.append("One or more generated tweets exceeded 280 characters and were trimmed.")
        normalized.append(_enforce_tweet_limit(text))
        if len(normalized) == REQUIRED_TWEET_COUNT:
            break

    if len(normalized) < REQUIRED_TWEET_COUNT:
        warnings.append(
            f"Model returned {len(normalized)} tweets; padded remaining slots from extracted insights."
        )
        fallback_pool = list(insights.hooks) + list(insights.key_points) + [insights.core_thesis]
        idx = 0
        while len(normalized) < REQUIRED_TWEET_COUNT:
            candidate = (
                fallback_pool[idx]
                if idx < len(fallback_pool)
                else f"Key takeaway on {source_title}: {insights.core_thesis}"
            )
            normalized.append(_enforce_tweet_limit(candidate))
            idx += 1

    # Deduplicate warning messages while preserving order
    unique_warnings = list(dict.fromkeys(warnings))
    return normalized[:REQUIRED_TWEET_COUNT], unique_warnings


def generate_social_assets(
    source: SourceContext,
    insights: ContentInsights,
    blog_post: str,
    api_key: str,
    *,
    audience: str = "Professionals and curious readers",
    tone: str = "clear, insightful, and practical",
    models: Sequence[str] | None = None,
    http_client: httpx.Client | None = None,
    base_delay: float = DEFAULT_BASE_DELAY,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[list[str], str, str, list[str], str]:
    """
    Step 4: Generate 5 tweets (<= 280 chars each), 1 LinkedIn post, and 1 Facebook post as structured JSON.

    Returns (tweets, linkedin_post, facebook_post, warnings, model_used).
    """
    logger.info("Step 4 [generate_social_assets]: Generating 5 tweets, 1 LinkedIn post, and 1 Facebook post")
    system_instruction = (
        "You are a senior social media strategist. Return valid JSON only, strictly "
        "respecting platform character limits and requested post formatting."
    )
    hooks_text = "\n".join(f"- {h}" for h in insights.hooks)
    keywords_text = ", ".join(insights.keywords) or source.title

    prompt = f"""Based on the blog post and editorial brief below, create a social distribution package.

Title/Topic: {source.title}
Core Thesis: {insights.core_thesis}
Target Audience: {audience}
Tone: {tone}
Suggested Hooks:
{hooks_text}
Keywords: {keywords_text}

Blog Post Draft:
{blog_post[:3500]}

Return a JSON object with exactly three keys:
1. "tweets": array of EXACTLY 5 completely standalone X/Twitter posts — NOT a thread.
   - These will be posted separately on a timeline about 30 minutes apart (0m, +30m, +60m, +90m, +120m).
   - CRITICAL: Every tweet MUST make complete sense on its own with zero context from the other four. Do NOT number them ("1/5", "Part 2"), do NOT reference previous/next tweets ("earlier", "next up", "as I said", "in the last post"), and vary the opening phrasing and hashtag angle across the 5 posts so they feel fresh when spaced out.
   - Each post MUST be 240 to 280 characters long (including line breaks and spaces) — aiming for roughly 265-278 characters — and strictly NEVER exceed 280 characters.
   - Every single tweet MUST follow this exact multi-line structure (use \\n\\n between every line/block):
     1) A short incomplete opening line (2-4 words) setting up the list
     2) 4 short parallel bullet lines, each starting with "- " (separated by blank lines)
     3) One punchy contrast, consequence, or reality-check sentence (1 short sentence)
     4) One sharp closing reflection or takeaway sentence (1 short sentence)
     5) One single relevant hashtag at the bottom (no extra hashtags)
   - Format reference (match this exact spacing, rhythm, and ~278-char length — adapt ALL wording to the topic; do NOT copy the reference topic or hashtag):
When you start

- focusing on your mission

- budgeting your income

- limiting your expenses

- discovering your purpose

You will be called stingy, selfish, broke, broken & an Amerix cult follower.

When people praise you for being a "nice person," pause and reflect.

#ManDay
   - Make each of the 5 tweets cover a distinct, self-contained angle from the brief/blog post (e.g., mindset shift, core strategy, common trap, practical habit, bold takeaway) with its own distinct opening line.
   - Keep the bullet lines crisp (2-5 words each) so the full formatted tweet lands naturally between 240 and 280 characters with all blank lines and the trailing hashtag intact.
2. "linkedin_post": a single high-engagement LinkedIn post (150-250 words) with:
   - A punchy 1-2 line opening hook
   - Short scannable paragraphs or bullet points
   - A clear discussion question at the end
   - 3-5 relevant hashtags at the bottom
3. "facebook_post": a single warm, conversational Facebook post (100-200 words) with:
   - A relatable 1-2 line opening hook that speaks directly to everyday readers
   - Short, friendly, easy-to-read paragraphs (avoid overly corporate jargon)
   - A brief practical takeaway or 2-3 simple action lines
   - A friendly question or call to action encouraging comments and shares
   - 2-3 relevant hashtags at the bottom"""

    raw_text, model_used = call_gemini(
        prompt,
        api_key,
        system_instruction=system_instruction,
        models=models,
        temperature=0.55,
        max_output_tokens=2200,
        response_mime_type="application/json",
        http_client=http_client,
        base_delay=base_delay,
        sleep_fn=sleep_fn,
    )

    warnings: list[str] = []
    try:
        data = _parse_json_object(raw_text)
        raw_tweets = data.get("tweets") if isinstance(data.get("tweets"), list) else []
        linkedin_post = str(data.get("linkedin_post") or "").strip()
        facebook_post = str(data.get("facebook_post") or "").strip()
    except (ValueError, json.JSONDecodeError) as exc:
        logger.warning("Step 4 JSON parse fallback triggered: %s", exc)
        raw_tweets = []
        linkedin_post = ""
        facebook_post = ""
        warnings.append("Social assets JSON response was malformed; applied structured fallback.")

    tweets, norm_warnings = _normalize_tweets(raw_tweets, insights, source.title)
    warnings.extend(norm_warnings)

    if not linkedin_post:
        warnings.append("Generated a fallback LinkedIn post from the extracted insights.")
        bullets = "\n".join(f"- {pt}" for pt in insights.key_points[:4])
        hashtags = " ".join(f"#{kw.replace(' ', '')}" for kw in insights.keywords[:4]) or "#ContentStrategy #AI"
        linkedin_post = (
            f"{insights.hooks[0] if insights.hooks else source.title}\n\n"
            f"{insights.core_thesis}\n\n"
            f"Key takeaways:\n{bullets}\n\n"
            f"What has been your experience with {source.title}?\n\n{hashtags}"
        )

    if not facebook_post:
        warnings.append("Generated a fallback Facebook post from the extracted insights.")
        points = "\n".join(f"- {pt}" for pt in insights.key_points[:3])
        fb_hashtags = " ".join(f"#{kw.replace(' ', '')}" for kw in insights.keywords[:3]) or "#Tips #Growth"
        facebook_post = (
            f"{insights.hooks[0] if insights.hooks else source.title}\n\n"
            f"{insights.core_thesis}\n\n"
            f"Here are a few simple takeaways:\n{points}\n\n"
            f"Have you tried this before? Share your thoughts in the comments or tag someone who needs to see this!\n\n{fb_hashtags}"
        )

    return tweets, linkedin_post, facebook_post, list(dict.fromkeys(warnings)), model_used


def run_content_pipeline(
    raw_input: str,
    *,
    api_key: str | None = None,
    audience: str = "Professionals and curious readers",
    tone: str = "clear, insightful, and practical",
    models: Sequence[str] | None = None,
    http_client: httpx.Client | None = None,
    base_delay: float = DEFAULT_BASE_DELAY,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> ContentPackage:
    """
    Execute the complete 4-step Content Pipeline:
      1. Ingest topic or fetch & clean URL content
      2. Extract structured key insights
      3. Generate Markdown blog post
      4. Generate 5 tweets (<= 280 chars) + 1 LinkedIn post + 1 Facebook post
    """
    cleaned_audience = (audience or "").strip() or "Professionals and curious readers"
    cleaned_tone = (tone or "").strip() or "clear, insightful, and practical"

    # Step 1: Ingest source (always runs real validation & URL fetch if URL)
    source = ingest_source(raw_input, http_client=http_client)

    resolved_key = api_key if api_key is not None else load_api_key()

    # Step 2: Key insights
    insights, model_step2 = extract_key_insights(
        source,
        resolved_key,
        audience=cleaned_audience,
        tone=cleaned_tone,
        models=models,
        http_client=http_client,
        base_delay=base_delay,
        sleep_fn=sleep_fn,
    )

    # Step 3: Blog post
    blog_post, model_step3 = generate_blog_post(
        source,
        insights,
        resolved_key,
        audience=cleaned_audience,
        tone=cleaned_tone,
        models=models,
        http_client=http_client,
        base_delay=base_delay,
        sleep_fn=sleep_fn,
    )

    # Step 4: 5 tweets + 1 LinkedIn post + 1 Facebook post
    tweets, linkedin_post, facebook_post, warnings, model_step4 = generate_social_assets(
        source,
        insights,
        blog_post,
        resolved_key,
        audience=cleaned_audience,
        tone=cleaned_tone,
        models=models,
        http_client=http_client,
        base_delay=base_delay,
        sleep_fn=sleep_fn,
    )

    models_used = list(dict.fromkeys([model_step2, model_step3, model_step4]))
    logger.info(
        "Pipeline completed for %r (type=%s, models=%s)",
        source.title[:80],
        source.input_type,
        models_used,
    )

    return ContentPackage(
        input_value=source.raw_input,
        input_type=source.input_type,
        source_title=source.title,
        tone=cleaned_tone,
        audience=cleaned_audience,
        insights=insights,
        blog_post=blog_post,
        tweets=tweets,
        linkedin_post=linkedin_post,
        facebook_post=facebook_post,
        models_used=models_used,
        warnings=warnings,
    )

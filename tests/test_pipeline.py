"""
Automated Test Suite for the AI Content Pipeline
------------------------------------------------
Covers:
  1. Input validation & classification
  2. URL ingestion & HTML cleaning
  3. Full pipeline execution with mocked Gemini responses
  4. Retry/model fallback and authentication errors
  5. Tweet normalization
  6. Flask web & API routes
  7. File logging
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as flask_app_module
import pipeline


class _FakeResponse:
    """Lightweight mock HTTP response compatible with httpx.Response usage."""

    def __init__(
        self,
        status_code: int,
        *,
        json_data: object = None,
        text: str = "",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._json_data = json_data
        self.text = text or (json.dumps(json_data) if json_data is not None else "")
        self.headers = headers or {}

    def json(self) -> object:
        if isinstance(self._json_data, Exception):
            raise self._json_data
        return self._json_data


def _gemini_payload(text: str) -> dict:
    return {"candidates": [{"content": {"parts": [{"text": text}]}}]}


class ContentPipelineUnitTests(unittest.TestCase):
    """Unit tests for input validation, URL scraping, retries, and workflow steps."""

    def test_01_input_validation_and_ssrf_protection(self):
        kind, val = pipeline.validate_user_input("AI agents in supply chain logistics")
        self.assertEqual(kind, "topic")
        self.assertEqual(val, "AI agents in supply chain logistics")

        kind_url, val_url = pipeline.validate_user_input("https://example.com/articles/ai")
        self.assertEqual(kind_url, "url")
        self.assertEqual(val_url, "https://example.com/articles/ai")

        for invalid in ("", "   ", "ab"):
            with self.assertRaises(pipeline.PipelineValidationError):
                pipeline.validate_user_input(invalid)

        for unsafe_url in (
            "ftp://example.com/file.txt",
            "http://localhost:8000/secret",
            "http://127.0.0.1/admin",
            "http://192.168.1.10/internal",
        ):
            with self.assertRaises(pipeline.PipelineValidationError):
                pipeline.validate_user_input(unsafe_url)

    def test_02_url_ingestion_extracts_article_and_handles_http_errors(self):
        sample_html = """
        <html>
          <head><title>Solar Microgrids in Kenya</title></head>
          <body>
            <nav>Home | About | Login</nav>
            <script>console.log("ignore me");</script>
            <article>
              <h1>Solar Microgrids in Kenya</h1>
              <p>Community solar microgrids are lowering energy costs for rural clinics and small shops across East Africa.</p>
              <p>Pay-as-you-go smart meters improve collection reliability and attract local infrastructure investment.</p>
            </article>
            <footer>Copyright 2026</footer>
          </body>
        </html>
        """
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.get.return_value = _FakeResponse(
            200,
            text=sample_html,
            headers={"content-type": "text/html; charset=utf-8"},
        )

        source = pipeline.ingest_source("https://example.org/solar", http_client=mock_client)
        self.assertEqual(source.input_type, "url")
        self.assertEqual(source.title, "Solar Microgrids in Kenya")
        self.assertIn("Pay-as-you-go smart meters", source.content)
        self.assertNotIn("console.log", source.content)
        self.assertNotIn("Home | About", source.content)

        # HTTP 404 should raise SourceFetchError
        mock_client.get.return_value = _FakeResponse(404, text="Not Found")
        with self.assertRaises(pipeline.SourceFetchError):
            pipeline.ingest_source("https://example.org/missing", http_client=mock_client)

    def test_03_multi_step_pipeline_produces_complete_content_package(self):
        step2_json = json.dumps(
            {
                "core_thesis": "Structured AI workflows turn one research input into multi-channel assets.",
                "target_audience": "Content teams and founders",
                "key_points": [
                    "Start with clean source ingestion.",
                    "Extract a single thesis before drafting.",
                    "Adapt tone and length per channel.",
                    "Validate output structure automatically.",
                ],
                "hooks": [
                    "Stop copy-pasting blog paragraphs onto LinkedIn.",
                    "One source input, seven tailored content assets.",
                ],
                "keywords": ["AIWorkflows", "ContentMarketing", "Automation"],
            }
        )
        step3_blog = (
            "# How to Build a Multi-Step AI Content Pipeline\n\n"
            "Teams waste hours rewriting the same core ideas across platforms.\n\n"
            "## Key Takeaways\n\n- Validate inputs\n- Extract thesis\n- Format per channel\n"
        )
        step4_social = json.dumps(
            {
                "tweets": [
                    "1/5 Stop copy-pasting blog intros onto X. A 4-step content pipeline solves this.",
                    "2/5 Step 1: Ingest clean source text from a topic or URL.",
                    "3/5 Step 2: Extract 1 core thesis before writing a single paragraph.",
                    "4/5 Step 3 & 4: Draft the long-form post first, then tailor 5 tweets + 1 LinkedIn post.",
                    "5/5 Clean structure beats raw prompt length every time. What tool is in your stack?",
                ],
                "linkedin_post": (
                    "Most teams treat AI content creation like a one-shot prompt.\n\n"
                    "Splitting the workflow into ingestion, insight extraction, drafting, and channel "
                    "adaptation produces far sharper results.\n\n"
                    "How are you structuring your content workflows?\n\n"
                    "#AIWorkflows #ContentStrategy #Automation"
                ),
                "facebook_post": (
                    "Tired of rewriting the same post for every platform?\n\n"
                    "Breaking your workflow into clear steps makes publishing much faster and keeps "
                    "your message consistent everywhere.\n\n"
                    "Which platform takes you the most time to write for? Tell us below!\n\n"
                    "#ContentCreation #MarketingTips"
                ),
            }
        )

        mock_client = MagicMock(spec=httpx.Client)
        mock_client.post.side_effect = [
            _FakeResponse(200, json_data=_gemini_payload(step2_json)),
            _FakeResponse(200, json_data=_gemini_payload(step3_blog)),
            _FakeResponse(200, json_data=_gemini_payload(step4_social)),
        ]

        package = pipeline.run_content_pipeline(
            "Building reliable AI content workflows",
            api_key="test-secret-key",
            http_client=mock_client,
            sleep_fn=lambda _: None,
        )

        self.assertEqual(package.input_type, "topic")
        self.assertIn("# How to Build a Multi-Step AI Content Pipeline", package.blog_post)
        self.assertEqual(len(package.tweets), 5)
        for tweet in package.tweets:
            self.assertLessEqual(len(tweet), 280)
        self.assertIn("#AIWorkflows", package.linkedin_post)
        self.assertIn("#ContentCreation", package.facebook_post)

        # Verify API key is passed in header, never in URL
        for call in mock_client.post.call_args_list:
            self.assertNotIn("test-secret-key", call.args[0])
            self.assertEqual(call.kwargs["headers"]["x-goog-api-key"], "test-secret-key")

    def test_04_retry_model_fallback_and_auth_fail_fast(self):
        mock_client = MagicMock(spec=httpx.Client)
        # First model hits 429 twice -> falls back to second model which succeeds
        mock_client.post.side_effect = [
            _FakeResponse(429, json_data={"error": {"message": "Rate limited"}}),
            _FakeResponse(503, json_data={"error": {"message": "Overloaded"}}),
            _FakeResponse(200, json_data=_gemini_payload("Fallback succeeded")),
        ]

        text, model_used = pipeline.call_gemini(
            "Summarize this",
            "valid-key",
            models=["model-a", "model-b"],
            max_retries=1,
            base_delay=0.0,
            http_client=mock_client,
            sleep_fn=lambda _: None,
        )
        self.assertEqual(text, "Fallback succeeded")
        self.assertEqual(model_used, "model-b")

        # 401 must fail immediately without retrying across models
        mock_auth_client = MagicMock(spec=httpx.Client)
        mock_auth_client.post.return_value = _FakeResponse(401, text="Unauthorized")
        with self.assertRaises(pipeline.LLMAuthError):
            pipeline.call_gemini(
                "Summarize this",
                "bad-key",
                models=["model-a", "model-b"],
                max_retries=2,
                http_client=mock_auth_client,
                sleep_fn=lambda _: None,
            )
        self.assertEqual(mock_auth_client.post.call_count, 1)

    def test_05_tweet_normalization_enforces_count_and_280_limit(self):
        insights = pipeline.ContentInsights(
            core_thesis="Short thesis for fallback padding.",
            target_audience="Developers",
            key_points=["Point one", "Point two", "Point three"],
            hooks=["Hook one"],
        )
        overlong = "Word " * 80  # 400 chars
        tweets, warnings = pipeline._normalize_tweets([overlong, "Short tweet"], insights, "Topic")
        self.assertEqual(len(tweets), 5)
        for t in tweets:
            self.assertLessEqual(len(t), 280)
        self.assertGreaterEqual(len(warnings), 1)

        # Multi-line formatted tweets preserve blank lines, bullets, and trailing hashtag
        formatted = (
            "When you start\n\n"
            "- focusing on your mission\n\n"
            "- budgeting your income\n\n"
            "- limiting your expenses\n\n"
            "- discovering your purpose\n\n"
            "You will be called stingy, selfish, broke, broken & an Amerix cult follower.\n\n"
            'When people praise you for being a "nice person," pause and reflect.\n\n'
            "#ManDay"
        )
        self.assertEqual(pipeline._enforce_tweet_limit(formatted), formatted)
        self.assertLessEqual(len(pipeline._enforce_tweet_limit(formatted)), 280)

        # Overlong formatted tweet trims body while keeping line breaks and trailing hashtag
        overlong_formatted = (
            "When you start\n\n"
            "- building reliable systems every single day\n\n"
            "- automating repetitive workflows across teams\n\n"
            "- measuring outputs with clear metrics\n\n"
            "- cutting noise from every meeting\n\n"
            "People who love busywork will resist the shift until the results become impossible to ignore.\n\n"
            "Protect your focus before chasing speed.\n\n"
            "#Focus"
        )
        clamped = pipeline._enforce_tweet_limit(overlong_formatted)
        self.assertLessEqual(len(clamped), 280)
        self.assertIn("\n\n- ", clamped)
        self.assertTrue(clamped.endswith("\n\n#Focus"))


class FlaskAppIntegrationTests(unittest.TestCase):
    """Integration tests for Flask routes, API error handling, and logging."""

    def setUp(self):
        flask_app_module.app.config["TESTING"] = True
        self.client = flask_app_module.app.test_client()

    def test_06_routes_and_api_generate(self):
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        home_html = home.get_data(as_text=True)
        self.assertIn("Content Pipeline", home_html)
        self.assertIn("Generate Content Package", home_html)

        health = self.client.get("/healthz")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.get_json()["status"], "ok")

        # Invalid empty input -> HTTP 400
        bad_resp = self.client.post("/api/generate", json={"input": "   "})
        self.assertEqual(bad_resp.status_code, 400)
        self.assertFalse(bad_resp.get_json()["success"])

        with patch.object(pipeline, "load_api_key", return_value=""):
            missing_key_resp = self.client.post(
                "/api/generate",
                json={"input": "Edge AI for agricultural sensors"},
            )
        self.assertEqual(missing_key_resp.status_code, 401)
        self.assertFalse(missing_key_resp.get_json()["success"])

    def test_07_runtime_log_file_is_created_and_populated(self):
        log_path = PROJECT_ROOT / "logs" / "app.log"
        with patch.object(pipeline, "load_api_key", return_value=""):
            self.client.post(
                "/api/generate",
                json={"input": "Logging check topic"},
            )
        self.assertTrue(log_path.is_file(), f"Expected log file at {log_path}")
        content = log_path.read_text(encoding="utf-8")
        self.assertIn("Validation error", content)


if __name__ == "__main__":
    unittest.main(verbosity=2)

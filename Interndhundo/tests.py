import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

from django.contrib.auth.models import User
from django.test import TestCase
from django.urls import reverse

from .ml_model.matcher import (
    RankedInternship,
    RecommendationResponse,
    recommend_internships,
)
from .models import Application


class SmokeTests(TestCase):
    def test_public_pages_render(self):
        for url_name in ("index", "login", "register"):
            response = self.client.get(reverse(url_name))
            self.assertEqual(response.status_code, 200)

    def test_protected_pages_require_login(self):
        for url_name in ("dashboard", "application"):
            response = self.client.get(reverse(url_name))
            self.assertEqual(response.status_code, 302)
            self.assertIn(reverse("login"), response.url)

    def test_application_model_str(self):
        user = User.objects.create_user(username="alice", password="secret-password-123")
        app = Application.objects.create(
            user=user,
            full_name="Alice Example",
            email="alice@example.com",
        )
        self.assertIn("Alice Example", str(app))
        self.assertIn("alice", str(app))


class GenAIMatcherTests(TestCase):
    def _sample_application(self):
        return SimpleNamespace(
            degree="B.Tech Computer Science",
            interested_roles="Backend Developer, Cloud Engineer",
            skills="Python, Django, AWS, Docker, SQL",
            experience="Built REST APIs with Django and deployed on AWS",
            achievements="Winner at SIH Hackathon",
            preference="Remote",
            city="Bengaluru",
        )

    @patch.dict("os.environ", {"GEMINI_API_KEY": ""}, clear=False)
    def test_fallback_pipeline_without_api_key(self):
        results = recommend_internships(self._sample_application(), top_n=3)
        self.assertIsNotNone(results)
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0]["pipeline_mode"], "tfidf_fallback")
        self.assertIn("title", results[0])
        self.assertIn("match_reason", results[0])

    @patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}, clear=False)
    def test_langchain_pipeline_reranks_candidates(self):
        with patch.dict("os.environ", {"GEMINI_API_KEY": ""}, clear=False):
            fallback = recommend_internships(self._sample_application(), top_n=5)
        chosen = fallback[:2]

        expected_response = RecommendationResponse(
            recommendations=[
                RankedInternship(
                    internship_id=chosen[1]["internship_id"],
                    match_score=0.94,
                    match_reason="Strong alignment with Python, SQL, and backend API experience.",
                    skill_gaps=["Kubernetes"],
                ),
                RankedInternship(
                    internship_id=chosen[0]["internship_id"],
                    match_score=0.87,
                    match_reason="Matches your cloud engineering interest and AWS background.",
                    skill_gaps=["Terraform"],
                ),
            ]
        )

        mock_chain = MagicMock()
        mock_chain.invoke.return_value = expected_response

        mock_prompt = MagicMock()
        mock_prompt.__or__.return_value = mock_chain

        mock_prompt_cls = MagicMock()
        mock_prompt_cls.from_messages.return_value = mock_prompt

        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value = MagicMock()
        mock_llm_cls = MagicMock(return_value=mock_llm)

        fake_lc_core = ModuleType("langchain_core")
        fake_lc_prompts = ModuleType("langchain_core.prompts")
        fake_lc_prompts.ChatPromptTemplate = mock_prompt_cls
        fake_lc_google = ModuleType("langchain_google_genai")
        fake_lc_google.ChatGoogleGenerativeAI = mock_llm_cls

        with patch.dict(
            sys.modules,
            {
                "langchain_core": fake_lc_core,
                "langchain_core.prompts": fake_lc_prompts,
                "langchain_google_genai": fake_lc_google,
            },
        ):
            results = recommend_internships(self._sample_application(), top_n=2)

        self.assertIsNotNone(results)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["pipeline_mode"], "genai")
        self.assertEqual(results[0]["internship_id"], chosen[1]["internship_id"])
        self.assertEqual(results[0]["match_score_pct"], 94)
        self.assertEqual(results[0]["skill_gaps"], ["Kubernetes"])
        mock_llm_cls.assert_called_once()
        mock_llm.with_structured_output.assert_called_once_with(RecommendationResponse)
        mock_chain.invoke.assert_called_once()

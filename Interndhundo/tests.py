import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.management import call_command
from django.test import TestCase, override_settings
from django.urls import reverse

from .clerk_auth import get_clerk_frontend_api, sync_django_user

from .ml_model.matcher import (
    RankedInternship,
    RecommendationResponse,
    invalidate_catalog_cache,
    recommend_internships,
)
from .ml_model.rate_limiter import GeminiRateLimiter
from .ml_model.resume_parser import ParsedResume, RateLimitExceededError
from .models import Application, Internship, InternshipTracker, Recommendation


class SmokeTests(TestCase):
    def test_public_pages_render(self):
        for url_name in ("index", "login", "register"):
            response = self.client.get(reverse(url_name))
            self.assertEqual(response.status_code, 200)

        health_resp = self.client.get(reverse("health"))
        self.assertEqual(health_resp.status_code, 200)
        self.assertEqual(health_resp.json(), {"status": "ok"})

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

        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "langchain_core.prompts.ChatPromptTemplate", mock_prompt_cls
        ), patch(
            "langchain_google_genai.ChatGoogleGenerativeAI", mock_llm_cls
        ):
            limiter = GeminiRateLimiter(
                rpm_limit=10, rpd_limit=50, user_rpd_limit=10,
                state_file=Path(tmpdir) / "rl.json",
            )
            results = recommend_internships(
                self._sample_application(), top_n=2, user_id=42, rate_limiter=limiter
            )

        self.assertIsNotNone(results)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["pipeline_mode"], "genai")
        self.assertEqual(results[0]["internship_id"], chosen[1]["internship_id"])
        self.assertEqual(results[0]["match_score_pct"], 94)
        self.assertEqual(results[0]["skill_gaps"], ["Kubernetes"])
        mock_llm_cls.assert_called_once()
        mock_llm.with_structured_output.assert_called_once_with(RecommendationResponse)
        mock_chain.invoke.assert_called_once()


class RateLimiterTests(TestCase):
    def test_rpm_limit_blocks_excess_calls(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            limiter = GeminiRateLimiter(
                rpm_limit=2, rpd_limit=100, user_rpd_limit=100,
                state_file=Path(tmpdir) / "rl.json",
            )
            self.assertEqual(limiter.acquire(user_id=1), (True, ""))
            self.assertEqual(limiter.acquire(user_id=1), (True, ""))
            allowed, reason = limiter.acquire(user_id=1)
            self.assertFalse(allowed)
            self.assertIn("Per-minute", reason)

    def test_daily_global_and_per_user_limits_persist(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "rl.json"
            limiter = GeminiRateLimiter(
                rpm_limit=100, rpd_limit=3, user_rpd_limit=2,
                state_file=state_path,
            )
            self.assertTrue(limiter.acquire(user_id=10)[0])
            self.assertTrue(limiter.acquire(user_id=10)[0])
            # User 10 hits per-user daily limit (2)
            allowed, reason = limiter.acquire(user_id=10)
            self.assertFalse(allowed)
            self.assertIn("per-user", reason)

            # New limiter instance reading same state file sees global_count == 2
            limiter2 = GeminiRateLimiter(
                rpm_limit=100, rpd_limit=3, user_rpd_limit=2,
                state_file=state_path,
            )
            self.assertTrue(limiter2.acquire(user_id=20)[0])
            # Global daily limit (3) reached
            allowed, reason = limiter2.acquire(user_id=20)
            self.assertFalse(allowed)
            self.assertIn("Daily global", reason)

    @patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}, clear=False)
    def test_matcher_skips_gemini_when_rate_limited(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            limiter = GeminiRateLimiter(
                rpm_limit=1, rpd_limit=1, user_rpd_limit=1,
                state_file=Path(tmpdir) / "rl.json",
            )
            limiter.acquire(user_id=99)  # Exhaust quota

            app = SimpleNamespace(
                degree="B.Tech",
                interested_roles="Backend Developer",
                skills="Python, Django",
                experience="API dev",
                achievements="",
                preference="Remote",
                city="Delhi",
            )
            with patch("langchain_google_genai.ChatGoogleGenerativeAI") as mock_llm:
                results = recommend_internships(
                    app, top_n=3, user_id=99, rate_limiter=limiter
                )
                mock_llm.assert_not_called()

            self.assertIsNotNone(results)
            self.assertEqual(len(results), 3)
            self.assertEqual(results[0]["pipeline_mode"], "rate_limited")


class ApplicationSubmissionAndPersistenceTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(
            username="bob", password="strong-password-123"
        )
        self.client.force_login(self.user)

    @patch.dict("os.environ", {"GEMINI_API_KEY": ""}, clear=False)
    def test_submit_with_empty_dob_normalizes_linkedin_and_persists_recommendations(self):
        response = self.client.post(
            reverse("submit_application"),
            data={
                "fullName": "Bob Builder",
                "email": "bob@example.com",
                "dob": "",
                "linkedin": "linkedin.com/in/bobbuilder",
                "skills": "Python, Django, SQL",
                "interestedRoles": "Backend Developer",
                "experience": "Built Django APIs",
            },
        )
        self.assertRedirects(response, reverse("dashboard"))

        app = Application.objects.get(user=self.user)
        self.assertIsNone(app.dob)
        self.assertEqual(app.linkedin, "https://linkedin.com/in/bobbuilder")
        self.assertGreater(Recommendation.objects.filter(application=app).count(), 0)

        # Dashboard should still show persisted recommendations across multiple refreshes
        first_load = self.client.get(reverse("dashboard"))
        second_load = self.client.get(reverse("dashboard"))
        self.assertEqual(first_load.status_code, 200)
        self.assertEqual(second_load.status_code, 200)
        self.assertTrue(len(second_load.context["recommendations"]) > 0)

    def test_submit_invalid_payload_returns_400_without_saving(self):
        response = self.client.post(
            reverse("submit_application"),
            data={
                "fullName": "",
                "email": "not-an-email",
                "dob": "2099-01-01",
            },
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(Application.objects.filter(user=self.user).count(), 0)

    @patch.dict("os.environ", {"GEMINI_API_KEY": ""}, clear=False)
    def test_application_prefills_updates_and_regenerates(self):
        # Initial submission
        self.client.post(
            reverse("submit_application"),
            data={
                "fullName": "Bob Builder",
                "email": "bob@example.com",
                "skills": "Python, Django",
                "interestedRoles": "Backend Developer",
            },
        )
        # GET application page should pre-fill existing profile
        prefill_resp = self.client.get(reverse("application"))
        self.assertEqual(prefill_resp.status_code, 200)
        self.assertContains(prefill_resp, "Bob Builder")
        self.assertContains(prefill_resp, "Python, Django")

        # Re-submitting updates the same Application instead of creating a duplicate
        self.client.post(
            reverse("submit_application"),
            data={
                "fullName": "Bob Builder Updated",
                "email": "bob@example.com",
                "skills": "Python, FastAPI, PostgreSQL",
                "interestedRoles": "Backend Engineer",
            },
        )
        self.assertEqual(Application.objects.filter(user=self.user).count(), 1)
        app = Application.objects.get(user=self.user)
        self.assertEqual(app.full_name, "Bob Builder Updated")

        # Regenerate AI Matches endpoint refreshes recommendations
        regen_resp = self.client.post(reverse("regenerate_recommendations"))
        self.assertRedirects(regen_resp, reverse("dashboard"))
        self.assertGreater(Recommendation.objects.filter(application=app).count(), 0)


class AuthValidationTests(TestCase):
    def test_register_rejects_weak_password_and_accepts_valid(self):
        bad_resp = self.client.post(
            reverse("register"),
            data={
                "username": "charlie",
                "email": "charlie@example.com",
                "password": "123",
                "confirmPassword": "123",
            },
        )
        self.assertEqual(bad_resp.status_code, 400)
        self.assertFalse(User.objects.filter(username="charlie").exists())

        good_resp = self.client.post(
            reverse("register"),
            data={
                "username": "charlie",
                "email": "charlie@example.com",
                "password": "StrongPassword!2026",
                "confirmPassword": "StrongPassword!2026",
            },
        )
        self.assertRedirects(good_resp, reverse("login"))
        self.assertTrue(User.objects.filter(username="charlie").exists())

    def test_login_rejects_empty_and_invalid_credentials(self):
        empty_resp = self.client.post(
            reverse("login"), data={"username": "", "password": ""}
        )
        self.assertEqual(empty_resp.status_code, 400)

        bad_resp = self.client.post(
            reverse("login"), data={"username": "nobody", "password": "wrong"}
        )
        self.assertEqual(bad_resp.status_code, 401)

    def test_clean_routes_legacy_redirects_and_auth_aware_ctas(self):
        # Legacy Pages/*.html routes redirect to clean routes
        legacy_resp = self.client.get("/Pages/login.html")
        self.assertRedirects(legacy_resp, reverse("login"))

        # Password reset page renders
        reset_resp = self.client.get(reverse("password_reset"))
        self.assertEqual(reset_resp.status_code, 200)

        # Guest sees login target on index; authenticated user sees dashboard target
        guest_index = self.client.get(reverse("index"))
        self.assertContains(guest_index, f'auth: "{reverse("login")}"')

        user = User.objects.create_user(username="dana", password="StrongPassword!2026")
        self.client.force_login(user)
        auth_index = self.client.get(reverse("index"))
        self.assertContains(auth_index, f'auth: "{reverse("dashboard")}"')


class InternshipCatalogAndFilteringTests(TestCase):
    def tearDown(self):
        invalidate_catalog_cache()

    def test_seed_internships_command_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            feed_path = Path(tmpdir) / "feed.json"
            feed_path.write_text(
                json.dumps(
                    [
                        {
                            "external_id": 5001,
                            "title": "Backend Intern",
                            "company": "Acme Corp",
                            "location": "Bengaluru",
                            "is_remote": False,
                            "stipend": "INR 25,000/mo",
                            "required_skills": "Python Django PostgreSQL",
                            "description": "Build scalable REST APIs.",
                            "apply_url": "https://example.com/apply/5001",
                        },
                        {
                            "external_id": 5002,
                            "title": "Remote ML Intern",
                            "company": "CloudAI",
                            "location": "Remote",
                            "is_remote": True,
                            "stipend": "INR 30,000/mo",
                            "required_skills": "Python PyTorch NLP",
                            "description": "Work on LLM pipelines.",
                            "apply_url": "https://example.com/apply/5002",
                        },
                    ]
                ),
                encoding="utf-8",
            )
            call_command("seed_internships", file=str(feed_path), source="test_feed")
            call_command("seed_internships", file=str(feed_path), source="test_feed")

            self.assertEqual(Internship.objects.count(), 2)
            backend = Internship.objects.get(external_id=5001)
            self.assertEqual(backend.company, "Acme Corp")
            self.assertFalse(backend.is_remote)

    @patch.dict("os.environ", {"GEMINI_API_KEY": ""}, clear=False)
    def test_db_catalog_filters_by_remote_and_city_preference(self):
        Internship.objects.create(
            external_id=6001,
            title="Python Intern",
            company="LocalCo",
            location="Mumbai",
            is_remote=False,
            stipend="INR 20,000/mo",
            required_skills="Python Django",
            description="On-site backend role.",
            apply_url="https://example.com/6001",
        )
        Internship.objects.create(
            external_id=6002,
            title="Python Intern",
            company="RemoteCo",
            location="Remote",
            is_remote=True,
            stipend="INR 22,000/mo",
            required_skills="Python FastAPI",
            description="Remote backend role.",
            apply_url="https://example.com/6002",
        )
        invalidate_catalog_cache()

        remote_app = SimpleNamespace(
            degree="B.Tech",
            interested_roles="Backend",
            skills="Python",
            experience="",
            achievements="",
            preference="remote",
            city="",
        )
        remote_results = recommend_internships(remote_app, top_n=2)
        self.assertEqual(len(remote_results), 1)
        self.assertEqual(remote_results[0]["company"], "RemoteCo")
        self.assertEqual(remote_results[0]["apply_url"], "https://example.com/6002")

        offline_app = SimpleNamespace(
            degree="B.Tech",
            interested_roles="Backend",
            skills="Python",
            experience="",
            achievements="",
            preference="offline",
            city="Mumbai",
        )
        offline_results = recommend_internships(offline_app, top_n=2)
        self.assertEqual(len(offline_results), 1)
        self.assertEqual(offline_results[0]["company"], "LocalCo")


class BrowseAndTrackerTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(
            username="eve", password="StrongPassword!2026"
        )
        self.client.force_login(self.user)
        Internship.objects.create(
            external_id=7001,
            title="Cloud Engineering Intern",
            company="SkyScale",
            location="Remote",
            is_remote=True,
            stipend="INR 25,000/mo",
            required_skills="AWS Terraform Docker",
            description="Manage cloud infrastructure.",
            apply_url="https://example.com/7001",
        )
        Internship.objects.create(
            external_id=7002,
            title="Data Analyst Intern",
            company="MetricLabs",
            location="Bengaluru",
            is_remote=False,
            stipend="INR 20,000/mo",
            required_skills="SQL Python PowerBI",
            description="Build analytics dashboards.",
            apply_url="https://example.com/7002",
        )

    def test_browse_internships_filters_by_query_remote_and_city(self):
        resp_all = self.client.get(reverse("browse_internships"))
        self.assertEqual(resp_all.status_code, 200)
        self.assertContains(resp_all, "Cloud Engineering Intern")
        self.assertContains(resp_all, "Data Analyst Intern")

        resp_remote = self.client.get(reverse("browse_internships"), {"remote": "1"})
        self.assertContains(resp_remote, "Cloud Engineering Intern")
        self.assertNotContains(resp_remote, "Data Analyst Intern")

        resp_city = self.client.get(
            reverse("browse_internships"), {"q": "SQL", "city": "Bengaluru"}
        )
        self.assertContains(resp_city, "Data Analyst Intern")
        self.assertNotContains(resp_city, "Cloud Engineering Intern")

    def test_track_internship_save_update_and_remove(self):
        # Save
        save_resp = self.client.post(
            reverse("track_internship", args=[7001]),
            data={"status": "saved", "next": reverse("dashboard")},
        )
        self.assertRedirects(save_resp, reverse("dashboard"))
        tracked = InternshipTracker.objects.get(user=self.user, external_id=7001)
        self.assertEqual(tracked.status, "saved")

        # Update to interviewing and verify it appears on dashboard
        self.client.post(
            reverse("track_internship", args=[7001]),
            data={"status": "interviewing", "next": reverse("dashboard")},
        )
        tracked.refresh_from_db()
        self.assertEqual(tracked.status, "interviewing")
        dash = self.client.get(reverse("dashboard"))
        self.assertContains(dash, "Cloud Engineering Intern")

        # Remove
        self.client.post(
            reverse("track_internship", args=[7001]),
            data={"status": "remove", "next": reverse("dashboard")},
        )
        self.assertFalse(
            InternshipTracker.objects.filter(user=self.user, external_id=7001).exists()
        )


class ResumeParserTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(
            username="frank", password="StrongPassword!2026"
        )
        self.client.force_login(self.user)

    def test_rejects_non_pdf_upload(self):
        txt_file = SimpleUploadedFile("resume.txt", b"hello", content_type="text/plain")
        resp = self.client.post(reverse("parse_resume"), data={"resume": txt_file})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("PDF", resp.json()["error"])

    def test_returns_429_when_rate_limited(self):
        pdf_file = SimpleUploadedFile("resume.pdf", b"%PDF-1.4 fake", content_type="application/pdf")
        with patch(
            "Interndhundo.views.parse_resume_pdf",
            side_effect=RateLimitExceededError("Daily limit reached."),
        ):
            resp = self.client.post(reverse("parse_resume"), data={"resume": pdf_file})
        self.assertEqual(resp.status_code, 429)

    @patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}, clear=False)
    def test_parse_resume_returns_extracted_fields(self):
        from Interndhundo.ml_model.resume_parser import parse_resume_pdf

        mock_parsed = ParsedResume(
            fullName="Frank Example",
            email="frank@example.com",
            degree="B.Tech IT",
            skills="Python, Django, SQL",
            interestedRoles="Backend Intern",
            experience="Built REST APIs",
        )
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = mock_parsed
        mock_prompt = MagicMock()
        mock_prompt.__or__.return_value = mock_chain
        mock_prompt_cls = MagicMock()
        mock_prompt_cls.from_messages.return_value = mock_prompt
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value = MagicMock()
        mock_llm_cls = MagicMock(return_value=mock_llm)

        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "Interndhundo.ml_model.resume_parser.extract_text_from_pdf",
            return_value="Frank Example\nB.Tech IT\nPython, Django, SQL",
        ), patch(
            "langchain_core.prompts.ChatPromptTemplate", mock_prompt_cls
        ), patch(
            "langchain_google_genai.ChatGoogleGenerativeAI", mock_llm_cls
        ):
            limiter = GeminiRateLimiter(
                rpm_limit=10, rpd_limit=50, user_rpd_limit=10,
                state_file=Path(tmpdir) / "rl.json",
            )
            fields = parse_resume_pdf(
                SimpleUploadedFile("resume.pdf", b"%PDF-1.4", content_type="application/pdf"),
                user_id=self.user.id,
                rate_limiter=limiter,
            )

        self.assertEqual(fields["fullName"], "Frank Example")
        self.assertEqual(fields["skills"], "Python, Django, SQL")
        mock_chain.invoke.assert_called_once()


class ProfileHashCachingTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(
            username="grace", password="StrongPassword!2026"
        )
        self.client.force_login(self.user)

    @patch.dict("os.environ", {"GEMINI_API_KEY": ""}, clear=False)
    def test_unchanged_matching_profile_uses_cached_recommendations(self):
        # First submission runs matcher and stores profile_hash
        self.client.post(
            reverse("submit_application"),
            data={
                "fullName": "Grace Hopper",
                "email": "grace@example.com",
                "skills": "Python, Compilers",
                "interestedRoles": "Backend Developer",
            },
        )
        app = Application.objects.get(user=self.user)
        self.assertTrue(bool(app.profile_hash))

        # Re-submitting with only phone changed should NOT call recommend_internships
        with patch("Interndhundo.views.recommend_internships") as mock_rec:
            self.client.post(
                reverse("submit_application"),
                data={
                    "fullName": "Grace Hopper",
                    "email": "grace@example.com",
                    "phone": "9999999999",
                    "skills": "Python, Compilers",
                    "interestedRoles": "Backend Developer",
                },
            )
            mock_rec.assert_not_called()

        # Clicking Regenerate AI Matches forces a fresh call
        with patch("Interndhundo.views.recommend_internships", return_value=[]) as mock_rec:
            self.client.post(reverse("regenerate_recommendations"))
            mock_rec.assert_called_once()


class AsyncMatchingEndpointTests(TestCase):
    def test_async_generate_requires_auth(self):
        resp = self.client.post(reverse("generate_recommendations_async"))
        self.assertEqual(resp.status_code, 401)

    @patch.dict("os.environ", {"GEMINI_API_KEY": ""}, clear=False)
    def test_async_generate_persists_recommendations(self):
        user = User.objects.create_user(
            username="henry", password="StrongPassword!2026"
        )
        self.client.force_login(user)
        app = Application.objects.create(
            user=user,
            full_name="Henry Ford",
            email="henry@example.com",
            skills="Python, Django, SQL",
            interested_roles="Backend Developer",
        )
        resp = self.client.post(reverse("generate_recommendations_async"))
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertGreater(data["count"], 0)
        self.assertEqual(Recommendation.objects.filter(application=app).count(), data["count"])


class ClerkAuthTests(TestCase):
    def test_get_clerk_frontend_api_decodes_publishable_key(self):
        # base64("example.clerk.accounts.dev$") == "ZXhhbXBsZS5jbGVyay5hY2NvdW50cy5kZXYk"
        pk = "pk_test_ZXhhbXBsZS5jbGVyay5hY2NvdW50cy5kZXYk"
        self.assertEqual(get_clerk_frontend_api(pk), "https://example.clerk.accounts.dev")

    def test_sync_django_user_creates_and_links_by_email(self):
        with patch("Interndhundo.clerk_auth._fetch_clerk_user_profile", return_value={}):
            user = sync_django_user(
                {"sub": "user_2abc", "email": "clerk@example.com", "first_name": "Clerk"}
            )
        self.assertEqual(user.username, "user_2abc")
        self.assertFalse(user.has_usable_password())

        # Existing user with matching email is reused
        existing = User.objects.create_user(
            username="legacy_user", email="legacy@example.com", password="Password123!"
        )
        with patch("Interndhundo.clerk_auth._fetch_clerk_user_profile", return_value={}):
            linked = sync_django_user({"sub": "user_9xyz", "email": "legacy@example.com"})
        self.assertEqual(linked.id, existing.id)

    def test_clerk_callback_logs_in_and_rejects_bad_tokens(self):
        missing = self.client.post(
            reverse("clerk_callback"),
            data=json.dumps({}),
            content_type="application/json",
        )
        self.assertEqual(missing.status_code, 400)

        with patch(
            "Interndhundo.views.verify_clerk_token",
            return_value={"sub": "user_2valid", "email": "valid@example.com"},
        ), patch("Interndhundo.clerk_auth._fetch_clerk_user_profile", return_value={}):
            ok_resp = self.client.post(
                reverse("clerk_callback"),
                data=json.dumps({"token": "fake.jwt.token", "next": "/dashboard/"}),
                content_type="application/json",
            )
        self.assertEqual(ok_resp.status_code, 200)
        self.assertEqual(ok_resp.json()["redirect"], "/dashboard/")
        self.assertEqual(self.client.get(reverse("dashboard")).status_code, 200)

    @override_settings(CLERK_PUBLISHABLE_KEY="pk_test_ZXhhbXBsZS5jbGVyay5hY2NvdW50cy5kZXYk")
    def test_login_and_register_render_clerk_mount_when_configured(self):
        login_resp = self.client.get(reverse("login"))
        self.assertContains(login_resp, "clerk-sign-in")
        reg_resp = self.client.get(reverse("register"))
        self.assertContains(reg_resp, "clerk-sign-up")

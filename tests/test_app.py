"""Offline route tests; database and AI dependencies are replaced with fakes."""

import importlib
import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import sys
import types
import unittest
import xml.etree.ElementTree as ElementTree
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

import ai
import mock_interview_service
from werkzeug.datastructures import FileStorage

class User:
    _next_id = 1

    def __init__(self, email, password):
        self.id = User._next_id
        User._next_id += 1
        self.email = email
        self.password = password


class FakeColumn:
    def __init__(self, descending=False):
        self.descending = descending

    def desc(self):
        return FakeColumn(descending=True)


class Reports:
    _next_id = 1
    id = FakeColumn()

    def __init__(self, user_id, resume_text, result):
        self.id = Reports._next_id
        Reports._next_id += 1
        self.user_id = user_id
        self.resume_text = resume_text
        self.result = result


class MockInterviewSession:
    def __init__(self, id, user_id, state):
        self.id = id
        self.user_id = user_id
        self.state = state


class FakeQuery:
    def __init__(self, rows, model):
        self.rows = rows
        self.model = model
        self.filters = {}
        self.row_limit = None

    def filter_by(self, **filters):
        self.filters.update(filters)
        return self

    def _matching(self):
        return [row for row in self.rows if all(getattr(row, key) == value for key, value in self.filters.items())]

    def first(self):
        rows = self._matching()
        return rows[0] if rows else None

    def all(self):
        rows = self._matching()
        return rows[:self.row_limit] if self.row_limit is not None else rows

    def count(self):
        return len(self._matching())

    def order_by(self, column):
        self.rows = sorted(
            self.rows,
            key=lambda row: getattr(row, "id", ""),
            reverse=getattr(column, "descending", False),
        )
        return self

    def limit(self, limit):
        self.row_limit = limit
        return self


class FakeStore:
    users = []
    reports = []
    interview_sessions = []


class FakeSession:
    def query(self, model):
        if model is User:
            rows = FakeStore.users
        elif model is Reports:
            rows = FakeStore.reports
        else:
            rows = FakeStore.interview_sessions
        return FakeQuery(rows, model)

    def add(self, row):
        if isinstance(row, User):
            FakeStore.users.append(row)
        elif isinstance(row, MockInterviewSession):
            FakeStore.interview_sessions.append(row)
        else:
            FakeStore.reports.append(row)

    def commit(self):
        pass

    def rollback(self):
        pass

    def close(self):
        pass


class AppRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Import the real model definitions against a declarative base, but never
        # instantiate the production engine or call create_all.
        db_stub = types.ModuleType("db")
        db_stub.Base = types.SimpleNamespace(
            metadata=types.SimpleNamespace(create_all=lambda bind: None)
        )
        db_stub.engine = object()
        db_stub.SessionLocal = FakeSession
        db_stub.DatabaseUnavailable = RuntimeError
        db_stub.database_failure_category = lambda: None
        db_stub.database_retry_active = lambda: False
        db_stub.ensure_schema_initialized = lambda metadata: None
        db_stub.record_database_failure = lambda error: "database_error"
        db_stub.database_unavailable_message = lambda: "TiDB is temporarily unavailable."
        sys.modules["db"] = db_stub

        models_stub = types.ModuleType("models")
        models_stub.User = User
        models_stub.Reports = Reports
        models_stub.MockInterviewSessions = MockInterviewSession
        sys.modules["models"] = models_stub

        prior_environment = {name: os.environ.get(name) for name in ("SECRET_KEY", "APP_ENV", "FLASK_ENV")}
        os.environ["SECRET_KEY"] = "offline-test-only-session-key"
        os.environ["APP_ENV"] = "development"
        os.environ.pop("FLASK_ENV", None)
        try:
            cls.app_module = importlib.import_module("app")
        finally:
            for name, value in prior_environment.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        cls.app_module.app.config.update(TESTING=True, SECRET_KEY="offline-test-key")

    def setUp(self):
        FakeStore.users.clear()
        FakeStore.reports.clear()
        FakeStore.interview_sessions.clear()
        self.app_module._mock_interviews.clear()
        self.app_module._mock_interview_starting.clear()
        self.app_module._last_analysis_context.clear()
        self.app_module._analysis_jobs.clear()
        self.enhancement_queue_patcher = patch.object(self.app_module, "_queue_report_enhancement", return_value=True)
        self.enhancement_queue_patcher.start()
        self.addCleanup(self.enhancement_queue_patcher.stop)
        User._next_id = 1
        Reports._next_id = 1
        self.client = self.app_module.app.test_client()

    def signup_and_login(self, email="person@example.com"):
        response = self.client.post("/signup", data={"email": email, "password": "password123"})
        self.assertEqual(response.status_code, 302)
        response = self.client.post("/login", data={"email": email, "password": "password123"})
        self.assertEqual(response.status_code, 302)
        self.client.get("/dashboard")  # Issue a one-time analysis form token.

    def test_session_security_configuration_uses_environment_secret_without_exposing_it(self):
        configured = self.app_module.Flask("configuration-test")
        secret = "environment-provided-test-secret"
        self.app_module._configure_session_security(
            configured, {"SECRET_KEY": secret, "APP_ENV": "development"},
        )
        self.assertEqual(configured.config["SECRET_KEY"], secret)
        self.assertTrue(configured.config["SESSION_COOKIE_HTTPONLY"])
        self.assertEqual(configured.config["SESSION_COOKIE_SAMESITE"], "Lax")
        self.assertFalse(configured.config["SESSION_COOKIE_SECURE"])

    def test_production_startup_configuration_rejects_missing_or_empty_secret(self):
        for environment in ({"APP_ENV": "production"}, {"FLASK_ENV": "production", "SECRET_KEY": "  "}):
            with self.subTest(environment=environment), self.assertRaisesRegex(
                RuntimeError, "SECRET_KEY must be configured before starting Flask in production"
            ):
                self.app_module._configure_session_security(
                    self.app_module.Flask("configuration-test"), environment,
                )

    def test_production_session_cookies_are_secure_and_keep_http_only_and_lax(self):
        configured = self.app_module.Flask("configuration-test")
        self.app_module._configure_session_security(
            configured, {"SECRET_KEY": "production-test-secret", "APP_ENV": "production"},
        )
        self.assertTrue(configured.config["SESSION_COOKIE_SECURE"])
        self.assertTrue(configured.config["SESSION_COOKIE_HTTPONLY"])
        self.assertEqual(configured.config["SESSION_COOKIE_SAMESITE"], "Lax")

    def test_signup_stores_a_werkzeug_hash_and_correct_password_login_succeeds(self):
        password = "correct-horse-battery"
        response = self.client.post("/signup", data={"email": "hashed@example.com", "password": password})
        self.assertEqual(response.status_code, 302)
        stored = FakeStore.users[0].password
        self.assertNotEqual(stored, password)
        self.assertTrue(stored.startswith(self.app_module._PASSWORD_HASH_PREFIX))
        self.assertTrue(self.app_module.check_password_hash(stored[len(self.app_module._PASSWORD_HASH_PREFIX):], password))

        login = self.client.post("/login", data={"email": "hashed@example.com", "password": password})
        self.assertEqual(login.status_code, 302)
        self.assertEqual(login.location, "/dashboard")

    def test_incorrect_password_fails_without_exposing_password_or_hash(self):
        self.signup_and_login("wrong-password@example.com")
        stored = FakeStore.users[0].password
        self.client.get("/logout")
        response = self.client.post("/login", data={
            "email": "wrong-password@example.com", "password": "incorrect-password",
        })
        self.assertEqual(response.status_code, 401)
        self.assertIn(b"Invalid email or password", response.data)
        self.assertNotIn(b"incorrect-password", response.data)
        self.assertNotIn(stored.encode(), response.data)

    def test_legacy_plaintext_login_upgrades_only_password_and_preserves_associated_records(self):
        legacy_password = "legacy-passphrase"
        user = User("legacy@example.com", legacy_password)
        report = Reports(user.id, "resume text", json.dumps({"matched_skills": ["SQL"]}))
        interview = MockInterviewSession("legacy-interview", user.id, json.dumps({"id": "legacy-interview"}))
        FakeStore.users.append(user)
        FakeStore.reports.append(report)
        FakeStore.interview_sessions.append(interview)

        response = self.client.post("/login", data={"email": user.email, "password": legacy_password})
        self.assertEqual(response.status_code, 302)
        self.assertTrue(user.password.startswith(self.app_module._PASSWORD_HASH_PREFIX))
        self.assertTrue(self.app_module.check_password_hash(
            user.password[len(self.app_module._PASSWORD_HASH_PREFIX):], legacy_password,
        ))
        self.assertEqual(FakeStore.reports, [report])
        self.assertEqual(FakeStore.interview_sessions, [interview])

    def test_legacy_password_resembling_hash_method_is_compared_as_plaintext(self):
        legacy_password = "scrypt:legacy-password"
        user = User("legacy-prefix@example.com", legacy_password)
        FakeStore.users.append(user)
        response = self.client.post("/login", data={"email": user.email, "password": legacy_password})
        self.assertEqual(response.status_code, 302)
        self.assertTrue(user.password.startswith(self.app_module._PASSWORD_HASH_PREFIX))

    def test_signup_enforces_six_character_minimum_on_server(self):
        response = self.client.post("/signup", data={"email": "short@example.com", "password": "12345"})
        self.assertEqual(response.status_code, 400)
        self.assertIn(b"at least 6 characters", response.data)
        self.assertEqual(FakeStore.users, [])

    def analysis_token(self):
        with self.client.session_transaction() as flask_session:
            return flask_session["analysis_token"]

    def test_signup_login_and_home_navigation(self):
        self.signup_and_login()
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn(b"Build Your Future", home.data)
        self.assertIn(b'href="/dashboard">Get Started', home.data)
        dashboard = self.client.get("/dashboard")
        self.assertEqual(dashboard.status_code, 200)
        self.assertIn(b'aria-controls="primary-nav"', dashboard.data)
        self.assertIn(b'id="primary-nav"', dashboard.data)
        self.assertEqual(self.client.get("/logout").location, "/login")

    def test_landing_page_and_logged_out_get_started_render_existing_auth_routes(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'href="/login">Get Started', response.data)
        self.assertIn(b"Explore Features", response.data)
        for label in (b"AI Resume Analysis", b"Resume Improvement Guide", b"AI Mock Interview",
                      b"Smart Answer Evaluation", b"Analysis History", b"Interview Progress"):
            self.assertIn(label, response.data)
        self.assertIn(b"Upload your resume", response.data)
        self.assertIn(b"Your Next Opportunity Starts Here", response.data)
        self.assertIn(b"ai-career-network.svg", response.data)
        self.assertNotIn(b'class="sidebar"', response.data)
        login_page = self.client.get("/login").data
        self.assertIn(b"Sign in to continue your career journey", login_page)
        self.assertIn(b"auth-input-wrap", login_page)
        signup_page = self.client.get("/signup").data
        self.assertIn(b"Start your career preparation journey", signup_page)
        ElementTree.parse(Path(__file__).parents[1] / "static" / "images" / "ai-career-network.svg")
        css = (Path(__file__).parents[1] / "static" / "style.css").read_text(encoding="utf-8")
        self.assertIn("@media (max-width: 900px)", css)
        self.assertIn("@media (max-width: 640px)", css)
        self.assertIn("prefers-reduced-motion: reduce", css)
        self.assertIn(".top-nav.is-open", css)
        self.assertIn("font-size: 13px; font-weight: 680", css)
        self.assertIn(".button-hero-primary, .button-hero-secondary", css)
        self.assertIn("font-size: 15px;", css)
        self.assertIn(b'href="/login"', self.client.get("/login").data)
        self.assertIn(b'href="/signup"', self.client.get("/signup").data)

    def test_shared_theme_toggle_brand_assets_and_creator_credit_render_across_pages(self):
        pages = [self.client.get("/"), self.client.get("/login"), self.client.get("/signup")]
        self.signup_and_login()
        pages.extend(self.client.get(path) for path in (
            "/dashboard", "/history", "/mock-interview", "/mock-interviews"
        ))
        for page in pages:
            self.assertEqual(page.status_code, 200)
            self.assertIn(b'data-theme-toggle', page.data)
            self.assertIn(b'career-copilot-logo.svg', page.data)
            self.assertIn(b'career-copilot-logo-inverse.svg', page.data)
            self.assertIn("Career Copilot · Made by Gauri Borse".encode(), page.data)
            self.assertIn(b'class="top-nav-links"', page.data)
            self.assertIn(b'class="header-actions"', page.data)
        for asset in (
            "career-copilot-icon.svg", "career-copilot-logo.svg", "career-copilot-logo-inverse.svg"
        ):
            ElementTree.parse(Path(__file__).parents[1] / "static" / "images" / asset)
        css = (Path(__file__).parents[1] / "static" / "style.css").read_text(encoding="utf-8")
        self.assertIn('html[data-theme="dark"]', css)
        self.assertIn("--background: #111C24", css)
        self.assertIn("--surface: #1B2A34", css)
        self.assertIn("--surface-raised: #223540", css)
        self.assertIn("--text-primary: #E6EDF2", css)
        self.assertIn("--text-secondary: #B0BEC8", css)
        self.assertIn("--subtle: #91A3AF", css)
        self.assertIn("--accent: #54C5B5", css)
        self.assertIn("--border: #354954", css)
        self.assertIn(".score-breakdown", css)
        self.assertIn(".criterion-meter > span", css)
        self.assertIn("background: var(--surface-muted)", css)
        self.assertIn("background: var(--surface);", css)
        self.assertIn(".saved-record-card:hover, .interview-history-card:hover", css)
        self.assertIn("translateY(-4px)", css)
        self.assertIn(".saved-record-card:focus-within, .interview-history-card:focus-within", css)
        self.assertIn("html[data-theme=\"dark\"] .field-group label", css)
        self.assertIn("color-scheme: dark", css)
        self.assertIn(".analysis-form > select", css)
        self.assertIn(".analysis-form > textarea", css)
        self.assertIn("grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr)", css)
        self.assertNotIn(".site-header .theme-toggle { position: absolute", css)
        self.assertIn("career-copilot-theme", Path(__file__).parents[1].joinpath("templates", "base.html").read_text(encoding="utf-8"))

    def test_history_uses_concise_job_role_instead_of_job_description_excerpt(self):
        self.signup_and_login()
        report = Reports(1, "private resume text", json.dumps({
            "resume_title": "Developer resume",
            "target_job_description": "Role Overview We are looking for a Full-Stack Developer to design, build, and ship services. Key Responsibilities include testing.",
            "enhancement_state": "partial",
            "ai_status": "Groq generated some career-coach sections; role_and_resume_questions could not be generated.",
        }))
        FakeStore.reports.append(report)
        history = self.client.get("/history")
        self.assertEqual(history.status_code, 200)
        self.assertIn(b"Full-Stack Developer", history.data)
        self.assertIn(b"Some AI sections unavailable", history.data)
        self.assertNotIn(b"Role Overview We are looking for", history.data)
        self.assertNotIn(b"private resume text", history.data)
        self.assertEqual(self.app_module._report_role_title({
            "target_job_description": "Associate Analyst Key Responsibilities Sustain data quality and reporting."
        }), "Associate Analyst")

    def test_dashboard_requires_resume_and_role(self):
        self.signup_and_login()
        response = self.client.post(
            "/dashboard", data={"resume": "", "role": "Developer", "analysis_token": self.analysis_token()}
        )
        self.assertIn(b"Provide resume text", response.data)
        response = self.client.post(
            "/dashboard", data={"resume": "Resume", "role": "", "analysis_token": self.analysis_token()}
        )
        self.assertIn(b"Enter a target role", response.data)
        self.assertEqual(FakeStore.reports, [])

    def test_mocked_analysis_is_saved_and_shown_in_history(self):
        self.signup_and_login()
        analysis = {
            "matched_skills": ["Python"],
            "missing_skills": ["SQL"],
            "recommendations": ["Practice SQL"],
            "interview_questions": ["Explain a join."],
            "ats_score": 50,
            "score_explanation": "2 matched recognized role skills out of 4.",
            "analysis_mode": "hybrid",
            "analysis_source": "hybrid",
            "personalized_explanation": "Python matches the role; SQL remains a gap.",
            "ai_status": "Ollama provided optional personalized enhancements.",
            "resume_improvements": [{"priority": "High", "improvement": "Add scope to the Python bullet.", "evidence_quote": "Python developer", "suggested_bullet": "Suggested bullet using Python."}],
            "interview_prep": {
                "guide": {"role_preparation": "Review Python and SQL examples from the resume.", "topics_to_revise": ["SQL joins", "Python", "Data analysis", "Communication"], "preparation_priorities": ["Practice role examples", "Review SQL", "Prepare questions"]},
                "technical_questions": [{"question": "Technical question?", "sample_answer": "Technical sample answer.", "evaluates": "Technical skill."}],
                "hr_questions": [{"question": "HR question?", "sample_answer": "HR sample answer.", "evaluates": "Communication."}],
            },
            "role_specific_questions": [{"question": "How would you analyze this dataset?", "answer_points": ["Clarify the goal", "Validate the data"]}],
            "resume_project_questions": [{"question": "How did you use Python?", "sample_answer": "Explain the resume example.", "evaluates": "Practical experience."}],
            "learning_roadmap": [{"skill": "SQL", "priority": "High", "learning_sequence": ["Learn SQL basics"], "mini_project": "Mini project: build a query report.", "practice_activities": ["Practice joins"]}],
        }
        with patch.object(self.app_module, "analyze_resume", return_value=analysis):
            response = self.client.post(
                "/dashboard",
                data={"resume": "Python developer", "role": "Backend developer", "analysis_token": self.analysis_token()},
            )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Practice SQL", response.data)
        self.assertIn(b"Suggested bullet using Python", response.data)
        self.assertIn(b"HR sample answer", response.data)
        self.assertIn(b"Interview preparation guide", response.data)
        self.assertIn(b"Technical interview questions", response.data)
        self.assertIn(b"HR interview questions", response.data)
        self.assertIn(b"Expected role-specific questions", response.data)
        self.assertIn(b"Resume and project questions", response.data)
        self.assertIn(b"How would you analyze this dataset?", response.data)
        self.assertIn(b"Mini project: build a query report", response.data)
        self.assertEqual(len(FakeStore.reports), 1)
        self.assertEqual(json.loads(FakeStore.reports[0].result), analysis)
        self.assertEqual(json.loads(FakeStore.reports[0].result)["resume_title"], "Pasted resume")
        self.app_module._last_analysis_context.clear()
        restored_dashboard = self.client.get("/dashboard")
        self.assertIn(b"Analysis results", restored_dashboard.data)
        self.assertIn(b"Technical question?", restored_dashboard.data)
        self.assertIn(b"Python developer", restored_dashboard.data)
        history_response = self.client.get("/history")
        self.assertEqual(history_response.status_code, 200)
        self.assertIn(b"Pasted resume", history_response.data)
        self.assertIn(b"Backend developer", history_response.data)
        self.assertNotIn(b"Python developer", history_response.data)
        FakeStore.reports.append(Reports(1, "older private resume body", json.dumps({
            "resume_title": "Older role resume", "target_job_description": "Older analyst role",
            "ats_score": 25, "analysis_created_at": "2026-01-02T10:00:00+00:00",
        })))
        FakeStore.reports[-1].id = 0
        sorted_history = self.client.get("/history").data
        self.assertLess(sorted_history.index(b"Pasted resume"), sorted_history.index(b"Older role resume"))
        self.assertNotIn(b"older private resume body", sorted_history)
        detail = self.client.get("/history/1", follow_redirects=True)
        self.assertIn(b"Technical question?", detail.data)
        self.assertIn(b"Suggested bullet using Python", detail.data)
        self.assertIn(b"HR sample answer", detail.data)
        self.assertIn(b"Expected role-specific questions", detail.data)
        self.assertIn(b"Back to Analysis History", detail.data)
        self.client.get("/logout")
        self.client.post("/login", data={"email": "person@example.com", "password": "password123"})
        fresh_dashboard = self.client.get("/dashboard")
        self.assertNotIn(b"Analysis results", fresh_dashboard.data)
        self.assertIn(b"Analyze your resume", fresh_dashboard.data)
        self.assertIn(b"Pasted resume", fresh_dashboard.data)  # saved records remain in recent/history
        self.assertIn(b"Python developer", self.client.get("/history/1", follow_redirects=True).data)

    def test_ai_fallback_page_shows_one_status_and_a_retry_action(self):
        self.signup_and_login()
        fallback = {
            "matched_skills": ["Python"],
            "missing_skills": ["SQL"],
            "recommendations": ["If accurate, add evidence of SQL experience."],
            "interview_questions": [],
            "resume_improvements": [],
            "interview_prep": {"technical_questions": [], "hr_questions": []},
            "learning_roadmap": [],
            "analysis_mode": "hybrid",
            "analysis_source": "rule_based",
            "ai_status": "AI-generated enhancements unavailable. Ollama request exceeded its timeout.",
        }
        with patch.object(self.app_module, "analyze_resume", return_value=fallback):
            response = self.client.post(
                "/dashboard",
                data={"resume": "Python developer", "role": "Python SQL analyst", "analysis_token": self.analysis_token()},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data.count(b"Ollama request exceeded its timeout"), 1)
        self.assertIn(b"Rule-based skill comparison", response.data)
        self.assertIn(b"Retry AI enhancements", response.data)
        self.assertNotIn(b"Try a new Hybrid analysis", response.data)
        self.assertIn(b"1 of 2 recognized job-description skills", response.data)

    def test_duplicate_analysis_submission_is_rejected(self):
        self.signup_and_login()
        with self.client.session_transaction() as flask_session:
            token = flask_session["analysis_token"]
        analysis = {
            "matched_skills": ["Python"],
            "missing_skills": [],
            "recommendations": [],
            "interview_questions": [],
        }
        data = {"resume": "Python developer", "role": "Backend developer", "analysis_token": token}
        with patch.object(self.app_module, "analyze_resume", return_value=analysis) as mocked:
            self.client.post("/dashboard", data=data)
            duplicate_response = self.client.post("/dashboard", data=data)
        self.assertEqual(mocked.call_count, 1)
        self.assertEqual(len(FakeStore.reports), 1)
        self.assertIn(b"already submitted", duplicate_response.data)

    def test_history_requires_login_and_is_user_scoped(self):
        self.assertEqual(self.client.get("/history").location, "/login")
        self.signup_and_login("one@example.com")
        FakeStore.users.append(User("two@example.com", "password123"))
        FakeStore.reports.extend([
            Reports(1, "private to one", json.dumps({})),
            Reports(2, "private to two", json.dumps({})),
        ])
        response = self.client.get("/history")
        self.assertIn(b"Resume analysis #1", response.data)
        self.assertNotIn(b"private to one", response.data)
        self.assertNotIn(b"private to two", response.data)
        self.assertEqual(self.client.get("/history/2").status_code, 404)

    def interview_csrf(self, client=None):
        client = client or self.client
        client.get("/mock-interview")
        with client.session_transaction() as current:
            return current["interview_csrf"]

    def test_mock_interview_requires_login_and_csrf(self):
        self.assertEqual(self.client.get("/mock-interview").location, "/login")
        self.signup_and_login()
        response = self.client.post("/mock-interview", data={"role": "Data Analyst", "interview_type": "mixed"})
        self.assertEqual(response.status_code, 400)
        self.assertIn(b"security token", response.data)

    def test_mock_interview_prefills_latest_saved_report_after_process_cache_is_empty(self):
        self.signup_and_login()
        report = Reports(1, "Projects\nBuilt SQL reports", json.dumps({
            "target_job_description": "Data Analyst role requiring SQL and Python",
        }))
        FakeStore.reports.append(report)
        self.app_module._last_analysis_context.clear()

        response = self.client.get("/mock-interview")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Built SQL reports", response.data)
        self.assertIn(b"Data Analyst role requiring SQL and Python", response.data)

    def test_duplicate_mock_interview_start_is_rejected_before_provider_call(self):
        self.signup_and_login()
        token = self.interview_csrf()
        self.app_module._mock_interview_starting.add(1)
        with patch.object(self.app_module, "generate_question") as generate:
            response = self.client.post("/mock-interview", data={
                "csrf_token": token, "role": "Analyst", "interview_type": "technical",
            })
        self.assertEqual(response.status_code, 409)
        self.assertIn(b"already starting", response.data)
        generate.assert_not_called()

    def test_mock_interview_question_answer_progression_and_summary(self):
        self.signup_and_login()
        token = self.interview_csrf()
        with patch.object(self.app_module, "generate_question", side_effect=["Explain a SQL join for this role?", "How would you validate a dataset?"]) as generate:
            started = self.client.post("/mock-interview", data={"csrf_token": token, "role": "Data Analyst", "job_description": "SQL and Python", "resume_text": "Used SQL in projects", "interview_type": "technical"})
        self.assertEqual(started.status_code, 302)
        session_url = started.location
        question_id = session_url.rsplit("/", 1)[-1]
        self.assertEqual(generate.call_count, 1)
        token = self.interview_csrf()
        feedback = {"score": 7, "good": ["Clear query explanation"], "missing": ["Mention join cardinality"], "sample_answer": "Explain the join keys, expected rows, and how you would validate the output.", "tip": "Name one correctness check.",
                    "score_breakdown": [
                        {"name": "Technical correctness", "score": 80, "weight": 40, "reason": "The join explanation is correct."},
                        {"name": "Relevance", "score": 75, "weight": 20, "reason": "The response addresses the SQL question."},
                        {"name": "Completeness", "score": 60, "weight": 20, "reason": "It could mention expected row counts."},
                        {"name": "Clarity", "score": 85, "weight": 10, "reason": "The explanation is easy to follow."},
                        {"name": "Examples", "score": 50, "weight": 10, "reason": "A practical example would help."},
                    ]}
        with patch.object(self.app_module, "evaluate_answer", return_value=feedback) as evaluate:
            answered = self.client.post(f"/mock-interview/{question_id}/answer", data={"csrf_token": token, "answer": "I use an inner join on the matching key."})
        self.assertEqual(answered.status_code, 200)
        self.assertIn(b"Feedback may be AI-generated or handled locally for blank or placeholder answers", answered.data)
        self.assertIn(b"70<span>/100</span>", answered.data)
        self.assertIn(b"Strengths", answered.data)
        self.assertIn(b"Answer structure to personalize", answered.data)
        self.assertIn(b"Your submitted answer", answered.data)
        self.assertIn(b"I use an inner join on the matching key.", answered.data)
        self.assertIn(b"Score breakdown", answered.data)
        self.assertIn(b"Technical correctness", answered.data)
        self.assertIn(b"Weight: 40%", answered.data)
        self.assertIn(b'role="progressbar"', answered.data)
        evaluate.assert_called_once()
        with self.client.session_transaction() as current:
            token = current["interview_csrf"]
        with patch.object(self.app_module, "generate_question", return_value="How would you validate a dataset?"):
            next_page = self.client.post(f"/mock-interview/{question_id}/next", data={"csrf_token": token})
        self.assertEqual(next_page.status_code, 200)
        self.assertIn(b"Question 2 of 10", next_page.data)
        self.assertIn(b"How would you validate a dataset?", next_page.data)
        with self.client.session_transaction() as current:
            token = current["interview_csrf"]
        with patch.object(self.app_module, "evaluate_answer", return_value=feedback):
            self.client.post(f"/mock-interview/{question_id}/answer", data={"csrf_token": token, "answer": "I check null values and validate input assumptions."})
        with self.client.session_transaction() as current:
            token = current["interview_csrf"]
        summary = self.client.post(f"/mock-interview/{question_id}/finish", data={"csrf_token": token})
        self.assertIn(b"Practice summary", summary.data)
        self.assertIn(b"Feedback may be AI-generated or handled locally for blank or placeholder answers", summary.data)
        self.assertIn(b'class="practice-summary-score">70.0<span>/100</span>', summary.data)
        self.assertIn(b"not an official hiring assessment", summary.data)
        self.app_module._mock_interviews.clear()
        reopened_summary = self.client.get(f"/mock-interview/{question_id}")
        self.assertIn(b"Practice summary", reopened_summary.data)
        self.assertIn(b'class="practice-summary-score">70.0<span>/100</span>', reopened_summary.data)
        interview_history = self.client.get("/mock-interviews")
        self.assertIn(b"Completed", interview_history.data)
        self.assertIn(b"View results", interview_history.data)
        self.assertIn(b"Question-by-question feedback", summary.data)
        self.assertIn(b"Your answer", summary.data)
        self.assertIn(b"Relevance", summary.data)

    def test_malformed_score_breakdown_is_hidden_without_hiding_other_feedback(self):
        self.signup_and_login()
        with patch.object(self.app_module, "generate_question", return_value="How would you validate a SQL result?"):
            started = self.client.post("/mock-interview", data={
                "csrf_token": self.interview_csrf(), "role": "Data Analyst", "interview_type": "technical",
            })
        interview_id = started.location.rsplit("/", 1)[-1]
        invalid_breakdown = [{"name": "Relevance", "score": "high", "weight": 100, "reason": "Malformed score."}]
        evaluation = {
            "score": 72, "correctness": "The answer describes a relevant validation approach.",
            "strengths": ["Mentions validation"], "improvements": ["Explain the expected result."],
            "ideal_answer": "Describe the check and expected output.", "feedback": "Name a concrete validation step.",
            "score_breakdown": invalid_breakdown,
        }
        with patch.object(self.app_module, "evaluate_answer", return_value=evaluation):
            response = self.client.post(f"/mock-interview/{interview_id}/answer", data={
                "csrf_token": self.interview_csrf(), "answer": "I compare expected rows.",
            })
        self.assertEqual(response.status_code, 200)
        self.assertNotIn(b"Score breakdown", response.data)
        self.assertIn(b"72<span>/100</span>", response.data)
        self.assertIn(b"Strengths", response.data)
        self.assertIn(b"Areas to improve", response.data)

    def test_mock_interview_return_restores_exact_saved_question_without_provider_call(self):
        self.signup_and_login()
        token = self.interview_csrf()
        with patch.object(self.app_module, "generate_question", return_value={
            "question": "How would you validate a SQL result?", "category": "Technical",
            "difficulty": "Easy", "expected_topics": ["SQL"], "source": "groq",
        }) as generate:
            started = self.client.post("/mock-interview", data={
                "csrf_token": token, "role": "Data Analyst", "job_description": "SQL",
                "resume_text": "Used SQL", "interview_type": "technical",
            })
            interview_id = started.location.rsplit("/", 1)[-1]
            self.client.get("/logout")
            self.client.post("/login", data={"email": "person@example.com", "password": "password123"})
            self.app_module._mock_interviews.clear()  # simulate a process restart
            resume_page = self.client.get("/mock-interview")
            self.assertEqual(resume_page.status_code, 200)
            self.assertIn(b"Set up your practice session", resume_page.data)
            self.assertIn(b"Continue a Saved Interview", resume_page.data)
            self.assertNotIn(b"How would you validate a SQL result?", resume_page.data)
            selected = self.client.get(f"/mock-interview/{interview_id}")
            restored = self.client.get("/mock-interview")
            self.assertEqual(restored.location, f"/mock-interview/{interview_id}")
            restored = self.client.get(restored.location)
        self.assertEqual(generate.call_count, 1)
        self.assertIn(b"How would you validate a SQL result?", restored.data)
        self.assertIn(b"Question 1 of 10", restored.data)

    def test_mock_interview_history_keeps_sessions_separate_and_user_scoped(self):
        self.signup_and_login("one@example.com")
        token = self.interview_csrf()
        with patch.object(self.app_module, "generate_question", return_value="Question for first interview?"):
            first = self.client.post("/mock-interview", data={
                "csrf_token": token, "role": "First role", "interview_type": "mixed",
            })
        first_id = first.location.rsplit("/", 1)[-1]
        token = self.interview_csrf()
        with patch.object(self.app_module, "generate_question", return_value="Question for second interview?"):
            second = self.client.post("/mock-interview?new=1", data={
                "csrf_token": token, "role": "Second role", "interview_type": "hr",
            })
        second_id = second.location.rsplit("/", 1)[-1]
        self.assertNotEqual(first_id, second_id)
        self.assertEqual(len(FakeStore.interview_sessions), 2)
        history = self.client.get("/mock-interviews")
        self.assertLess(history.data.index(b"Second role"), history.data.index(b"First role"))
        self.assertIn(b"Continue interview", history.data)

        other = self.app_module.app.test_client()
        other.post("/signup", data={"email": "other@example.com", "password": "password123"})
        other.post("/login", data={"email": "other@example.com", "password": "password123"})
        self.assertEqual(other.get(f"/mock-interview/{first_id}").status_code, 404)
        other_history = other.get("/mock-interviews")
        self.assertNotIn(b"First role", other_history.data)
        self.assertNotIn(b"Second role", other_history.data)

    def test_mock_interview_api_failure_preserves_submitted_answer_for_retry(self):
        self.signup_and_login()
        token = self.interview_csrf()
        with patch.object(self.app_module, "generate_question", return_value="Describe your Python approach for this role?"):
            started = self.client.post("/mock-interview", data={"csrf_token": token, "role": "Developer", "interview_type": "mixed"})
        interview_id = started.location.rsplit("/", 1)[-1]
        token = self.interview_csrf()
        answer = "I would first clarify the expected behavior and then implement tests."
        with patch.object(self.app_module, "evaluate_answer", side_effect=RuntimeError("Groq timeout. Your answer is saved for retry.")):
            failed = self.client.post(f"/mock-interview/{interview_id}/answer", data={"csrf_token": token, "answer": answer})
        self.assertEqual(failed.status_code, 503)
        self.assertIn(answer.encode(), failed.data)
        self.assertIn(b"Groq timeout", failed.data)
        saved = json.loads(FakeStore.interview_sessions[0].state)
        self.assertEqual(saved["answer"], answer)
        self.assertFalse(saved["busy"])
        self.assertIn("Groq timeout", saved["last_error"])
        self.app_module._mock_interviews.clear()
        reopened = self.client.get(f"/mock-interview/{interview_id}")
        self.assertEqual(reopened.status_code, 200)
        self.assertIn(answer.encode(), reopened.data)
        self.assertIn(b"Retry AI evaluation", reopened.data)
        feedback = {"score": 7, "good": ["Clear reasoning"], "missing": ["State a validation step"],
                    "sample_answer": "Explain the goal, approach, validation step, and outcome.",
                    "tip": "Name the validation you would perform.",
                    "score_breakdown": [{"name": "Technical correctness", "score": 70, "weight": 40,
                                         "reason": "The answer is mostly correct."}]}
        with patch.object(self.app_module, "evaluate_answer", return_value=feedback):
            retried = self.client.post(
                f"/mock-interview/{interview_id}/answer",
                data={"csrf_token": self.interview_csrf(), "answer": answer},
            )
        self.assertEqual(retried.status_code, 200)
        self.assertIn(b"70<span>/100</span>", retried.data)
        saved_after_retry = json.loads(FakeStore.interview_sessions[0].state)
        self.assertEqual(saved_after_retry["answer"], answer)
        self.assertEqual(saved_after_retry["evaluation"]["score"], 70)
        self.assertEqual(saved_after_retry["evaluation"]["score_breakdown"][0]["weight"], 40)
        self.assertEqual(saved_after_retry["history"], [])
        self.assertEqual(len(saved_after_retry["questions"]), 1)
        self.assertEqual(len(FakeStore.interview_sessions), 1)

    def test_mock_interview_renders_non_applicable_criterion_and_adjusted_score_basis(self):
        self.signup_and_login()
        with patch.object(
            self.app_module, "generate_question",
            return_value="Write a SQL query to return the second-highest salary.",
        ):
            started = self.client.post("/mock-interview", data={
                "csrf_token": self.interview_csrf(), "role": "SQL developer", "interview_type": "technical",
            })
        interview_id = started.location.rsplit("/", 1)[-1]
        feedback = {
            "score": 91, "applicable_weight_total": 90,
            "correctness": "The query is correct for the stated requirements.",
            "strengths": ["Correctly returns the second-highest salary."],
            "improvements": ["Add a tie-handling note if relevant."],
            "ideal_answer": "Suggested answer\nSELECT salary FROM employees ORDER BY salary DESC LIMIT 1 OFFSET 1;",
            "feedback": "The requested query is the deliverable.",
            "score_breakdown": [
                {"name": "Technical correctness", "score": 95, "weight": 40, "reason": "Correct query logic.", "applicable": True},
                {"name": "Relevance", "score": 100, "weight": 20, "reason": "Directly answers the question.", "applicable": True},
                {"name": "Completeness", "score": 90, "weight": 20, "reason": "Covers the requested result.", "applicable": True},
                {"name": "Clarity", "score": 80, "weight": 10, "reason": "Readable query.", "applicable": True},
                {"name": "Examples", "score": None, "weight": 10, "reason": "No separate example was requested.", "applicable": False},
            ],
        }
        with patch.object(self.app_module, "evaluate_answer", return_value=feedback):
            page = self.client.post(f"/mock-interview/{interview_id}/answer", data={
                "csrf_token": self.interview_csrf(), "answer": "SELECT salary FROM employees ORDER BY salary DESC LIMIT 1 OFFSET 1;",
            })
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"normalized across 90% applicable weight", page.data)
        self.assertIn(b"Not applicable", page.data)
        self.assertIn(b"Weight: 10% ", page.data)
        self.assertIn(b"excluded from overall score", page.data)
        self.assertNotIn(b'aria-label="Examples score"', page.data)

    def test_blank_mock_answer_gets_deterministic_feedback_without_groq(self):
        self.signup_and_login()
        with patch.object(self.app_module, "generate_question", return_value="Explain a SQL join for this role?"):
            started = self.client.post("/mock-interview", data={
                "csrf_token": self.interview_csrf(), "role": "Data Analyst", "interview_type": "technical",
            })
        interview_id = started.location.rsplit("/", 1)[-1]
        with patch.object(mock_interview_service, "_json_call") as groq_call:
            response = self.client.post(f"/mock-interview/{interview_id}/answer", data={
                "csrf_token": self.interview_csrf(), "answer": "   ",
            })
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"No substantive answer was provided", response.data)
        self.assertIn(b"0<span>/100</span>", response.data)
        groq_call.assert_not_called()

    def test_dashboard_persists_deterministic_report_before_scheduling_ai(self):
        self.signup_and_login()
        result = {
            "matched_skills": ["Python"], "missing_skills": ["SQL"],
            "recommendations": ["Add SQL evidence if accurate."], "interview_questions": [],
            "analysis_mode": "groq", "analysis_source": "rule_based",
            "enhancement_state": "pending", "ai_status": "Groq enhancements are being generated.",
        }
        queue = Mock(return_value=True)
        with patch.object(self.app_module, "analyze_resume", return_value=result), patch.object(
            self.app_module, "_queue_report_enhancement", queue,
        ):
            response = self.client.post("/dashboard", data={
                "resume": "Python developer", "role": "Python SQL analyst",
                "analysis_token": self.analysis_token(), "analysis_mode": "groq",
            })
        self.assertEqual(response.status_code, 200)
        stored = json.loads(FakeStore.reports[0].result)
        self.assertEqual(stored["matched_skills"], ["Python"])
        self.assertEqual(stored["enhancement_state"], "pending")
        self.assertEqual(stored["target_job_description"], "Python SQL analyst")
        queue.assert_called_once_with(FakeStore.reports[0].id, 1, "Python developer", "Python SQL analyst", "groq")

    def test_async_enhancement_updates_only_the_owned_report_record(self):
        report = Reports(1, "Python developer", json.dumps({
            "analysis_mode": "groq", "enhancement_state": "pending", "matched_skills": ["Python"],
        }))
        FakeStore.reports.append(report)
        enhanced = {"analysis_mode": "groq", "enhancement_state": "complete", "matched_skills": ["Python"],
                    "resume_improvements": [{"improvement": "Add scope."}]}
        with patch.object(self.app_module, "apply_ai_enhancements", return_value=enhanced):
            self.app_module._run_report_enhancement(report.id, 1, report.resume_text, "Python role", "groq")
        self.assertEqual(json.loads(report.result)["enhancement_state"], "complete")
        self.assertEqual(self.app_module._analysis_jobs[report.id], "complete")

    def test_report_enhancement_status_is_user_scoped(self):
        self.signup_and_login("one@example.com")
        FakeStore.users.append(User("two@example.com", "password123"))
        report = Reports(1, "Python developer", json.dumps({
            "enhancement_state": "pending", "resume_project_questions_status": "pending", "ai_status": "Working.",
        }))
        FakeStore.reports.append(report)
        self.app_module._analysis_jobs[report.id] = "pending"
        response = self.client.get(f"/reports/{report.id}/enhancement-status")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["state"], "pending")
        self.app_module._analysis_jobs[report.id] = "failed"
        failed = self.client.get(f"/reports/{report.id}/enhancement-status")
        self.assertEqual(failed.json["state"], "failed")
        self.assertIn("retry", failed.json["status"].lower())
        self.assertEqual(json.loads(report.result)["enhancement_state"], "failed")
        self.assertEqual(json.loads(report.result)["resume_project_questions_status"], "unavailable")
        other = self.app_module.app.test_client()
        other.post("/login", data={"email": "two@example.com", "password": "password123"})
        self.assertEqual(other.get(f"/reports/{report.id}/enhancement-status").status_code, 404)

    def test_mock_interview_session_isolated_between_users(self):
        self.signup_and_login("one@example.com")
        token = self.interview_csrf()
        with patch.object(self.app_module, "generate_question", return_value="Explain your approach to this technical problem?"):
            started = self.client.post("/mock-interview", data={"csrf_token": token, "role": "Engineer", "interview_type": "technical"})
        interview_url = started.location
        other = self.app_module.app.test_client()
        other.post("/signup", data={"email": "two@example.com", "password": "password123"})
        other.post("/login", data={"email": "two@example.com", "password": "password123"})
        self.assertEqual(other.get(interview_url).status_code, 404)

    def test_database_circuit_returns_sanitized_503_without_attempting_schema_init(self):
        with patch.object(self.app_module, "database_retry_active", return_value=True), patch.object(
            self.app_module, "ensure_schema_initialized"
        ) as initialize:
            response = self.client.post("/login", data={"email": "a@example.com", "password": "private"})
        self.assertEqual(response.status_code, 503)
        self.assertIn(b"Database temporarily unavailable", response.data)
        self.assertNotIn(b"private", response.data)
        initialize.assert_not_called()

    def test_docx_resume_extraction_preserves_project_paragraphs(self):
        document = self.app_module.docx.Document()
        document.add_paragraph("Projects")
        document.add_paragraph("Revenue dashboard built with Python and SQL")
        stream = io.BytesIO()
        document.save(stream)
        stream.seek(0)
        upload = FileStorage(stream=stream, filename="resume.docx")
        extracted = self.app_module._read_uploaded_resume(upload)
        self.assertIn("Projects\nRevenue dashboard built with Python and SQL", extracted)

    def test_saved_report_distinguishes_no_resume_details_from_ai_failure(self):
        self.signup_and_login()
        report_result = {
            "matched_skills": [], "missing_skills": [], "recommendations": [],
            "interview_questions": [], "resume_improvements": [],
            "interview_prep": {"technical_questions": [], "hr_questions": []},
            "role_specific_questions": [], "resume_project_questions": [],
            "resume_project_questions_status": "no_supported_details",
            "analysis_mode": "groq", "analysis_source": "hybrid",
            "enhancement_state": "complete", "ai_status": "Groq provided personalized AI enhancements.",
            "personalized_explanation": None, "learning_roadmap": [],
            "ats_score": None, "recognized_skill_count": 0, "score_limited": False,
            "score_explanation": "No recognized skills were found.",
        }
        report = Reports(1, "Resume without projects", json.dumps(report_result))
        FakeStore.reports.append(report)
        self.app_module._analysis_jobs[report.id] = "complete"
        response = self.client.get(f"/dashboard?report_id={report.id}")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"did not identify resume-supported project, work, or achievement details", response.data)
        self.assertNotIn(b"or this section was unavailable", response.data)


    def test_mock_interview_route_persists_and_labels_deterministic_fallback_question(self):
        self.signup_and_login()
        token = self.interview_csrf()
        fallback = {
            "question": "How would you apply SQL to a data analyst task?",
            "category": "Technical", "difficulty": "Medium", "expected_topics": ["SQL"],
            "source": "deterministic_fallback", "fallback_reason": "timeout",
        }
        with patch.object(self.app_module, "generate_question", return_value=fallback):
            started = self.client.post("/mock-interview", data={
                "csrf_token": token, "role": "Data Analyst", "job_description": "SQL", "interview_type": "technical",
            })
        page = self.client.get(started.location)
        self.assertIn(b"Groq timed out while generating this question", page.data)
        persisted = json.loads(FakeStore.interview_sessions[0].state)
        self.assertEqual(persisted["questions"][0], fallback["question"])
        self.assertEqual(persisted["question_metadata"][0]["expected_topics"], ["SQL"])
        self.assertEqual(persisted["question_metadata"][0]["source"], "deterministic_fallback")

    def test_legacy_interview_snapshot_is_readable_and_score_is_scaled_for_updated_ui(self):
        self.signup_and_login()
        old_state = {
            "id": "legacy-session", "user_id": 1, "role": "Analyst", "job_description": "SQL",
            "resume_text": "", "interview_type": "technical", "questions": ["How do you use SQL joins?"],
            "current_index": 0, "answer": "I match keys.", "evaluation": {
                "score": 8, "good": ["Clear answer"], "missing": ["Mention validation"],
                "sample_answer": "Describe the join keys and validate the result rows.", "tip": "Name a row count check.",
            }, "history": [], "finished": False, "busy": False, "busy_since": None,
            "last_error": None, "created_at": 1,
        }
        FakeStore.interview_sessions.append(MockInterviewSession("legacy-session", 1, json.dumps(old_state)))
        page = self.client.get("/mock-interview/legacy-session")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"80<span>/100</span>", page.data)
        self.assertIn(b"How do you use SQL joins?", page.data)
        self.assertNotIn(b"Score breakdown", page.data)
        self.assertEqual(self.app_module._mock_interviews["legacy-session"]["evaluation"]["score_breakdown"], [])


class AiTests(unittest.TestCase):
    def _valid_coach_payload(self):
        return {
            "personalized_explanation": "Python appears in the resume and is relevant to the role.",
            "resume_improvements": [
                {
                    "priority": f"Priority {number + 1}",
                    "improvement": f"Actionable suggestion {number + 1}.",
                    "evidence_quote": "Python developer" if number == 0 else "",
                    "suggested_bullet": "Built services using Python." if number == 0 else "",
                }
                for number in range(5)
            ],
            "interview_prep": {
                "guide": {
                    "role_preparation": "Prepare examples grounded in your resume for this target role.",
                    "topics_to_revise": [f"Topic {index}" for index in range(4)],
                    "preparation_priorities": [f"Priority {index}" for index in range(3)],
                },
                "technical_questions": [
                    {"question": f"Technical question {number + 1}?", "sample_answer": "Use an honest example from the resume.", "evaluates": "Role knowledge."}
                    for number in range(10)
                ],
                "hr_questions": [
                    {"question": f"HR question {number + 1}?", "sample_answer": "Use a truthful, specific example.", "evaluates": "Communication."}
                    for number in range(8)
                ],
            },
            "role_specific_questions": [
                {"question": f"Role question {index}?", "answer_points": ["Describe the approach", "Relate it to the role"]}
                for index in range(8)
            ],
            "resume_project_questions": [
                {"question": "How did you use Python?", "sample_answer": "Describe only resume-supported work.", "evaluates": "Evidence and clarity."}
            ],
        }

    def _mock_ollama_response(self, content):
        response = Mock()
        response.read.return_value = json.dumps(
            {
                "message": {"role": "assistant", "content": content},
                "done": True,
                "total_duration": 2_400_000_000,
                "prompt_eval_duration": 300_000_000,
                "eval_duration": 1_600_000_000,
                "load_duration": 400_000_000,
                "eval_count": 37,
            }
        ).encode("utf-8")
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        return response

    def _mock_groq_module(self, content=None, error=None):
        client = Mock()
        if error is not None:
            client.chat.completions.create.side_effect = error
        else:
            client.chat.completions.create.return_value = SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                usage=SimpleNamespace(completion_tokens=412),
            )
        return SimpleNamespace(Groq=Mock(return_value=client)), client

    def _mock_groq_sections(self, payload):
        client = Mock()

        def create(**kwargs):
            keys = set(kwargs["response_format"]["json_schema"]["schema"]["properties"])
            response = {key: payload[key] for key in keys if key in payload}
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(response)), finish_reason="stop")],
                usage=SimpleNamespace(completion_tokens=412),
            )

        client.chat.completions.create.side_effect = create
        return SimpleNamespace(Groq=Mock(return_value=client)), client

    def test_groq_success_uses_official_sdk_schema_and_configured_model(self):
        payload = self._valid_coach_payload()
        sdk, client = self._mock_groq_sections(payload)
        with patch.dict(sys.modules, {"groq": sdk}), patch.dict(os.environ, {
            "AI_PROVIDER": "groq", "GROQ_API_KEY": "test-key-only", "GROQ_MODEL": "openai/gpt-oss-20b",
            "AI_TIMEOUT_SECONDS": "45",
        }), self.assertLogs("ai", level="INFO") as logs:
            result = ai.analyze_resume_enhancements("Python developer", "Backend role", ["Python"], ["SQL"])
        self.assertEqual(len(result["resume_improvements"]), 5)
        self.assertEqual(len(result["interview_prep"]["technical_questions"]), 10)
        self.assertEqual(len(result["interview_prep"]["hr_questions"]), 8)
        self.assertEqual(len(result["role_specific_questions"]), 8)
        self.assertEqual(len(result["resume_project_questions"]), 1)
        self.assertEqual(len(result["interview_prep"]["guide"]["topics_to_revise"]), 4)
        self.assertEqual(sdk.Groq.call_count, 3)
        timeout = sdk.Groq.call_args.kwargs["timeout"]
        self.assertEqual(timeout.connect, 5)
        self.assertEqual(timeout.read, 45)
        sdk.Groq.assert_any_call(api_key="test-key-only", timeout=timeout, max_retries=0)
        self.assertEqual(client.chat.completions.create.call_count, 3)
        args = client.chat.completions.create.call_args.kwargs
        self.assertEqual(args["model"], "openai/gpt-oss-20b")
        self.assertEqual(args["response_format"]["type"], "json_schema")
        self.assertTrue(args["response_format"]["json_schema"]["strict"])
        self.assertIn(args["max_completion_tokens"], {ai.GROQ_RESUME_OUTPUT_TOKENS, ai.GROQ_PREP_OUTPUT_TOKENS, ai.GROQ_ROLE_OUTPUT_TOKENS})
        self.assertIn("Backend role", args["messages"][1]["content"])
        diagnostic_lines = " ".join(logs.output)
        self.assertIn("generated_tokens=412", diagnostic_lines)
        self.assertNotIn("test-key-only", diagnostic_lines)
        self.assertNotIn("Python developer", diagnostic_lines)

    def test_role_questions_use_job_context_and_project_prompt_retains_resume_paragraphs(self):
        payload = self._valid_coach_payload()
        sdk, client = self._mock_groq_sections(payload)
        resume = "Experience:\nNorthwind Analytics\nProjects:\nBuilt a sales dashboard using Python and SQL."
        job = "Data analyst role:\nOwn SQL reporting and stakeholder insights."
        with patch.dict(sys.modules, {"groq": sdk}), patch.dict(os.environ, {
            "AI_PROVIDER": "groq", "GROQ_API_KEY": "unit-test-key",
        }), patch.object(ai.time, "sleep"):
            result = ai.analyze_resume_enhancements(resume, job, ["Python"], ["SQL"])
        role_call = next(
            call.kwargs for call in client.chat.completions.create.call_args_list
            if "role_specific_questions" in call.kwargs["response_format"]["json_schema"]["schema"]["properties"]
        )
        role_prompt = role_call["messages"][1]["content"]
        self.assertIn("Data analyst role", role_prompt)
        self.assertIn("Own SQL reporting", role_prompt)
        self.assertIn(r"Projects:\nBuilt a sales dashboard", role_prompt)
        self.assertIn("job description alone is sufficient", role_prompt)
        self.assertEqual(len(result["role_specific_questions"]), 8)
        self.assertEqual(result["resume_project_questions_status"], "generated")

    def test_empty_or_invalid_project_list_does_not_discard_valid_role_questions(self):
        payload = self._valid_coach_payload()
        payload["resume_project_questions"] = []
        result = ai._validate_role_section(payload)
        self.assertEqual(len(result["role_specific_questions"]), 8)
        self.assertEqual(result["resume_project_questions"], [])
        self.assertEqual(result["resume_project_questions_status"], "no_supported_details")

        payload["resume_project_questions"] = [{"question": "missing answer details"}]
        result = ai._validate_role_section(payload)
        self.assertEqual(len(result["role_specific_questions"]), 8)
        self.assertNotIn("resume_project_questions", result)
        self.assertIn("resume_project_questions", result["failed_sections"])

    def test_long_groq_resume_is_not_blindly_truncated_and_ollama_limit_is_explicit(self):
        payload = self._valid_coach_payload()
        sdk, client = self._mock_groq_sections(payload)
        resume = ("Summary: analytics professional.\n" + ("Relevant background. " * 500) +
                  "\nProjects:\nBuilt a named revenue dashboard using Python.")
        with patch.dict(sys.modules, {"groq": sdk}), patch.dict(os.environ, {
            "AI_PROVIDER": "groq", "GROQ_API_KEY": "unit-test-key",
        }), patch.object(ai.time, "sleep"):
            result = ai.analyze_resume_enhancements(resume, "Data analyst role", [], [])
        self.assertEqual(len(result["role_specific_questions"]), 8)
        self.assertTrue(any("named revenue dashboard" in call.kwargs["messages"][1]["content"]
                            for call in client.chat.completions.create.call_args_list))
        with self.assertRaisesRegex(ValueError, "No text was truncated"):
            ai.analyze_resume_enhancements(resume, "Data analyst role", [], [], provider="ollama")

    def test_groq_transient_rate_limit_retries_once_and_quota_does_not_retry(self):
        payload = self._valid_coach_payload()
        sdk, client = self._mock_groq_sections(payload)
        original_create = client.chat.completions.create.side_effect
        calls = {"count": 0}

        def rate_limit_once(**kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                raise type("RateLimitError", (Exception,), {"status_code": 429})("temporary")
            return original_create(**kwargs)

        client.chat.completions.create.side_effect = rate_limit_once
        with patch.dict(sys.modules, {"groq": sdk}), patch.dict(os.environ, {
            "AI_PROVIDER": "groq", "GROQ_API_KEY": "unit-test-key",
        }), patch.object(ai.time, "sleep") as sleep:
            result = ai.analyze_resume_enhancements("Project: sales dashboard", "Data analyst role", [], [])
        self.assertEqual(len(result["role_specific_questions"]), 8)
        self.assertEqual(calls["count"], 4)
        sleep.assert_called_once_with(0.5)

        quota_error = type("RateLimitError", (Exception,), {
            "status_code": 429, "body": {"error": "insufficient_quota"},
        })("quota")
        quota_sdk, quota_client = self._mock_groq_module(error=quota_error)
        with patch.dict(sys.modules, {"groq": quota_sdk}), patch.dict(os.environ, {
            "AI_PROVIDER": "groq", "GROQ_API_KEY": "unit-test-key",
        }), patch.object(ai.time, "sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "quota"):
                ai.analyze_resume_enhancements("Python", "Data analyst", [], [])
        self.assertEqual(quota_client.chat.completions.create.call_count, 3)
        sleep.assert_not_called()

    def test_groq_partial_sections_survive_when_one_section_is_truncated_or_fails(self):
        payload = self._valid_coach_payload()
        sdk, client = self._mock_groq_sections(payload)
        original_create = client.chat.completions.create.side_effect

        def partial_create(**kwargs):
            keys = set(kwargs["response_format"]["json_schema"]["schema"]["properties"])
            if "role_specific_questions" in keys:
                raise type("RateLimitError", (Exception,), {"status_code": 429})("rate limited")
            return original_create(**kwargs)

        client.chat.completions.create.side_effect = partial_create
        with patch.dict(sys.modules, {"groq": sdk}), patch.dict(os.environ, {
            "AI_PROVIDER": "groq", "GROQ_API_KEY": "unit-test-key",
        }), self.assertLogs("ai", level="WARNING"):
            result = ai.analyze_resume_enhancements("Python developer", "Backend role", ["Python"], ["SQL"])
        self.assertEqual(len(result["resume_improvements"]), 5)
        self.assertEqual(len(result["interview_prep"]["technical_questions"]), 10)
        self.assertEqual(result.get("role_specific_questions", []), [])
        self.assertIn("role_and_resume_questions", result["failed_sections"])

    def test_groq_request_detects_truncated_output_without_treating_it_as_success(self):
        sdk, client = self._mock_groq_module(json.dumps({"ok": True}))
        client.chat.completions.create.return_value.choices[0].finish_reason = "length"
        with patch.dict(sys.modules, {"groq": sdk}), patch.dict(os.environ, {
            "AI_PROVIDER": "groq", "GROQ_API_KEY": "unit-test-key",
        }), self.assertLogs("ai", level="WARNING") as logs:
            with self.assertRaisesRegex(ValueError, "truncated"):
                ai.groq_json_response("system", "prompt", {"type": "object"})
        self.assertIn("error_category=truncated_response", logs.output[0])

    def test_groq_key_is_trimmed_for_sdk_and_diagnostics_never_log_key_material(self):
        sdk, client = self._mock_groq_sections(self._valid_coach_payload())
        key_value = "  \"unit-test-secret-value\"  "
        with patch.dict(sys.modules, {"groq": sdk}), patch.dict(os.environ, {
            "AI_PROVIDER": "groq", "GROQ_API_KEY": key_value,
        }), self.assertLogs("ai", level="INFO") as logs:
            ai.analyze_resume_enhancements("Python developer", "Backend role", [], [])
        self.assertEqual(sdk.Groq.call_args.kwargs["api_key"], "unit-test-secret-value")
        diagnostic_lines = " ".join(logs.output)
        self.assertIn("key_configured=True", diagnostic_lines)
        self.assertIn("key_nonempty=True", diagnostic_lines)
        self.assertIn("surrounding_whitespace=True", diagnostic_lines)
        self.assertIn("wrapped_in_quotes=True", diagnostic_lines)
        self.assertNotIn("unit-test-secret-value", diagnostic_lines)

    def test_mock_interview_authentication_error_is_categorized_safely(self):
        sdk, client = self._mock_groq_module()
        client.chat.completions.create.side_effect = type("AuthenticationError", (Exception,), {})("secret must not leak")
        with patch.dict(sys.modules, {"groq": sdk}), patch.dict(os.environ, {
            "AI_PROVIDER": "groq", "GROQ_API_KEY": "unit-test-secret-value",
        }), self.assertLogs("ai", level="WARNING") as logs:
            with self.assertRaisesRegex(RuntimeError, "rejected the API key"):
                ai.groq_json_response("system", "private prompt", {"type": "object"})
        self.assertIn("category=authentication", logs.output[0])
        self.assertNotIn("unit-test-secret-value", logs.output[0])
        self.assertNotIn("private prompt", logs.output[0])

        model_error = type("NotFoundError", (Exception,), {"status_code": 404})("model unavailable")
        sdk, client = self._mock_groq_module()
        client.chat.completions.create.side_effect = model_error
        with patch.dict(sys.modules, {"groq": sdk}), patch.dict(os.environ, {
            "AI_PROVIDER": "groq", "GROQ_API_KEY": "unit-test-secret-value",
        }), self.assertLogs("ai", level="WARNING") as logs:
            with self.assertRaisesRegex(RuntimeError, "model.*not found"):
                ai.groq_json_response("system", "private prompt", {"type": "object"})
        self.assertIn("category=model_not_found", logs.output[0])
        self.assertNotIn("unit-test-secret-value", logs.output[0])
        self.assertNotIn("private prompt", logs.output[0])

    def test_mock_interview_groq_400_logs_safe_provider_error_and_redacts_inputs(self):
        error = type("BadRequestError", (Exception,), {})("sdk exception")
        error.status_code = 400
        provider_detail = "Additional safe diagnostic detail " * 20
        error.body = {"error": {
            "message": "/ideal_answer_parts/3 does not validate; missing properties: 'source_quote'. Near private candidate sentence and unit-test-key-material " + provider_detail,
            "type": "invalid_request_error", "code": "json_validate_failed",
        }}
        sdk, _ = self._mock_groq_module(error=error)
        with patch.dict(sys.modules, {"groq": sdk}), patch.dict(os.environ, {
            "AI_PROVIDER": "groq", "GROQ_API_KEY": "unit-test-key-material", "GROQ_MODEL": "openai/gpt-oss-20b",
        }), self.assertLogs("ai", level="WARNING") as logs:
            with self.assertRaisesRegex(RuntimeError, "rejected the model or request parameters"):
                ai.groq_json_response(
                    "system", "private candidate sentence", {"type": "object"},
                    sensitive_values=("private candidate sentence",),
                    stage="answer_evaluation",
                )
        line = " ".join(logs.output)
        self.assertIn("feature=mock_interview", line)
        self.assertIn("request_stage=answer_evaluation", line)
        self.assertIn("model=openai/gpt-oss-20b", line)
        self.assertIn("http_status=400", line)
        self.assertIn("provider_error_type=invalid_request_error", line)
        self.assertIn("provider_error_code=json_validate_failed", line)
        self.assertIn("missing properties", line)
        self.assertIn("source_quote", line)
        self.assertIn(provider_detail.strip(), line)
        self.assertNotIn("private candidate sentence", line)
        self.assertNotIn("unit-test-key-material", line)

    def test_mock_interview_groq_request_uses_supported_parameters_and_schema(self):
        sdk, client = self._mock_groq_module(json.dumps({
            "question": "How would you validate a SQL query result?", "category": "Technical",
            "difficulty": "Medium", "expected_topics": ["SQL", "validation"],
            "resume_evidence": "Built SQL reports",
        }))
        with patch.dict(sys.modules, {"groq": sdk}), patch.dict(os.environ, {
            "AI_PROVIDER": "groq", "GROQ_API_KEY": "unit-test-key", "GROQ_MODEL": "openai/gpt-oss-20b",
        }):
            question = mock_interview_service.generate_question(
                "Data Analyst", "Requires SQL", "Built SQL reports", "technical", 1, [],
            )
        self.assertIn("validate a SQL query", question["question"])
        self.assertEqual(question["source"], "groq")
        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], "openai/gpt-oss-20b")
        self.assertEqual(request["temperature"], 0.2)
        self.assertEqual(request["max_completion_tokens"], 350)
        self.assertEqual(request["reasoning_effort"], "low")
        self.assertIs(request["include_reasoning"], False)
        self.assertNotIn("reasoning_format", request)
        self.assertEqual([item["role"] for item in request["messages"]], ["system", "user"])
        self.assertNotIn("presence_penalty", request)
        self.assertNotIn("frequency_penalty", request)
        self.assertEqual(request["response_format"]["json_schema"]["strict"], True)

        def schema_keywords(value):
            if isinstance(value, dict):
                return set(value).union(*(schema_keywords(child) for child in value.values()))
            if isinstance(value, list):
                return set().union(*(schema_keywords(child) for child in value))
            return set()

        unsupported = {"minLength", "maxLength", "minItems", "maxItems"}
        self.assertFalse(schema_keywords(request["response_format"]["json_schema"]["schema"]) & unsupported)

        answer = "I would compare the output counts and inspect nulls."
        feedback = {
            "answer_assessment": "relevant",
            "score_breakdown": [
                {"name": name, "score": 82, "weight": weight, "reason": "The answer is sound and could add one more detail."}
                for name, weight in mock_interview_service.EVALUATION_RUBRICS["Technical"]
            ],
            "correctness": "The response describes a useful validation approach.",
            "strengths": [{"criterion": "Technical correctness", "evidence_quote": answer}],
            "improvements": ["Explain how those checks identify a mismatch."],
            "ideal_answer_parts": [
                {"kind": "guidance", "text": "State the expected row count, then compare counts and inspect nulls.", "source_quote": ""},
                {"kind": "resume_fact", "text": "Built SQL reports", "source_quote": "Built SQL reports"},
                {"kind": "placeholder", "text": "[Add a result only if you can verify it.]", "source_quote": ""},
            ],
            "feedback": "Name the exact check you would perform.",
            "answer_evidence": [answer],
            "resume_evidence": [{"quote": "Built SQL reports", "relevance_reason": "SQL reports relate to query validation."}],
        }
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(feedback)), finish_reason="stop")],
            usage=SimpleNamespace(completion_tokens=50),
        )
        with patch.dict(sys.modules, {"groq": sdk}), patch.dict(os.environ, {
            "AI_PROVIDER": "groq", "GROQ_API_KEY": "unit-test-key", "GROQ_MODEL": "openai/gpt-oss-20b",
        }):
            evaluated = mock_interview_service.evaluate_answer(
                "Data Analyst", "Requires SQL", "Built SQL reports", "How would you validate a SQL query result?",
                answer,
            )
        self.assertEqual(evaluated["score"], 82)
        self.assertEqual(evaluated["score_breakdown"][0]["weight"], 40)
        evaluation_request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(evaluation_request["max_completion_tokens"], 1100)
        self.assertIs(evaluation_request["include_reasoning"], False)
        self.assertNotIn("reasoning_format", evaluation_request)
        self.assertFalse(schema_keywords(evaluation_request["response_format"]["json_schema"]["schema"]) & unsupported)
        ideal_item_schema = evaluation_request["response_format"]["json_schema"]["schema"]["properties"]["ideal_answer_parts"]["items"]
        self.assertEqual(set(ideal_item_schema["required"]), {"kind", "text", "source_quote"})
        self.assertNotIn("score", evaluation_request["response_format"]["json_schema"]["schema"]["required"])
        self.assertIn("score_breakdown", evaluation_request["response_format"]["json_schema"]["schema"]["required"])

    def test_mock_interview_refusal_and_unexpected_finish_reason_are_rejected(self):
        for message, finish_reason, expected in (
            (SimpleNamespace(content="", refusal="not appropriate"), "stop", "declined"),
            (SimpleNamespace(content='{"question":"ok"}', refusal=None), "content_filter", "incomplete"),
        ):
            with self.subTest(finish_reason=finish_reason):
                sdk, client = self._mock_groq_module()
                client.chat.completions.create.return_value = SimpleNamespace(
                    choices=[SimpleNamespace(message=message, finish_reason=finish_reason)],
                    usage=SimpleNamespace(completion_tokens=2),
                )
                with patch.dict(sys.modules, {"groq": sdk}), patch.dict(os.environ, {
                    "AI_PROVIDER": "groq", "GROQ_API_KEY": "offline-test-key",
                }):
                    with self.assertRaisesRegex(ValueError, expected):
                        ai.groq_json_response("system", "private interview prompt", mock_interview_service.QUESTION_SCHEMA)

    def test_mock_question_empty_malformed_and_missing_json_fields_fall_back_after_one_retry(self):
        responses = ("", "not JSON", json.dumps({"question": "Question without metadata."}))
        for content in responses:
            with self.subTest(content=content):
                sdk, client = self._mock_groq_module(content)
                with patch.dict(sys.modules, {"groq": sdk}), patch.dict(os.environ, {
                    "AI_PROVIDER": "groq", "GROQ_API_KEY": "offline-test-key",
                }):
                    result = mock_interview_service.generate_question(
                        "Data Analyst", "Requires SQL", "Used SQL", "technical", 1, [],
                    )
                self.assertEqual(client.chat.completions.create.call_count, 2)
                self.assertEqual(result["source"], "deterministic_fallback")
                self.assertEqual(result["fallback_reason"], "invalid_response")

    def test_mock_interview_timeout_can_be_configured_separately(self):
        with patch.dict(os.environ, {
            "GROQ_CONNECT_TIMEOUT_SECONDS": "4", "GROQ_READ_TIMEOUT_SECONDS": "35",
            "GROQ_MOCK_INTERVIEW_CONNECT_TIMEOUT_SECONDS": "2",
            "GROQ_MOCK_INTERVIEW_READ_TIMEOUT_SECONDS": "28",
        }):
            timeout, connect, read = ai._configured_groq_timeout("mock_interview")
        self.assertEqual((connect, read), (2, 28))
        self.assertEqual(timeout.connect, 2)
        self.assertEqual(timeout.read, 28)

    def test_groq_mock_interview_error_text_matches_action_state(self):
        with patch.dict(os.environ, {"AI_PROVIDER": "groq"}), patch.object(
            ai, "_request_groq", side_effect=RuntimeError("Groq rejected the request."),
        ):
            with self.assertRaisesRegex(RuntimeError, "Please retry the request") as start_error:
                ai.groq_json_response("system", "question prompt", {"type": "object"})
            self.assertNotIn("answer is saved", str(start_error.exception))
            with self.assertRaisesRegex(RuntimeError, "answer is saved for retry"):
                ai.groq_json_response(
                    "system", "evaluation prompt", {"type": "object"}, answer_saved_for_retry=True,
                )

    def test_groq_provider_failures_are_safe_and_do_not_call_ollama(self):
        scenarios = (
            ("AuthenticationError", "rejected the API key"),
            ("RateLimitError", "rate limit"),
            ("APITimeoutError", "timed out"),
            ("APIConnectionError", "connect to Groq"),
        )
        for exception_name, expected_message in scenarios:
            with self.subTest(exception=exception_name):
                exc = type(exception_name, (Exception,), {})("safe mock failure")
                sdk, _ = self._mock_groq_module(error=exc)
                with patch.dict(sys.modules, {"groq": sdk}), patch.dict(os.environ, {
                    "AI_PROVIDER": "groq", "GROQ_API_KEY": "unit-test-key",
                }), patch.object(ai, "urlopen") as ollama_call:
                    with self.assertRaisesRegex(RuntimeError, expected_message):
                        ai.analyze_resume_enhancements("Python developer", "Backend role", [], [])
                ollama_call.assert_not_called()

    def test_groq_malformed_structured_response_and_missing_key_fail_honestly(self):
        sdk, _ = self._mock_groq_module("not JSON")
        with patch.dict(sys.modules, {"groq": sdk}), patch.dict(os.environ, {
            "AI_PROVIDER": "groq", "GROQ_API_KEY": "unit-test-key",
        }), self.assertLogs("ai", level="WARNING"):
            with self.assertRaisesRegex(ValueError, "invalid or incomplete structured JSON"):
                ai.analyze_resume_enhancements("Python developer", "Backend role", [], [])
        incomplete_sdk, _ = self._mock_groq_module(json.dumps({"personalized_explanation": "Only one field."}))
        with patch.dict(sys.modules, {"groq": incomplete_sdk}), patch.dict(os.environ, {
            "AI_PROVIDER": "groq", "GROQ_API_KEY": "unit-test-key",
        }), self.assertRaisesRegex(ValueError, "invalid or incomplete structured JSON"):
            ai.analyze_resume_enhancements("Python developer", "Backend role", [], [])
        with patch.dict(os.environ, {"AI_PROVIDER": "groq"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "GROQ_API_KEY is missing or empty"):
                ai.analyze_resume_enhancements("Python developer", "Backend role", [], [])

    def test_ollama_response_is_mocked_validated_and_uses_job_description(self):
        expected = self._valid_coach_payload()
        mock_urlopen = Mock(return_value=self._mock_ollama_response(json.dumps(expected)))
        with patch.object(ai, "urlopen", mock_urlopen), self.assertLogs("ai", level="INFO") as logs:
            result = ai.analyze_resume_enhancements("Python developer", "Backend    role", ["Python"], ["SQL"], provider="ollama")
        self.assertEqual(len(result["prioritized_recommendations"]), 5)
        self.assertEqual(len(result["interview_questions"]), 3)
        self.assertEqual(len(result["resume_improvements"]), 5)
        self.assertEqual(len(result["interview_prep"]["technical_questions"]), 10)
        self.assertEqual(len(result["interview_prep"]["hr_questions"]), 8)
        self.assertIn("request_elapsed_ms=", logs.output[0])
        self.assertIn("load_duration_ms=400", logs.output[0])
        self.assertIn("prompt_eval_duration_ms=300", logs.output[0])
        self.assertIn("eval_duration_ms=1600", logs.output[0])
        self.assertIn("generated_tokens=37", logs.output[0])
        self.assertIn("total_duration_ms=2400", logs.output[0])
        self.assertNotIn("Python", logs.output[0])
        mock_urlopen.assert_called_once()
        request = mock_urlopen.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(request.full_url, "http://localhost:11434/api/chat")
        self.assertEqual(payload["model"], "llama3.2:1b")
        self.assertEqual(payload["keep_alive"], "10m")
        self.assertEqual(payload["options"]["num_ctx"], 4096)
        self.assertEqual(payload["options"]["num_predict"], 1800)
        self.assertEqual(payload["format"]["properties"]["resume_improvements"]["minItems"], 5)
        self.assertIn("Backend role", payload["messages"][1]["content"])
        self.assertIn("Python developer", payload["messages"][1]["content"])
        self.assertIn('"Python"', payload["messages"][1]["content"])
        self.assertIn('"SQL"', payload["messages"][1]["content"])
        self.assertIn("exactly 10", payload["messages"][1]["content"])
        self.assertIn("prompt_chars=", logs.output[0])
        self.assertEqual(mock_urlopen.call_args.kwargs["timeout"], ai.REQUEST_TIMEOUT_SECONDS)

    def test_connection_failure_and_missing_model_have_helpful_errors(self):
        with patch.object(ai, "urlopen", side_effect=URLError("connection refused")):
            with self.assertRaisesRegex(RuntimeError, "Could not reach Ollama"):
                ai.analyze_resume_enhancements("Python developer", "Target role", [], [], provider="ollama")
        with patch.object(ai, "urlopen", side_effect=TimeoutError()), self.assertLogs("ai", level="INFO") as timeout_logs:
            with self.assertRaisesRegex(RuntimeError, "timeout"):
                ai.analyze_resume_enhancements("Python developer", "Target role", [], [], provider="ollama")
        self.assertIn("error_category=timeout", timeout_logs.output[0])

        not_found = HTTPError(
            ai.OLLAMA_CHAT_URL,
            404,
            "not found",
            hdrs=None,
            fp=io.BytesIO(b'{"error":"model not found"}'),
        )
        with patch.object(ai, "urlopen", side_effect=not_found):
            with self.assertLogs("ai", level="INFO") as model_logs, self.assertRaisesRegex(RuntimeError, "ollama pull llama3.2:1b"):
                ai.analyze_resume_enhancements("Python developer", "Target role", [], [], provider="ollama")
        self.assertIn("http_status=404", model_logs.output[0])
        self.assertIn("error_category=model_not_found", model_logs.output[0])

    def test_timeout_configuration_is_bounded(self):
        with patch.dict(os.environ, {"OLLAMA_TIMEOUT_SECONDS": "999"}):
            self.assertEqual(ai._configured_timeout(), 90)
        with patch.dict(os.environ, {"OLLAMA_TIMEOUT_SECONDS": "invalid"}):
            self.assertEqual(ai._configured_timeout(), ai.DEFAULT_REQUEST_TIMEOUT_SECONDS)
        with patch.dict(os.environ, {"GROQ_CONNECT_TIMEOUT_SECONDS": "999", "GROQ_READ_TIMEOUT_SECONDS": "999"}):
            timeout, connect_seconds, read_seconds = ai._configured_groq_timeout()
            self.assertEqual((connect_seconds, read_seconds), (90, 90))
            self.assertEqual((timeout.connect, timeout.read), (90, 90))

    def test_invalid_model_json_and_empty_inputs_fail_without_fake_results(self):
        with patch.object(ai, "urlopen", return_value=self._mock_ollama_response("not json")):
            with self.assertRaisesRegex(ValueError, "invalid enhancement JSON"):
                ai.analyze_resume_enhancements("Python developer", "Target role", [], [], provider="ollama")
        with self.assertRaisesRegex(ValueError, "target role"):
            ai.analyze_resume_enhancements("Python developer", "", [], [], provider="ollama")
        with self.assertRaisesRegex(ValueError, "resume text"):
            ai.analyze_resume_enhancements("", "Target role", [], [], provider="ollama")

    def test_missing_metrics_are_logged_safely(self):
        response = Mock()
        response.read.return_value = json.dumps(
            {"message": {"content": json.dumps(self._valid_coach_payload())}}
        ).encode("utf-8")
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        with patch.object(ai, "urlopen", return_value=response), self.assertLogs("ai", level="INFO") as logs:
            ai.analyze_resume_enhancements("Python developer", "Target role", [], [], provider="ollama")
        self.assertIn("prompt_eval_duration_ms=unavailable", logs.output[0])
        self.assertIn("generated_tokens=unavailable", logs.output[0])


if __name__ == "__main__":
    unittest.main()

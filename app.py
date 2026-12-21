import json
import logging
import os
import re
import secrets
import threading
import time
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from collections import deque

import docx
import PyPDF2
from flask import Flask, jsonify, redirect, render_template, request, session, url_for
from markupsafe import escape
from sqlalchemy.exc import SQLAlchemyError
from werkzeug.security import check_password_hash, generate_password_hash

from db import (
    Base,
    DatabaseUnavailable,
    SessionLocal,
    database_failure_category,
    database_retry_active,
    ensure_schema_initialized,
    record_database_failure,
    database_unavailable_message,
)
from analysis_service import DEFAULT_ANALYSIS_MODE, analyze_resume, apply_ai_enhancements
from ai import get_ai_provider
from mock_interview_service import evaluate_answer, generate_question
import models  # Register models with Base before create_all.

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = Flask(__name__)
_PASSWORD_HASH_PREFIX = "wz1$"
_MIN_PASSWORD_LENGTH = 6


def _encode_password(password):
    """Store a versioned Werkzeug hash; the marker distinguishes it from legacy plaintext."""
    return _PASSWORD_HASH_PREFIX + generate_password_hash(password)


def _verify_stored_password(stored_password, submitted_password):
    """Verify versioned hashes or compare a legacy plaintext value safely."""
    if not isinstance(stored_password, str):
        return False, False
    if stored_password.startswith(_PASSWORD_HASH_PREFIX):
        try:
            return check_password_hash(stored_password[len(_PASSWORD_HASH_PREFIX):], submitted_password), False
        except (TypeError, ValueError):
            # A malformed versioned hash is never reinterpreted as a plaintext password.
            return False, False
    return secrets.compare_digest(stored_password, submitted_password), True


def _configure_session_security(flask_app, environ=None):
    """Configure Flask signing and cookie settings from the process environment."""
    values = os.environ if environ is None else environ
    production = any(
        str(values.get(name, "")).strip().casefold() in {"production", "prod"}
        for name in ("APP_ENV", "FLASK_ENV")
    )
    secret_key = values.get("SECRET_KEY")
    if not isinstance(secret_key, str) or not secret_key.strip():
        if production:
            raise RuntimeError("SECRET_KEY must be configured before starting Flask in production.")
        raise RuntimeError("SECRET_KEY must be configured before starting Flask, including local development.")

    flask_app.config.update(
        SECRET_KEY=secret_key.strip(),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=production,
    )


_configure_session_security(app)


@app.context_processor
def inject_template_defaults():
    return {"current_year": datetime.now().year}

# Schema initialization is delayed until the first route that needs TiDB. This
# avoids making Flask import/startup fail just because DNS is temporarily down.

_analysis_token_lock = threading.Lock()
_used_analysis_tokens = set()
_analysis_token_order = deque()
_MAX_REMEMBERED_ANALYSIS_TOKENS = 4096
_analysis_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="career-analysis")
_analysis_jobs = {}
_analysis_job_lock = threading.Lock()
_mock_interview_lock = threading.RLock()
_mock_interviews = {}
_mock_interview_starting = set()
_last_analysis_context = {}
_MAX_INTERVIEW_SESSIONS = 256

_DATABASE_ENDPOINTS = {
    "signup", "login", "dashboard", "history", "history_detail", "report_enhancement_status",
    "retry_report_enhancement", "mock_interview_setup", "mock_interview_session", "mock_interview_history",
    "mock_interview_answer", "mock_interview_next", "mock_interview_finish",
}


def _database_unavailable_response(message=None):
    detail = escape(message or database_unavailable_message())
    return (
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>Database unavailable</title>"
        "<main><h1>Database temporarily unavailable</h1><p>" + detail +
        "</p><p>No successful save is being reported. Please retry shortly.</p></main></html>",
        503,
        {"Content-Type": "text/html; charset=utf-8", "Retry-After": "20"},
    )


def _database_save_error(fallback):
    return database_unavailable_message() if database_retry_active() else fallback


@app.before_request
def _prepare_database_for_route():
    endpoint = request.endpoint
    if endpoint not in _DATABASE_ENDPOINTS:
        return None
    if endpoint in {"signup", "login"} and request.method == "GET":
        return None
    if endpoint not in {"signup", "login"} and "user" not in session:
        return None
    if database_retry_active():
        return _database_unavailable_response()
    try:
        ensure_schema_initialized(Base.metadata)
    except DatabaseUnavailable as exc:
        app.logger.warning(
            "Database initialization unavailable error_category=%s",
            database_failure_category() or "connectivity_error",
        )
        return _database_unavailable_response(str(exc))
    return None


@app.errorhandler(SQLAlchemyError)
def _handle_database_error(error):
    category = record_database_failure(error)
    if category in {"dns_error", "connectivity_error"}:
        app.logger.warning("Database operation failed error_category=%s", category)
        return _database_unavailable_response()
    app.logger.error("Database operation failed error_category=database_error")
    return "Database operation failed. No successful save is being reported; please retry.", 500


@app.errorhandler(DatabaseUnavailable)
def _handle_database_unavailable(error):
    app.logger.warning("Database request unavailable error_category=%s", database_failure_category() or "connectivity_error")
    return _database_unavailable_response(str(error))


def _consume_analysis_token(token):
    """Reject accidental browser resubmits within this app process."""
    if not token:
        return False
    with _analysis_token_lock:
        if token in _used_analysis_tokens:
            return False
        _used_analysis_tokens.add(token)
        _analysis_token_order.append(token)
        if len(_analysis_token_order) > _MAX_REMEMBERED_ANALYSIS_TOKENS:
            _used_analysis_tokens.discard(_analysis_token_order.popleft())
        return True


def _with_skill_score(result):
    """Add a transparent skill-coverage estimate from the existing model fields."""
    matched = result.get("matched_skills", [])
    missing = result.get("missing_skills", [])
    matched_count = len(matched) if isinstance(matched, list) else 0
    missing_count = len(missing) if isinstance(missing, list) else 0
    total = matched_count + missing_count
    result["ats_score"] = round(matched_count / total * 100) if total else None
    result["recognized_skill_count"] = total
    result["score_limited"] = 0 < total < 5
    if total:
        limitation = (
            " Only a few job skills were recognized, so this percentage may not represent the full requirements."
            if total < 5 else ""
        )
        result["score_explanation"] = (
            f"{matched_count} of {total} recognized job-description skills appear in the resume "
            f"(matched ÷ recognized skills). This is a skill-coverage estimate, not an ATS vendor score.{limitation}"
        )
    else:
        result["score_explanation"] = (
            "No recognized skills were available for comparison, so skill coverage is unavailable. "
            "This is not an ATS vendor score."
        )
    return result


def _get_recent_reports(email, known_user_id=None):
    db = SessionLocal()
    try:
        user_id = known_user_id
        if user_id is None:
            user = db.query(models.User).filter_by(email=email).first()
            if user is None:
                return 0, []
            user_id = user.id
        query = db.query(models.Reports).filter_by(user_id=user_id)
        total_count = query.count()
        reports = query.order_by(models.Reports.id.desc()).limit(3).all()
        recent = []
        for report in reports:
            try:
                result = json.loads(report.result or "{}")
                if not isinstance(result, dict):
                    result = {}
            except (TypeError, json.JSONDecodeError):
                result = {}
            recent.append({
                "id": report.id,
                "resume_text": report.resume_text or "",
                "result": _with_skill_score(result) if result else {},
                "title": result.get("resume_title") or f"Resume analysis #{report.id}",
                "role": _report_role_title(result),
                "created_at": result.get("analysis_created_at") or "Date unavailable",
                "status": _report_status_label(result),
            })
        return total_count, recent
    finally:
        db.close()


def _compact_report_text(value, limit):
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def _report_role_title(result):
    """Return a concise role label; never use a long job description as the label."""
    if not isinstance(result, dict):
        return "Role details saved"
    title = " ".join(str(result.get("target_role_title") or "").split())
    if title:
        return _compact_report_text(title, 72)

    role = " ".join(str(result.get("role") or "").split())
    description = " ".join(str(result.get("target_job_description") or "").split())
    if role and role != description and len(role) <= 72 and not re.search(
        r"\b(responsibilities|requirements|qualifications|job description|role overview|we are looking for)\b",
        role,
        flags=re.IGNORECASE,
    ):
        return role

    source = description or role
    if not source:
        return "Role details saved"
    patterns = (
        r"(?:we are looking for|we're looking for|seeking|hiring)\s+(?:an?\s+)?([^,.]+?)(?=\s+(?:to|who|that|with|for)\b|[,.;]|$)",
        r"(?:job title|target role|position|role)\s*[:\-]\s*([^.;]{2,72})",
    )
    for pattern in patterns:
        match = re.search(pattern, source, flags=re.IGNORECASE)
        if match:
            candidate = " ".join(match.group(1).split()).strip(" :-–—")
            if candidate:
                return _compact_report_text(candidate, 72)
    heading = re.split(
        r"\s+(?:key\s+)?(?:responsibilities|requirements|qualifications)\b|\s+job description\b",
        source,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip(" :-–—")
    heading = re.sub(r"^(?:role overview|job overview|position overview)\s*[:\-]?\s*", "", heading, flags=re.IGNORECASE)
    if heading and len(heading) <= 72 and not re.match(r"^(?:we are|we're|the company|our team)\b", heading, flags=re.IGNORECASE):
        return heading
    return "Role details saved"


def _report_status_label(result):
    if not isinstance(result, dict):
        return "Analysis saved"
    state = result.get("enhancement_state")
    if state == "pending":
        return "AI career coaching in progress"
    if state == "failed":
        return "AI enhancements unavailable"
    if state == "partial":
        return "Some AI sections unavailable"
    if result.get("analysis_mode") == "local_only" or result.get("analysis_source") == "rule_based":
        return "Rule-based analysis"
    if state == "complete":
        return "Career-coach sections ready"
    return _compact_report_text(result.get("ai_status") or "Analysis saved", 60)


def _current_user_id():
    db = SessionLocal()
    try:
        user = db.query(models.User).filter_by(email=session.get("user")).first()
        return user.id if user else None
    finally:
        db.close()


def _interview_csrf_valid():
    return bool(session.get("interview_csrf") and secrets.compare_digest(
        request.form.get("csrf_token", ""), session["interview_csrf"]
    ))


def _analysis_csrf_valid():
    token = session.get("analysis_csrf", "")
    return bool(token and secrets.compare_digest(request.form.get("csrf_token", ""), token))


def _owned_interview(interview_id, user_id):
    state = _mock_interviews.get(interview_id)
    if state and state["user_id"] == user_id:
        _upgrade_interview_state(state)
        return state
    db = SessionLocal()
    try:
        record = db.query(models.MockInterviewSessions).filter_by(id=interview_id, user_id=user_id).first()
        if record is None:
            return None
        try:
            state = json.loads(record.state)
        except (TypeError, json.JSONDecodeError):
            return None
        if not isinstance(state, dict) or state.get("user_id") != user_id:
            return None
        _upgrade_interview_state(state)
        if state.get("busy") and time.time() - state.get("busy_since", 0) > 120:
            state["busy"] = False
            state["busy_since"] = None
            state["last_error"] = "The previous AI request did not finish. Your saved answer is ready to retry."
            try:
                _persist_interview(state)
            except Exception:
                app.logger.warning("Mock interview persistence error_category=recovery_save_failed")
        _mock_interviews[interview_id] = state
        return state
    finally:
        db.close()


def _upgrade_interview_state(state):
    """Read old JSON session snapshots without changing the SQL schema."""
    if state.get("evaluation_scale") == 100:
        return
    evaluations = []
    if state.get("evaluation"):
        evaluations.append(state["evaluation"])
    evaluations.extend(
        item["evaluation"] for item in state.get("history", [])
        if isinstance(item, dict) and item.get("evaluation")
    )
    for evaluation in evaluations:
        score = evaluation.get("score") if isinstance(evaluation, dict) else None
        if isinstance(score, (int, float)) and 0 <= score <= 10:
            evaluation["score"] = round(score * 10)
        if isinstance(evaluation, dict):
            evaluation.setdefault("score_breakdown", [])
            evaluation.setdefault("correctness", "Practice feedback from an earlier session.")
            evaluation.setdefault("strengths", evaluation.get("good", []))
            evaluation.setdefault("improvements", evaluation.get("missing", []))
            evaluation.setdefault("ideal_answer", evaluation.get("sample_answer", ""))
            evaluation.setdefault("feedback", evaluation.get("tip", ""))
    summary = state.get("summary")
    if isinstance(summary, dict):
        score = summary.get("average_score")
        if isinstance(score, (int, float)) and 0 <= score <= 10:
            summary["average_score"] = round(score * 10, 1)
    state["evaluation_scale"] = 100
    # Existing sessions have only question strings; expose metadata as unknown.
    state.setdefault("question_metadata", [None] * len(state.get("questions", [])))


def _question_text_and_metadata(result):
    """Support the structured service response and old string test/integration callers."""
    if isinstance(result, dict):
        question = result.get("question")
        if isinstance(question, str) and question.strip():
            metadata = {key: result.get(key) for key in (
                "category", "difficulty", "expected_topics", "resume_evidence", "source", "fallback_reason",
            )}
            return question.strip(), metadata
        raise ValueError("Question generation returned an invalid structured question.")
    if isinstance(result, str) and result.strip():
        return result.strip(), {"category": "Technical", "difficulty": "Medium", "expected_topics": [], "source": "legacy"}
    raise ValueError("Question generation returned an invalid structured question.")


def _latest_interview_context(user_id):
    """Prefer current in-process analysis data, then use this user's saved report."""
    context = dict(_last_analysis_context.get(user_id, {}))
    if context.get("resume_text"):
        return context
    db = SessionLocal()
    try:
        report = db.query(models.Reports).filter_by(user_id=user_id).order_by(models.Reports.id.desc()).first()
        if report is None:
            return context
        try:
            result = json.loads(report.result or "{}")
        except (TypeError, json.JSONDecodeError):
            result = {}
        if not isinstance(result, dict):
            result = {}
        return {
            "resume_text": report.resume_text or "",
            "role": result.get("target_job_description") or result.get("role") or "",
            "job_description": result.get("target_job_description") or result.get("role") or "",
        }
    except Exception:
        app.logger.info("Mock interview context lookup outcome=unavailable error_category=report_lookup_failed")
        return context
    finally:
        db.close()


def _normalize_evaluation(result):
    """Normalize legacy evaluation callers into the current persisted shape."""
    if not isinstance(result, dict):
        raise ValueError("The interview evaluation was invalid and was not saved.")
    if all(key in result for key in ("score", "correctness", "strengths", "improvements", "ideal_answer", "feedback")):
        normalized = dict(result)
        normalized.setdefault("score_breakdown", [])
        return normalized
    score = result.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 10:
        raise ValueError("The interview evaluation was invalid and was not saved.")
    normalized = {
        "score": round(score * 10),
        "correctness": result.get("correctness") or "Practice feedback based on your submitted answer.",
        "strengths": result.get("strengths", result.get("good", [])),
        "improvements": result.get("improvements", result.get("missing", [])),
        "ideal_answer": result.get("ideal_answer", result.get("sample_answer", "")),
        "feedback": result.get("feedback", result.get("tip", "")),
        "sample_answer_source": result.get("sample_answer_source", "personalize_outline"),
        "resume_evidence": result.get("resume_evidence", []),
        "score_breakdown": result.get("score_breakdown", []),
    }
    normalized.update({
        "good": normalized["strengths"], "missing": normalized["improvements"],
        "sample_answer": normalized["ideal_answer"], "tip": normalized["feedback"],
    })
    return normalized


def _persist_interview(state):
    """Commit the complete interview snapshot before or after each provider call."""
    state["last_activity_at"] = time.time()
    db = SessionLocal()
    try:
        record = db.query(models.MockInterviewSessions).filter_by(
            id=state["id"], user_id=state["user_id"]
        ).first()
        serialized = json.dumps(state)
        if record is None:
            db.add(models.MockInterviewSessions(
                id=state["id"], user_id=state["user_id"], state=serialized,
            ))
        else:
            record.state = serialized
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        category = record_database_failure(exc)
        if category in {"dns_error", "connectivity_error"}:
            raise DatabaseUnavailable(database_unavailable_message()) from None
        raise
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _load_report_result(report_id, user_id):
    db = SessionLocal()
    try:
        report = db.query(models.Reports).filter_by(id=report_id, user_id=user_id).first()
        if report is None:
            return None, None
        try:
            result = json.loads(report.result or "{}")
        except (TypeError, json.JSONDecodeError):
            result = {}
        if not isinstance(result, dict):
            result = {}
        return report, result
    finally:
        db.close()


def _run_report_enhancement(report_id, user_id, resume_text, job_description, provider):
    result = None
    try:
        _, result = _load_report_result(report_id, user_id)
        if result is None:
            with _analysis_job_lock:
                _analysis_jobs[report_id] = "failed"
            return
        result = apply_ai_enhancements(result, resume_text, job_description, provider)
        db = SessionLocal()
        try:
            report = db.query(models.Reports).filter_by(id=report_id, user_id=user_id).first()
            if report is None:
                return
            report.result = json.dumps(result)
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
        state = result.get("enhancement_state", "failed")
        with _analysis_job_lock:
            _analysis_jobs[report_id] = state
    except Exception:
        with _analysis_job_lock:
            _analysis_jobs[report_id] = "failed"
        app.logger.warning("AI request feature=resume_analysis provider=%s outcome=unavailable error_category=worker_error", provider)


def _queue_report_enhancement(report_id, user_id, resume_text, job_description, provider):
    with _analysis_job_lock:
        if _analysis_jobs.get(report_id) == "pending":
            return True
        if sum(state == "pending" for state in _analysis_jobs.values()) >= 8:
            return False
        for old_report_id, state in list(_analysis_jobs.items()):
            if len(_analysis_jobs) < 512:
                break
            if state != "pending":
                _analysis_jobs.pop(old_report_id, None)
        _analysis_jobs[report_id] = "pending"
        try:
            _analysis_executor.submit(
                _run_report_enhancement, report_id, user_id, resume_text, job_description, provider,
            )
        except RuntimeError:
            _analysis_jobs[report_id] = "failed"
            app.logger.warning("AI request feature=resume_analysis provider=%s outcome=unavailable error_category=worker_unavailable", provider)
            return False
    return True


def _terminal_enhancement_status(result, state):
    """Reconcile a completed worker state if the report write itself failed."""
    if result.get("enhancement_state") == "pending" and state in {"complete", "partial", "failed"}:
        result["enhancement_state"] = state
        if state == "failed":
            result["ai_status"] = (
                "AI enhancement did not finish saving. Deterministic results remain available; retry when ready."
            )
        elif state == "partial":
            result["ai_status"] = "Some AI enhancements are available; other sections could not be saved or generated."
        else:
            result["ai_status"] = "AI enhancements are ready."
    if result.get("enhancement_state") != "pending" and result.get("resume_project_questions_status") == "pending":
        result["resume_project_questions_status"] = "unavailable"
    return result


def _render_interview(state=None, error=None, question_error=None):
    if "interview_csrf" not in session:
        session["interview_csrf"] = secrets.token_urlsafe(32)
    if question_error is None and state:
        question_error = state.get("last_error")
    return render_template("mock_interview.html", state=state, error=error,
                           question_error=question_error, csrf_token=session["interview_csrf"])


def _read_uploaded_resume(file):
    if not file or not file.filename:
        return None

    filename = file.filename.lower()
    if filename.endswith(".pdf"):
        reader = PyPDF2.PdfReader(file)
        return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    if filename.endswith(".docx"):
        document = docx.Document(file)
        return "\n".join(paragraph.text for paragraph in document.paragraphs).strip()
    raise ValueError("Please upload a PDF or DOCX resume.")


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "GET":
        return render_template("signup.html")

    email = (request.form.get("email") or "").strip()
    password = request.form.get("password") or ""
    if not email or not password:
        return render_template("signup.html", error="Enter an email address and password."), 400
    if len(password) < _MIN_PASSWORD_LENGTH:
        return render_template("signup.html", error="Use a password with at least 6 characters."), 400

    db = SessionLocal()
    try:
        if db.query(models.User).filter_by(email=email).first():
            return render_template("signup.html", error="That account already exists. Please log in."), 409
        db.add(models.User(email=email, password=_encode_password(password)))
        db.commit()
        return redirect("/login")
    except SQLAlchemyError as exc:
        db.rollback()
        category = record_database_failure(exc)
        app.logger.warning("Signup database operation failed error_category=%s", category)
        if category in {"dns_error", "connectivity_error"}:
            return render_template("signup.html", error=database_unavailable_message()), 503
        return render_template("signup.html", error="Account creation failed. No successful save was confirmed."), 500
    except Exception:
        db.rollback()
        app.logger.error("Signup failed error_category=application_error")
        return render_template("signup.html", error="Account creation failed. No successful save was confirmed."), 500
    finally:
        db.close()


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return render_template("login.html")

    email = (request.form.get("email") or "").strip()
    password = request.form.get("password") or ""
    db = SessionLocal()
    try:
        user = db.query(models.User).filter_by(email=email).first()
        valid_password, legacy_plaintext = _verify_stored_password(
            user.password if user is not None else None, password,
        )
        if user is None or not valid_password:
            return render_template("login.html", error="Invalid email or password. Please try again."), 401
        if legacy_plaintext:
            user.password = _encode_password(password)
            db.commit()
        session.clear()
        session["user"] = user.email
        return redirect("/dashboard")
    finally:
        db.close()


@app.route("/dashboard", methods=["GET", "POST"])
def dashboard():
    if "user" not in session:
        return redirect("/login")
    if "analysis_csrf" not in session:
        session["analysis_csrf"] = secrets.token_urlsafe(32)

    result = None
    error = None
    response_status = 200
    resume_value = ""
    role_value = ""
    analysis_mode = DEFAULT_ANALYSIS_MODE
    dashboard_user_id = None
    result_report_id = None
    if request.method == "GET":
        requested_report_id = request.args.get("report_id") or session.get("active_report_id")
    else:
        requested_report_id = None
    if request.method == "GET" and requested_report_id:
        try:
            result_report_id = int(requested_report_id)
        except (TypeError, ValueError):
            return "Analysis report not found.", 404
        dashboard_user_id = _current_user_id()
        report, result = _load_report_result(result_report_id, dashboard_user_id)
        if report is None or not result:
            if request.args.get("report_id"):
                return "Analysis report not found.", 404
            session.pop("active_report_id", None)
            result_report_id = None
            result = None
        else:
            session["active_report_id"] = result_report_id
            result = _with_skill_score(result)
            resume_value = report.resume_text or ""
            role_value = result.get("target_job_description") or result.get("role") or ""
            analysis_mode = result.get("analysis_mode", DEFAULT_ANALYSIS_MODE)
            with _analysis_job_lock:
                registered_state = _analysis_jobs.get(result_report_id)
                if result.get("enhancement_state") == "pending" and registered_state is None:
                    registered_state = "failed"
                    _analysis_jobs[result_report_id] = registered_state
            status_before = (result.get("enhancement_state"), result.get("resume_project_questions_status"))
            result = _terminal_enhancement_status(result, registered_state or result.get("enhancement_state"))
            status_after = (result.get("enhancement_state"), result.get("resume_project_questions_status"))
            if status_after != status_before:
                db = SessionLocal()
                try:
                    stored_report = db.query(models.Reports).filter_by(
                        id=result_report_id, user_id=dashboard_user_id,
                    ).first()
                    if stored_report is not None:
                        stored_report.result = json.dumps(result)
                        db.commit()
                except Exception:
                    db.rollback()
                    app.logger.warning("AI request feature=resume_analysis outcome=unavailable error_category=status_save_failed")
                finally:
                    db.close()
    if request.method == "POST":
        submitted_token = request.form.get("analysis_token")
        expected_token = session.get("analysis_token")
        session.pop("analysis_token", None)
        session["analysis_token"] = secrets.token_urlsafe(24)

        if submitted_token != expected_token or not _consume_analysis_token(submitted_token):
            error = "This analysis was already submitted. Start a new analysis below if you still need one."
        else:
            resume_value = (request.form.get("resume") or "").strip()
            role_value = (request.form.get("role") or "").strip()
            analysis_mode = (request.form.get("analysis_mode") or DEFAULT_ANALYSIS_MODE).strip().lower()
            uploaded_file = request.files.get("file")

            try:
                if uploaded_file and uploaded_file.filename:
                    resume_value = _read_uploaded_resume(uploaded_file)
                if not resume_value:
                    raise ValueError("Provide resume text or upload a readable PDF or DOCX resume.")
                if not role_value:
                    raise ValueError("Enter a target role or job description.")

                result = analyze_resume(resume_value, role_value, mode=analysis_mode, include_ai=False)
                if not isinstance(result, dict) or any(
                    not isinstance(result.get(key), list)
                    for key in ("matched_skills", "missing_skills", "recommendations", "interview_questions")
                ):
                    raise ValueError("The analysis response was incomplete. Please try again.")
                result = _with_skill_score(result)
                result["target_job_description"] = role_value
                filename = uploaded_file.filename if uploaded_file and uploaded_file.filename else ""
                filename = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
                result["resume_title"] = filename or "Pasted resume"
                result["analysis_created_at"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="minutes")
                if analysis_mode != "local_only" and result.get("enhancement_state") == "pending":
                    result["ai_status"] = "Deterministic results are ready. Optional AI career-coach sections are being generated."

                db = SessionLocal()
                try:
                    user = db.query(models.User).filter_by(email=session["user"]).first()
                    if user is None:
                        session.clear()
                        return redirect("/login")
                    dashboard_user_id = user.id
                    _last_analysis_context[user.id] = {"resume_text": resume_value, "role": role_value,
                                                       "job_description": role_value}
                    report = models.Reports(
                        user_id=user.id,
                        resume_text=resume_value,
                        result=json.dumps(result),
                    )
                    db.add(report)
                    db.commit()
                    result_report_id = report.id
                    session["active_report_id"] = report.id
                except SQLAlchemyError as exc:
                    db.rollback()
                    category = record_database_failure(exc)
                    app.logger.warning("Report persistence failed error_category=%s", category)
                    result = None
                    if category in {"dns_error", "connectivity_error"}:
                        error = database_unavailable_message()
                        response_status = 503
                    else:
                        error = "Analysis completed, but the report could not be saved. No successful save was confirmed."
                        response_status = 500
                except Exception:
                    db.rollback()
                    app.logger.error("Report persistence failed error_category=application_error")
                    result = None
                    error = "Analysis completed, but the report could not be saved. No successful save was confirmed."
                    response_status = 500
                finally:
                    db.close()
                if result is not None and result_report_id is not None and result.get("enhancement_state") == "pending":
                    provider = analysis_mode if analysis_mode in {"groq", "ollama"} else get_ai_provider()
                    queued = _queue_report_enhancement(result_report_id, dashboard_user_id, resume_value, role_value, provider)
                    if not queued:
                        result["enhancement_state"] = "failed"
                        result["ai_status"] = "AI enhancement queue is busy. Your deterministic report is saved; retry later."
                        db = SessionLocal()
                        try:
                            stored = db.query(models.Reports).filter_by(
                                id=result_report_id, user_id=dashboard_user_id,
                            ).first()
                            if stored is not None:
                                stored.result = json.dumps(result)
                                db.commit()
                        except Exception:
                            db.rollback()
                            app.logger.warning("AI request feature=resume_analysis outcome=unavailable error_category=status_save_failed")
                        finally:
                            db.close()
            except ValueError as exc:
                error = str(exc)
            except RuntimeError as exc:
                error = str(exc)
            except Exception:
                app.logger.error("Resume analysis failed error_category=application_error")
                error = "Resume analysis failed unexpectedly. Please try again."

    if "analysis_token" not in session:
        session["analysis_token"] = secrets.token_urlsafe(24)

    total_reports, recent_reports = _get_recent_reports(session["user"], dashboard_user_id)
    response = render_template(
        "dashboard.html",
        user=session["user"],
        result=result,
        error=error,
        resume_value=resume_value,
        role_value=role_value,
        analysis_mode=analysis_mode,
        analysis_token=session["analysis_token"],
        total_reports=total_reports,
        recent_reports=recent_reports,
        ai_provider=get_ai_provider(),
        result_report_id=result_report_id,
        analysis_csrf=session["analysis_csrf"],
    )
    return response, response_status


@app.route("/reports/<int:report_id>/enhancement-status")
def report_enhancement_status(report_id):
    if "user" not in session:
        return jsonify({"error": "Sign in to access this report."}), 401
    user_id = _current_user_id()
    if user_id is None:
        return jsonify({"error": "Report not found."}), 404
    report, result = _load_report_result(report_id, user_id)
    if report is None:
        return jsonify({"error": "Report not found."}), 404
    state = result.get("enhancement_state", "complete")
    with _analysis_job_lock:
        registered_state = _analysis_jobs.get(report_id)
    if state == "pending" and registered_state in {"complete", "partial", "failed"}:
        result = _terminal_enhancement_status(result, registered_state)
        state = registered_state
    elif state == "pending" and registered_state is None:
        state = "failed"
        result = _terminal_enhancement_status(result, state)
    if result.get("enhancement_state") != "pending":
        db = SessionLocal()
        try:
            stored = db.query(models.Reports).filter_by(id=report_id, user_id=user_id).first()
            if stored is not None:
                stored.result = json.dumps(result)
                db.commit()
        except Exception:
            db.rollback()
            app.logger.warning("AI request feature=resume_analysis outcome=unavailable error_category=status_save_failed")
        finally:
            db.close()
    return jsonify({"state": state, "status": result.get("ai_status", ""), "report_id": report_id})


@app.route("/reports/<int:report_id>/enhance", methods=["POST"])
def retry_report_enhancement(report_id):
    if "user" not in session:
        return redirect("/login")
    if not _analysis_csrf_valid():
        return "Your form security token expired. Reload and try again.", 400
    user_id = _current_user_id()
    report, result = _load_report_result(report_id, user_id) if user_id is not None else (None, None)
    if report is None or not result:
        return "Analysis report not found.", 404
    if result.get("analysis_mode") == "local_only":
        return "This report was created in rule-based-only mode.", 400
    job_description = (result.get("target_job_description") or "").strip()
    if not job_description:
        return "This saved report does not contain the target job description needed to retry coaching.", 400
    provider = result.get("analysis_mode")
    if provider not in {"groq", "ollama"}:
        provider = get_ai_provider()
    result["enhancement_state"] = "pending"
    result["ai_status"] = "Deterministic results are ready. Optional AI career-coach sections are being retried."
    db = SessionLocal()
    try:
        stored = db.query(models.Reports).filter_by(id=report_id, user_id=user_id).first()
        if stored is None:
            return "Analysis report not found.", 404
        stored.result = json.dumps(result)
        db.commit()
    except Exception:
        db.rollback()
        return _database_save_error("Could not save the retry status. No status update was confirmed; please retry."), 500
    finally:
        db.close()
    queued = _queue_report_enhancement(report_id, user_id, report.resume_text or "", job_description, provider)
    if not queued:
        result["enhancement_state"] = "failed"
        result["ai_status"] = "AI enhancement queue is busy. Your deterministic report is saved; retry later."
        db = SessionLocal()
        try:
            stored = db.query(models.Reports).filter_by(id=report_id, user_id=user_id).first()
            if stored is not None:
                stored.result = json.dumps(result)
                db.commit()
        except Exception:
            db.rollback()
            app.logger.warning("AI request feature=resume_analysis outcome=unavailable error_category=status_save_failed")
        finally:
            db.close()
    return redirect(f"/dashboard?report_id={report_id}")


@app.route("/history")
def history():
    if "user" not in session:
        return redirect("/login")
    if "analysis_csrf" not in session:
        session["analysis_csrf"] = secrets.token_urlsafe(32)

    db = SessionLocal()
    try:
        user = db.query(models.User).filter_by(email=session["user"]).first()
        if user is None:
            session.clear()
            return redirect("/login")

        reports = db.query(models.Reports).filter_by(user_id=user.id).all()
        reports.sort(key=lambda report: report.id, reverse=True)
        parsed_reports = []
        for report in reports:
            try:
                parsed_result = json.loads(report.result or "{}")
                if not isinstance(parsed_result, dict):
                    parsed_result = {}
            except (TypeError, json.JSONDecodeError):
                parsed_result = {}
            if parsed_result:
                _with_skill_score(parsed_result)
                parsed_result.setdefault("analysis_source", "legacy")
                parsed_result.setdefault("ai_status", "Enhancement source was not recorded for this saved report.")
                parsed_result.setdefault("personalized_explanation", None)
                parsed_result.setdefault("score_explanation", "Score details were not recorded for this saved report.")
            parsed_reports.append({
                "id": report.id,
                "title": _compact_report_text(parsed_result.get("resume_title") or f"Resume analysis #{report.id}", 72),
                "role": _report_role_title(parsed_result),
                "created_at": parsed_result.get("analysis_created_at") or "Date unavailable",
                "score": parsed_result.get("ats_score"),
                "status": _report_status_label(parsed_result),
                "result": parsed_result,
            })

        return render_template("history.html", user=user.email, reports=parsed_reports,
                               analysis_csrf=session["analysis_csrf"])
    finally:
        db.close()


@app.route("/history/<int:report_id>")
def history_detail(report_id):
    if "user" not in session:
        return redirect("/login")
    user_id = _current_user_id()
    report, _ = _load_report_result(report_id, user_id) if user_id is not None else (None, None)
    if report is None:
        return "Analysis report not found.", 404
    session["active_report_id"] = report_id
    return redirect(f"/dashboard?report_id={report_id}")


@app.route("/logout")
def logout():
    user_id = _current_user_id() if "user" in session else None
    if user_id is not None:
        with _mock_interview_lock:
            for key in [key for key, value in _mock_interviews.items() if value["user_id"] == user_id]:
                _mock_interviews.pop(key, None)
            _last_analysis_context.pop(user_id, None)
    session.clear()
    return redirect("/login")


@app.route("/mock-interview", methods=["GET", "POST"])
def mock_interview_setup():
    if "user" not in session:
        return redirect("/login")
    user_id = _current_user_id()
    if user_id is None:
        session.clear()
        return redirect("/login")
    if request.method == "GET":
        if "interview_csrf" not in session:
            session["interview_csrf"] = secrets.token_urlsafe(32)
        active_interview_id = session.get("active_interview_id")
        if active_interview_id and request.args.get("new") != "1":
            with _mock_interview_lock:
                active_state = _owned_interview(active_interview_id, user_id)
            if active_state:
                return redirect(url_for("mock_interview_session", interview_id=active_interview_id))
            session.pop("active_interview_id", None)
        saved_sessions = _interview_history_entries(user_id)
        context = _latest_interview_context(user_id)
        return render_template("mock_interview.html", state=None, error=None, question_error=None,
                              csrf_token=session["interview_csrf"], resume_text=context.get("resume_text", ""),
                              role=context.get("role", "") if len(context.get("role", "")) <= 160 else "",
                              job_description=context.get("job_description", context.get("role", "")),
                              saved_sessions=saved_sessions)
    if not _interview_csrf_valid():
        return _render_interview(error="Your form security token expired. Reload and try again."), 400
    interview_type = (request.form.get("interview_type") or "mixed").strip().lower()
    if interview_type not in {"technical", "hr", "mixed"}:
        return _render_interview(error="Choose Technical, HR/Behavioral, or Mixed."), 400
    context = _latest_interview_context(user_id)
    resume_text = (request.form.get("resume_text") or context.get("resume_text") or "").strip()
    role = (request.form.get("role") or context.get("role") or "").strip()
    job_description = (request.form.get("job_description") or context.get("job_description") or "").strip()
    if not role:
        return render_template("mock_interview.html", state=None, error="Enter a target job role to begin.",
                               question_error=None, csrf_token=session["interview_csrf"],
                               resume_text=resume_text, role=role), 400
    if len(role) > 160 or len(job_description) > 6000 or len(resume_text) > 9000:
        return render_template("mock_interview.html", state=None, error="Role, job description, or resume exceeds the supported length.",
                               question_error=None, csrf_token=session["interview_csrf"],
                               resume_text=resume_text, role=role), 400
    with _mock_interview_lock:
        if user_id in _mock_interview_starting:
            return render_template("mock_interview.html", state=None,
                                   error="A practice session is already starting. Wait for it to finish.",
                                   question_error=None, csrf_token=session["interview_csrf"],
                                   resume_text=resume_text, role=role), 409
        _mock_interview_starting.add(user_id)
    try:
        generated = generate_question(role, job_description, resume_text, interview_type, 1, [])
        question, question_metadata = _question_text_and_metadata(generated)
    except (RuntimeError, ValueError) as exc:
        with _mock_interview_lock:
            _mock_interview_starting.discard(user_id)
        return render_template("mock_interview.html", state=None, error=str(exc), question_error=None,
                               csrf_token=session["interview_csrf"], resume_text=resume_text, role=role), 503
    except Exception:
        with _mock_interview_lock:
            _mock_interview_starting.discard(user_id)
        app.logger.warning("Mock interview persistence feature=setup error_category=question_generation_failed")
        return render_template("mock_interview.html", state=None,
                               error="Question generation failed unexpectedly. Please retry.", question_error=None,
                               csrf_token=session["interview_csrf"], resume_text=resume_text, role=role), 503
    interview_id = secrets.token_urlsafe(24)
    state = {"id": interview_id, "user_id": user_id, "role": role, "job_description": job_description,
             "resume_text": resume_text, "interview_type": interview_type,
             "questions": [question], "question_metadata": [question_metadata], "evaluation_scale": 100,
             "current_index": 0, "answer": "", "evaluation": None,
             "history": [], "finished": False, "busy": False, "busy_since": None,
             "last_error": None, "created_at": time.time()}
    with _mock_interview_lock:
        if len(_mock_interviews) >= _MAX_INTERVIEW_SESSIONS:
            oldest_id = min(_mock_interviews, key=lambda key: _mock_interviews[key]["created_at"])
            _mock_interviews.pop(oldest_id, None)
        try:
            _persist_interview(state)
        except Exception:
            _mock_interview_starting.discard(user_id)
            app.logger.warning("Mock interview persistence feature=setup error_category=database_write_failed")
            return render_template("mock_interview.html", state=None,
                                   error=_database_save_error("Could not save this practice session. No session save was confirmed."),
                                   question_error=None, csrf_token=session["interview_csrf"],
                                   resume_text=resume_text, role=role), 500
        _mock_interview_starting.discard(user_id)
        _mock_interviews[interview_id] = state
        session["active_interview_id"] = interview_id
    return redirect(f"/mock-interview/{interview_id}")


@app.route("/mock-interview/<interview_id>")
def mock_interview_session(interview_id):
    if "user" not in session:
        return redirect("/login")
    user_id = _current_user_id()
    with _mock_interview_lock:
        state = _owned_interview(interview_id, user_id)
        if not state:
            return "Interview session not found.", 404
        session["active_interview_id"] = interview_id
        if state["finished"]:
            return render_template("mock_interview.html", state=state, summary=state["summary"], error=None,
                                   question_error=None, csrf_token=session.get("interview_csrf", ""))
        return _render_interview(state)


def _interview_history_entries(user_id):
    db = SessionLocal()
    try:
        records = db.query(models.MockInterviewSessions).filter_by(user_id=user_id).all()
        entries = []
        for record in records:
            try:
                state = json.loads(record.state or "{}")
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(state, dict) or state.get("user_id") != user_id:
                continue
            questions = state.get("questions") if isinstance(state.get("questions"), list) else []
            history = state.get("history") if isinstance(state.get("history"), list) else []
            try:
                current_index = max(0, int(state.get("current_index", 0)))
            except (TypeError, ValueError):
                current_index = 0
            evaluation = state.get("evaluation")
            answered = sum(1 for item in history if isinstance(item, dict) and item.get("answer"))
            if state.get("answer"):
                answered += 1
            entries.append({
                "id": record.id,
                "role": state.get("role") or "Mock interview",
                "created_at": state.get("created_at"),
                "last_activity_at": state.get("last_activity_at", state.get("created_at")),
                "created_display": _interview_time_display(state.get("created_at")),
                "activity_display": _interview_time_display(state.get("last_activity_at", state.get("created_at"))),
                "answered_count": answered,
                "question_number": min(current_index + 1, max(len(questions), 1)),
                "total_questions": 10,
                "finished": bool(state.get("finished")),
                "summary": state.get("summary") if isinstance(state.get("summary"), dict) else None,
            })
        return sorted(entries, key=lambda item: item.get("last_activity_at") or 0, reverse=True)
    finally:
        db.close()


def _interview_time_display(value):
    try:
        return datetime.fromtimestamp(float(value)).astimezone().strftime("%b %d, %Y · %I:%M %p")
    except (TypeError, ValueError, OSError, OverflowError):
        return "Date unavailable"


@app.route("/mock-interviews")
def mock_interview_history():
    if "user" not in session:
        return redirect("/login")
    user_id = _current_user_id()
    if user_id is None:
        session.clear()
        return redirect("/login")
    return render_template("mock_interview_history.html", interviews=_interview_history_entries(user_id))


@app.route("/mock-interview/<interview_id>/answer", methods=["POST"])
def mock_interview_answer(interview_id):
    if "user" not in session:
        return redirect("/login")
    if not _interview_csrf_valid():
        return _render_interview(error="Your form security token expired. Reload and try again."), 400
    user_id = _current_user_id()
    with _mock_interview_lock:
        state = _owned_interview(interview_id, user_id)
        if not state or state["finished"]:
            return "Interview session not found.", 404
        if state["busy"]:
            return _render_interview(state, error="This interview action is already processing. Wait for it to finish."), 409
        answer = (request.form.get("answer") or "").strip()
        if len(answer) > 5000:
            return _render_interview(state, error="Keep your answer under 5,000 characters."), 400
        state["answer"] = answer  # Preserve before remote evaluation so failures can be retried.
        state["last_error"] = None
        if state["evaluation"]:
            return _render_interview(state)
        question = state["questions"][state["current_index"]]
        state["busy"] = True
        state["busy_since"] = time.time()
        try:
            _persist_interview(state)
        except Exception:
            state["busy"] = False
            state["busy_since"] = None
            state["last_error"] = _database_save_error("Your answer could not be saved, so it was not sent for AI evaluation. Please retry.")
            app.logger.warning("Mock interview persistence feature=answer error_category=database_write_failed")
            return _render_interview(state, question_error=state["last_error"]), 500
    try:
        question_metadata = (state.get("question_metadata") or [None] * len(state["questions"]))[state["current_index"]] or {}
        evaluation = _normalize_evaluation(evaluate_answer(
            state["role"], state["job_description"], state["resume_text"], question, answer,
            question_metadata=question_metadata,
        ))
    except (RuntimeError, ValueError) as exc:
        with _mock_interview_lock:
            state["busy"] = False
            state["busy_since"] = None
            state["last_error"] = str(exc)
            try:
                _persist_interview(state)
            except Exception:
                app.logger.warning("Mock interview persistence feature=answer error_category=retry_state_save_failed")
        return _render_interview(state, question_error=state["last_error"]), 503
    with _mock_interview_lock:
        state["evaluation"] = evaluation
        state["busy"] = False
        state["busy_since"] = None
        state["last_error"] = None
        try:
            _persist_interview(state)
        except Exception:
            state["evaluation"] = None
            state["last_error"] = _database_save_error("The evaluation completed but could not be saved. Your answer is still available; retry to save feedback.")
            app.logger.warning("Mock interview persistence feature=answer error_category=evaluation_save_failed")
            return _render_interview(state, question_error=state["last_error"]), 500
    return _render_interview(state)


@app.route("/mock-interview/<interview_id>/next", methods=["POST"])
def mock_interview_next(interview_id):
    if "user" not in session:
        return redirect("/login")
    if not _interview_csrf_valid():
        return _render_interview(error="Your form security token expired. Reload and try again."), 400
    user_id = _current_user_id()
    with _mock_interview_lock:
        state = _owned_interview(interview_id, user_id)
        if not state or state["finished"] or not state["evaluation"]:
            return "Interview session not found or current answer is not evaluated.", 404
        if len(state["questions"]) >= 10:
            return redirect(f"/mock-interview/{interview_id}/finish")
        if state["busy"]:
            return _render_interview(state, error="This interview action is already processing. Wait for it to finish."), 409
        prior = list(state["questions"])
        completed_item = {"question": state["questions"][state["current_index"]],
                          "answer": state["answer"], "evaluation": state["evaluation"],
                          "question_metadata": (state.get("question_metadata") or [None] * len(prior))[state["current_index"]]}
        next_index = len(prior) + 1
        state["busy"] = True
        state["busy_since"] = time.time()
        try:
            _persist_interview(state)
        except Exception:
            state["busy"] = False
            state["busy_since"] = None
            state["last_error"] = _database_save_error("Could not save the session before generating the next question. Please retry.")
            app.logger.warning("Mock interview persistence feature=next error_category=database_write_failed")
            return _render_interview(state, question_error=state["last_error"]), 500
    try:
        generated = generate_question(state["role"], state["job_description"], state["resume_text"], state["interview_type"], next_index, prior)
        question, question_metadata = _question_text_and_metadata(generated)
    except (RuntimeError, ValueError) as exc:
        with _mock_interview_lock:
            state["busy"] = False
            state["busy_since"] = None
            state["last_error"] = str(exc)
            try:
                _persist_interview(state)
            except Exception:
                app.logger.warning("Mock interview persistence feature=next error_category=retry_state_save_failed")
        return _render_interview(state, question_error=state["last_error"]), 503
    with _mock_interview_lock:
        state["history"].append(completed_item)
        state["questions"].append(question)
        state.setdefault("question_metadata", []).append(question_metadata)
        state["current_index"] += 1
        state["answer"] = ""
        state["evaluation"] = None
        state["busy"] = False
        state["busy_since"] = None
        state["last_error"] = None
        try:
            _persist_interview(state)
        except Exception:
            app.logger.warning("Mock interview persistence feature=next error_category=database_write_failed")
            return _render_interview(state, error=_database_save_error("The next question was generated, but the session could not be saved. Please retry.")), 500
    return _render_interview(state)


@app.route("/mock-interview/<interview_id>/finish", methods=["GET", "POST"])
def mock_interview_finish(interview_id):
    if "user" not in session:
        return redirect("/login")
    if request.method == "POST" and not _interview_csrf_valid():
        return _render_interview(error="Your form security token expired. Reload and try again."), 400
    user_id = _current_user_id()
    with _mock_interview_lock:
        state = _owned_interview(interview_id, user_id)
        if not state:
            return "Interview session not found.", 404
        evaluations = [item["evaluation"] for item in state.get("history", []) if item.get("evaluation")]
        if state["evaluation"]:
            evaluations.append(state["evaluation"])
        if not evaluations:
            return _render_interview(state, error="Answer at least one question before finishing."), 400
        summary = {"average_score": round(sum(item["score"] for item in evaluations) / len(evaluations), 1),
                   "strengths": list(dict.fromkeys(value for item in evaluations for value in item["good"]))[:8],
                   "improvement_areas": list(dict.fromkeys(value for item in evaluations for value in item["missing"]))[:8],
                   "revision_topics": list(dict.fromkeys(value for item in evaluations for value in item["missing"]))[:8],
                   "question_count": len(evaluations)}
        state["summary"] = summary
        state["finished"] = True
        try:
            _persist_interview(state)
        except Exception:
            app.logger.warning("Mock interview persistence feature=finish error_category=database_write_failed")
            return _render_interview(state, error=_database_save_error("The summary was calculated but could not be saved. Please retry.")), 500
        return render_template("mock_interview.html", state=state, summary=summary, error=None,
                               question_error=None, csrf_token=session.get("interview_csrf", ""))


if __name__ == "__main__":
    app.run(debug=os.getenv("FLASK_DEBUG", "false").strip().lower() in {"1", "true", "yes"})

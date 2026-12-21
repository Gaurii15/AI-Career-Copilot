"""Rule-based resume/job comparison with optional AI-provider enhancements."""

import logging
import os
import re

from ai import analyze_resume_enhancements, get_ai_provider


LOGGER = logging.getLogger(__name__)
DEFAULT_ANALYSIS_MODE = os.getenv("ANALYSIS_MODE", get_ai_provider()).strip().lower()
if DEFAULT_ANALYSIS_MODE not in {"groq", "ollama", "hybrid", "local_only"}:
    DEFAULT_ANALYSIS_MODE = get_ai_provider()

# Canonical skill -> common resume/job-description spellings. Extend this map
# as domain coverage grows; matching is case-insensitive and boundary-aware.
SKILL_DICTIONARY = {
    "Python": ("python",),
    "Java": ("java",),
    "JavaScript": ("javascript", "java script"),
    "TypeScript": ("typescript", "type script"),
    "C++": ("c++", "cpp"),
    "C#": ("c#", "c sharp"),
    "SQL": ("sql", "structured query language"),
    "HTML": ("html",),
    "CSS": ("css",),
    "React": ("react", "react.js", "reactjs"),
    "Node.js": ("node.js", "nodejs", "node js"),
    "Flask": ("flask",),
    "Django": ("django",),
    "FastAPI": ("fastapi", "fast api"),
    "REST APIs": ("rest api", "rest apis", "restful api", "restful apis"),
    "SQLAlchemy": ("sqlalchemy", "sql alchemy"),
    "MySQL": ("mysql", "my sql"),
    "PostgreSQL": ("postgresql", "postgres"),
    "MongoDB": ("mongodb", "mongo db"),
    "Git": ("git",),
    "Docker": ("docker",),
    "Kubernetes": ("kubernetes", "k8s"),
    "AWS": ("aws", "amazon web services"),
    "Azure": ("azure", "microsoft azure"),
    "Google Cloud": ("google cloud", "gcp"),
    "Linux": ("linux",),
    "CI/CD": ("ci/cd", "continuous integration", "continuous delivery", "continuous deployment"),
    "Pandas": ("pandas",),
    "NumPy": ("numpy", "num py"),
    "Power BI": ("power bi", "powerbi"),
    "Tableau": ("tableau",),
    "Statistics": ("statistics", "statistical analysis", "statistical modeling"),
    "R Language": ("r programming", "r language", "rstudio"),
    "Apache Spark": ("apache spark", "spark", "pyspark"),
    "Jupyter": ("jupyter", "jupyter notebook"),
    "Matplotlib": ("matplotlib",),
    "Seaborn": ("seaborn",),
    "Looker": ("looker",),
    "SAS": ("sas",),
    "SPSS": ("spss",),
    "Snowflake": ("snowflake",),
    "BigQuery": ("bigquery", "big query"),
    "ETL": ("etl", "extract transform load"),
    "Data Visualization": ("data visualization", "data visualisation"),
    "A/B Testing": ("a/b testing", "ab testing", "experimentation"),
    "Power Query": ("power query",),
    "DAX": ("dax",),
    "scikit-learn": ("scikit-learn", "scikit learn", "sklearn"),
    "TensorFlow": ("tensorflow", "tensor flow"),
    "PyTorch": ("pytorch", "py torch"),
    "Machine Learning": ("machine learning",),
    "Data Analysis": ("data analysis", "data analytics"),
    "Agile": ("agile",),
    "Excel": ("excel", "microsoft excel"),
}


def normalize_text(text):
    """Normalize lines while preserving resume paragraph and section boundaries."""
    if not isinstance(text, str):
        return ""
    return "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())


def _skill_pattern(aliases):
    alternatives = []
    for alias in aliases:
        escaped = re.escape(alias).replace(r"\ ", r"\s+")
        alternatives.append(escaped)
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(alternatives) + r")(?![a-z0-9])", re.IGNORECASE)


SKILL_PATTERNS = {canonical: _skill_pattern(aliases) for canonical, aliases in SKILL_DICTIONARY.items()}


def extract_skills(text):
    """Return recognized canonical skills in order of first mention."""
    normalized = normalize_text(text)
    found = []
    for skill, pattern in SKILL_PATTERNS.items():
        match = pattern.search(normalized)
        if match:
            found.append((match.start(), skill))
    return [skill for _, skill in sorted(found)]


def _deterministic_recommendations(missing_skills, matched_skills):
    suggestions = [
        f"If accurate to your experience, add a concise bullet showing how you used {skill}."
        for skill in missing_skills
    ][:5]
    if not suggestions and matched_skills:
        suggestions.append(
            f"Strengthen your {matched_skills[0]} experience bullet with its scope or a measurable outcome, if available."
        )
    if not suggestions and not matched_skills:
        suggestions.append(
            "The job description did not contain skills recognized by the current dictionary; review its explicit requirements and expand the dictionary if needed."
        )
    return suggestions


def _unique_recommendations(*groups, limit=5):
    selected = []
    seen = set()
    for group in groups:
        for item in group:
            key = item.casefold().strip()
            if key and key not in seen:
                selected.append(item.strip())
                seen.add(key)
                if len(selected) == limit:
                    return selected
    return selected


def _deterministic_learning_roadmap(missing_skills, limit=5):
    """Build transparent starter plans from actual recognized job-description skills."""
    roadmap = []
    for index, skill in enumerate(missing_skills[:limit], start=1):
        roadmap.append({
            "skill": skill,
            "priority": f"Priority {index} · job-description mention order",
            "learning_sequence": [
                f"Learn the core concepts and beginner syntax for {skill}.",
                f"Practice common {skill} tasks and check your results against examples.",
            ],
            "mini_project": f"Build a small portfolio exercise using {skill} for a task related to the target role.",
            "practice_activities": [
                f"Complete several beginner exercises in {skill}.",
                f"Review and improve your project using {skill} documentation or examples.",
            ],
        })
    return roadmap


def apply_ai_enhancements(result, resume_text, user_goal, provider=None):
    """Merge optional validated sections without replacing deterministic findings."""
    selected_mode = result.get("analysis_mode", DEFAULT_ANALYSIS_MODE)
    selected_provider = provider or (selected_mode if selected_mode in {"groq", "ollama"} else get_ai_provider())
    try:
        enhancement = analyze_resume_enhancements(
            resume_text, user_goal, result["matched_skills"], result["missing_skills"],
            provider=selected_provider,
        )
        ai_recommendations = enhancement.get("prioritized_recommendations")
        if isinstance(ai_recommendations, list) and ai_recommendations:
            result["recommendations"] = _unique_recommendations(ai_recommendations, result["recommendations"])
        for key in ("interview_questions", "resume_improvements", "role_specific_questions", "resume_project_questions", "resume_project_questions_status", "personalized_explanation"):
            if key in enhancement:
                result[key] = enhancement[key]
        if isinstance(enhancement.get("interview_prep"), dict):
            result["interview_prep"] = {**result["interview_prep"], **enhancement["interview_prep"]}
        failures = enhancement.get("failed_sections", [])
        if "resume_project_questions" in failures:
            result["resume_project_questions_status"] = "unavailable"
        elif result.get("resume_project_questions_status") == "pending":
            result["resume_project_questions_status"] = "unavailable"
        result["failed_sections"] = failures
        generated = any(key in enhancement for key in (
            "personalized_explanation", "resume_improvements", "interview_prep",
            "role_specific_questions", "resume_project_questions", "resume_project_questions_status",
        ))
        result["enhancement_state"] = "partial" if failures else ("complete" if generated else "failed")
        if generated:
            result["analysis_source"] = "hybrid"
            result["enhancement_provider"] = selected_provider
        if failures:
            result["ai_status"] = (
                f"{selected_provider.title()} generated some career-coach sections; "
                f"{', '.join(failures)} could not be generated. Deterministic analysis remains available."
            )
        elif generated:
            result["ai_status"] = f"{selected_provider.title()} provided personalized AI enhancements."
        else:
            result["ai_status"] = f"{selected_provider.title()} did not return usable enhancement sections; deterministic analysis remains available."
    except Exception as exc:
        detail = str(exc) if isinstance(exc, (RuntimeError, ValueError)) else f"{selected_provider.title()} enhancement failed unexpectedly."
        category = "timeout" if "timeout" in detail.casefold() or "timed out" in detail.casefold() else "provider_error"
        LOGGER.info("AI request feature=resume_analysis provider=%s outcome=unavailable error_category=%s", selected_provider, category)
        result["enhancement_state"] = "failed"
        if result.get("resume_project_questions_status") == "pending":
            result["resume_project_questions_status"] = "unavailable"
        result["ai_status"] = f"AI-generated enhancements unavailable. {detail}"
    return result


def analyze_resume(resume_text, user_goal, mode=None, include_ai=True):
    """Build deterministic results first, then optionally enrich them with the configured provider."""
    normalized_resume = normalize_text(resume_text)
    normalized_goal = normalize_text(user_goal)
    if not normalized_resume:
        raise ValueError("Please provide resume text or upload a readable resume.")
    if not normalized_goal:
        raise ValueError("Please enter a target role or job description.")

    selected_mode = (mode or DEFAULT_ANALYSIS_MODE).strip().lower()
    if selected_mode not in {"groq", "ollama", "hybrid", "local_only"}:
        raise ValueError("Choose Groq, Ollama (local), or rule-based only analysis.")
    selected_provider = selected_mode if selected_mode in {"groq", "ollama"} else get_ai_provider()

    resume_skills = set(extract_skills(normalized_resume))
    role_skills = extract_skills(normalized_goal)
    matched_skills = [skill for skill in role_skills if skill in resume_skills]
    missing_skills = [skill for skill in role_skills if skill not in resume_skills]
    score = round(100 * len(matched_skills) / len(role_skills)) if role_skills else None
    deterministic_recommendations = _deterministic_recommendations(missing_skills, matched_skills)

    result = {
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "recommendations": deterministic_recommendations,
        "interview_questions": [],
        "resume_improvements": [],
        "interview_prep": {"technical_questions": [], "hr_questions": []},
        "role_specific_questions": [],
        "resume_project_questions": [],
        "resume_project_questions_status": "not_requested" if selected_mode == "local_only" else "pending",
        "learning_roadmap": _deterministic_learning_roadmap(missing_skills),
        "learning_roadmap_source": "rule_based",
        "learning_roadmap_note": "Rule-based starter steps; priority order follows first mention in the job description. No external courses or resources were verified.",
        "ats_score": score,
        "recognized_skill_count": len(role_skills),
        "score_limited": 0 < len(role_skills) < 5,
        "score_explanation": (
            f"{len(matched_skills)} of {len(role_skills)} recognized job-description skills appear in the resume "
            "(matched ÷ recognized skills). This is a limited skill-coverage estimate, not an ATS vendor score. "
            + ("Only a few skills were recognized; the percentage may not represent the full job requirements." if 0 < len(role_skills) < 5 else "")
            if score is not None
            else "No recognized skills were found in the job description, so skill coverage is unavailable. This is not an ATS vendor score."
        ),
        "analysis_mode": selected_mode,
        "analysis_source": "rule_based",
        "personalized_explanation": None,
        "ai_status": f"Optional {selected_provider.title()} enhancement was not requested.",
        "enhancement_state": "not_requested" if selected_mode == "local_only" else "pending",
    }

    if selected_mode == "local_only":
        result["ai_status"] = "Local-only mode selected; no AI provider request was made."
        return result

    if include_ai:
        return apply_ai_enhancements(result, normalized_resume, normalized_goal, selected_provider)
    result["ai_status"] = f"{selected_provider.title()} enhancements are being generated."
    return result

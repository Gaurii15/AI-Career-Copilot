"""Offline tests for deterministic comparison and optional hybrid fallback."""

import unittest
import os
from unittest.mock import patch

import analysis_service


class DeterministicAnalysisTests(unittest.TestCase):
    def test_normalization_and_skill_extraction_are_canonical_and_ordered(self):
        text = "  React.js\n\nPYTHON   with   SQLAlchemy and PostgreSQL "
        self.assertEqual(
            analysis_service.normalize_text(text),
            "React.js\nPYTHON with SQLAlchemy and PostgreSQL",
        )
        self.assertEqual(
            analysis_service.extract_skills(text),
            ["React", "Python", "SQLAlchemy", "PostgreSQL"],
        )

    def test_common_data_analytics_skills_are_extracted_only_when_present(self):
        self.assertEqual(
            analysis_service.extract_skills("Python, SQL, Excel, Power BI, Tableau, statistics, machine learning, Git, pandas"),
            ["Python", "SQL", "Excel", "Power BI", "Tableau", "Statistics", "Machine Learning", "Git", "Pandas"],
        )

    def test_score_formula_and_missing_skill_suggestions_are_deterministic(self):
        resume = "I build services with Python and React."
        role = "Required: Python, SQL, React, Docker"
        with patch.object(analysis_service, "analyze_resume_enhancements") as ollama:
            result = analysis_service.analyze_resume(resume, role, mode="local_only")

        self.assertEqual(result["matched_skills"], ["Python", "React"])
        self.assertEqual(result["missing_skills"], ["SQL", "Docker"])
        self.assertEqual(result["ats_score"], 50)  # 2 matched / 4 recognized role skills
        self.assertEqual(result["recognized_skill_count"], 4)
        self.assertTrue(result["score_limited"])
        self.assertIn("not an ATS vendor score", result["score_explanation"])
        self.assertTrue(all("If accurate to your experience" in item for item in result["recommendations"]))
        self.assertEqual(result["analysis_source"], "rule_based")
        self.assertEqual(result["interview_questions"], [])
        self.assertEqual(result["learning_roadmap"][0]["skill"], "SQL")
        self.assertEqual(result["learning_roadmap_source"], "rule_based")
        ollama.assert_not_called()

    def test_no_recognized_job_skills_has_no_invented_score(self):
        result = analysis_service.analyze_resume("Some resume", "An enthusiastic team player", mode="local_only")
        self.assertIsNone(result["ats_score"])
        self.assertFalse(result["score_limited"])
        self.assertEqual(result["matched_skills"], [])
        self.assertEqual(result["missing_skills"], [])
        self.assertIn("not contain skills recognized", result["recommendations"][0])

    def test_ollama_failure_keeps_rule_based_results_and_discloses_fallback(self):
        with patch.object(
            analysis_service,
            "analyze_resume_enhancements",
            side_effect=RuntimeError("Could not reach Ollama; deterministic results are still available."),
        ):
            result = analysis_service.analyze_resume(
                "Python developer", "Python and SQL role", mode="hybrid"
            )

        self.assertEqual(result["matched_skills"], ["Python"])
        self.assertEqual(result["missing_skills"], ["SQL"])
        self.assertEqual(result["analysis_source"], "rule_based")
        self.assertEqual(result["resume_project_questions_status"], "unavailable")
        self.assertIn("AI-generated enhancements unavailable", result["ai_status"])
        self.assertEqual(result["interview_questions"], [])
        self.assertTrue(result["recommendations"])

    def test_groq_failure_keeps_deterministic_results_and_names_provider(self):
        with patch.dict(os.environ, {"AI_PROVIDER": "groq"}), patch.object(
            analysis_service,
            "analyze_resume_enhancements",
            side_effect=RuntimeError("Groq rate limit reached; deterministic results are still available."),
        ):
            result = analysis_service.analyze_resume(
                "Python developer", "Python and SQL role", mode="hybrid"
            )
        self.assertEqual(result["analysis_source"], "rule_based")
        self.assertEqual(result["matched_skills"], ["Python"])
        self.assertEqual(result["missing_skills"], ["SQL"])
        self.assertEqual(result["recommendations"][0], "If accurate to your experience, add a concise bullet showing how you used SQL.")
        self.assertIn("AI-generated enhancements unavailable. Groq rate limit reached", result["ai_status"])

    def test_deterministic_analysis_returns_without_calling_any_provider(self):
        with patch.object(analysis_service, "analyze_resume_enhancements") as provider_call:
            result = analysis_service.analyze_resume(
                "Python developer", "Python and SQL role", mode="groq", include_ai=False,
            )
        self.assertEqual(result["matched_skills"], ["Python"])
        self.assertEqual(result["missing_skills"], ["SQL"])
        self.assertEqual(result["enhancement_state"], "pending")
        self.assertIn("being generated", result["ai_status"])
        provider_call.assert_not_called()

    def test_partial_ai_enhancements_keep_deterministic_sections(self):
        partial = {
            "resume_improvements": [{"priority": "High", "improvement": "Add scope."}],
            "prioritized_recommendations": ["Add scope."],
            "failed_sections": ["interview_guide_and_questions"],
        }
        with patch.object(analysis_service, "analyze_resume_enhancements", return_value=partial):
            result = analysis_service.analyze_resume("Python developer", "Python and SQL role", mode="groq")
        self.assertEqual(result["analysis_source"], "hybrid")
        self.assertEqual(result["resume_improvements"], partial["resume_improvements"])
        self.assertEqual(result["interview_prep"]["technical_questions"], [])
        self.assertEqual(result["learning_roadmap"][0]["skill"], "SQL")
        self.assertEqual(result["enhancement_state"], "partial")
        self.assertEqual(result["resume_project_questions_status"], "unavailable")
        self.assertIn("interview_guide_and_questions could not be generated", result["ai_status"])

    def test_valid_ollama_enhancement_is_merged_without_changing_skill_fields(self):
        enhancement = {
            "personalized_explanation": "Python matches; SQL is the main gap.",
            "prioritized_recommendations": [f"Suggestion {number}" for number in range(5)],
            "interview_questions": [f"Question {number}" for number in range(3)],
            "resume_improvements": [{"priority": "High", "improvement": f"Suggestion {number}", "evidence_quote": "Python developer", "suggested_bullet": "Developed Python applications."} for number in range(5)],
            "interview_prep": {"guide": {"role_preparation": "Prepare examples", "topics_to_revise": ["Topic"] * 4, "preparation_priorities": ["Priority"] * 3}, "technical_questions": [], "hr_questions": []},
            "role_specific_questions": [{"question": "Role question", "answer_points": ["Point one", "Point two"]}] * 8,
            "resume_project_questions": [],
        }
        with patch.object(analysis_service, "analyze_resume_enhancements", return_value=enhancement) as ollama:
            result = analysis_service.analyze_resume(
                "Python developer", "Python and SQL role", mode="hybrid"
            )

        self.assertEqual(result["analysis_source"], "hybrid")
        self.assertEqual(result["matched_skills"], ["Python"])
        self.assertEqual(result["missing_skills"], ["SQL"])
        self.assertEqual(result["recommendations"][0], enhancement["prioritized_recommendations"][0])
        self.assertEqual(result["interview_questions"], enhancement["interview_questions"])
        self.assertEqual(result["personalized_explanation"], enhancement["personalized_explanation"])
        self.assertEqual(result["resume_improvements"], enhancement["resume_improvements"])
        self.assertEqual(result["interview_prep"], enhancement["interview_prep"])
        self.assertEqual(result["learning_roadmap"][0]["skill"], "SQL")
        self.assertEqual(result["learning_roadmap_source"], "rule_based")
        ollama.assert_called_once_with(
            "Python developer", "Python and SQL role", ["Python"], ["SQL"], provider="groq"
        )

    def test_explicit_provider_selection_reaches_the_ai_service(self):
        enhancement = {
            "personalized_explanation": "Matched role context.",
            "prioritized_recommendations": ["Suggestion"],
            "interview_questions": ["Question"],
            "resume_improvements": [],
            "interview_prep": {"technical_questions": [], "hr_questions": []},
            "role_specific_questions": [],
            "resume_project_questions": [],
        }
        with patch.object(analysis_service, "analyze_resume_enhancements", return_value=enhancement) as provider_call:
            analysis_service.analyze_resume("Python developer", "Python role", mode="ollama")
        provider_call.assert_called_once_with("Python developer", "Python role", ["Python"], [], provider="ollama")

    def test_missing_resume_or_job_description_is_rejected_before_ollama(self):
        with patch.object(analysis_service, "analyze_resume_enhancements") as ollama:
            with self.assertRaisesRegex(ValueError, "resume text"):
                analysis_service.analyze_resume("", "Python role", mode="hybrid")
            with self.assertRaisesRegex(ValueError, "target role"):
                analysis_service.analyze_resume("Python developer", " ", mode="hybrid")
        ollama.assert_not_called()


if __name__ == "__main__":
    unittest.main()

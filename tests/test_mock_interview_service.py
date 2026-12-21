import unittest
from unittest.mock import patch

import mock_interview_service as service


def question_payload(**overrides):
    data = {
        "question": "How would you validate a SQL result before sharing it?",
        "category": "Technical",
        "difficulty": "Medium",
        "expected_topics": ["SQL", "validation"],
        "resume_evidence": "",
    }
    data.update(overrides)
    return data


def evaluation_payload(category="Technical", answer="I join on IDs.", resume="Used SQL", **overrides):
    rubric = service.EVALUATION_RUBRICS[category]
    data = {
        "answer_assessment": "relevant",
        "score_breakdown": [
            {"name": name, "score": 82, "reason": f"The answer demonstrates {name.casefold()} with room for more detail."}
            for name, _ in rubric
        ],
        "correctness": "The answer addresses the question correctly.",
        "strengths": [{"criterion": rubric[0][0], "evidence_quote": answer}],
        "improvements": ["Mention duplicate and null checks"],
        "ideal_answer_parts": [
            {"kind": "guidance", "text": "Explain the approach and the checks that support the result.", "source_quote": ""},
            {"kind": "resume_fact", "text": resume, "source_quote": resume},
            {"kind": "placeholder", "text": "[Add only a result you can verify.]", "source_quote": ""},
        ] if resume else [
            {"kind": "guidance", "text": "Explain the approach and the checks that support the result.", "source_quote": ""},
            {"kind": "placeholder", "text": "[Add a real example you can verify.]", "source_quote": ""},
        ],
        "feedback": "Add a specific validation step to make the answer more complete.",
        "answer_evidence": [answer],
        "resume_evidence": [{"quote": resume, "relevance_reason": "The excerpt lists a tool used in the question's target work."}] if resume else [],
    }
    data.update(overrides)
    return data


class MockInterviewServiceTests(unittest.TestCase):
    def test_valid_structured_question_uses_resume_job_context_and_metadata(self):
        with patch.object(service, "_json_call", return_value=question_payload(resume_evidence="Built SQL reports")) as call:
            result = service.generate_question(
                "Data Analyst", "Needs SQL and Python", "Built SQL reports", "technical", 1, ["Prior question"],
            )
        self.assertEqual(result["category"], "Technical")
        self.assertEqual(result["difficulty"], "Medium")
        self.assertEqual(result["expected_topics"], ["SQL", "validation"])
        self.assertEqual(result["source"], "groq")
        self.assertEqual(result["resume_evidence"], "Built SQL reports")
        prompt = call.call_args.args[0]
        self.assertIn("Data Analyst", prompt)
        self.assertIn("Built SQL reports", prompt)
        self.assertIn("Prior question", prompt)
        self.assertIn("Write one distinct technical", prompt)
        self.assertIn("one clear, relevant interview question", prompt)
        self.assertIn("at least 12 and no more than 260 characters", prompt)
        self.assertEqual(call.call_args.args[1], service.QUESTION_SCHEMA)

    def test_question_validation_type_and_trimmed_length_boundaries(self):
        for value, expected_reason in (
            (None, "question_not_string"),
            ("Too short", "question_too_short"),
            ("Q" * 261, "question_too_long"),
        ):
            with self.subTest(expected_reason=expected_reason), self.assertRaisesRegex(ValueError, expected_reason):
                service._validate_question(question_payload(question=value))

        for question in ("Explain SQL?", "Q" * 260):
            with self.subTest(length=len(question)):
                result = service._validate_question(question_payload(question=f"  {question}  "))
                self.assertEqual(result["question"], question)

    def test_question_resume_evidence_still_requires_an_exact_supported_excerpt(self):
        valid = service._validate_question(
            question_payload(resume_evidence="Built SQL reports"), "Built SQL reports"
        )
        self.assertEqual(valid["resume_evidence"], "Built SQL reports")
        with self.assertRaisesRegex(ValueError, "invalid_resume_evidence"):
            service._validate_question(
                question_payload(resume_evidence="Built a Python app"), "Built SQL reports"
            )

    def test_invalid_question_is_retried_once_then_uses_relevant_deterministic_fallback(self):
        with patch.object(service, "_json_call", return_value=question_payload(category="Sales", resume_evidence="Used SQL")) as call, \
                self.assertLogs(service.LOGGER, level="WARNING") as logs:
            result = service.generate_question(
                "Data Analyst", "Requires SQL and Power BI", "Used SQL", "technical", 1, [],
            )
        self.assertEqual(call.call_count, 2)
        self.assertIn("correct the prior response", call.call_args.args[0].lower())
        self.assertIn("previous response failed local validation", call.call_args.args[0].lower())
        self.assertIn("valid category", call.call_args.args[0].lower())
        self.assertIn("at least 12 and no more than 260 characters", call.call_args.args[0].lower())
        self.assertEqual(result["source"], "deterministic_fallback")
        self.assertEqual(result["fallback_reason"], "invalid_response")
        self.assertIn("SQL", result["question"])
        self.assertIn("validation_reason=invalid_category", logs.output[0])
        self.assertIn("request_stage=question_generation", logs.output[0])
        self.assertIn("request_stage=question_correction", logs.output[1])
        self.assertEqual(call.call_args.kwargs["stage"], "question_correction")

    def test_short_question_logs_specific_reason_and_correction_targets_the_limits(self):
        with patch.object(service, "_json_call", side_effect=[
            question_payload(question="Too short"), question_payload(),
        ]) as call, self.assertLogs(service.LOGGER, level="WARNING") as logs:
            result = service.generate_question("Analyst", "SQL role", "", "technical", 1, [])
        self.assertEqual(result["source"], "groq")
        self.assertIn("validation_reason=question_too_short", logs.output[0])
        self.assertNotIn("Too short", " ".join(logs.output))
        correction_prompt = call.call_args.args[0].lower()
        self.assertIn("reason: question_too_short", correction_prompt)
        self.assertIn("at least 12 and no more than 260 characters", correction_prompt)

    def test_retry_success_returns_validated_groq_question(self):
        with patch.object(service, "_json_call", side_effect=[
            question_payload(difficulty="Impossible", resume_evidence="Uses SQL"),
            question_payload(difficulty="Hard", resume_evidence="Uses SQL"),
        ]) as call:
            result = service.generate_question("Analyst", "Requires SQL", "Uses SQL", "technical", 2, [])
        self.assertEqual(call.call_count, 2)
        self.assertEqual(result["difficulty"], "Hard")
        self.assertEqual(result["source"], "groq")

    def test_missing_fields_wrong_types_empty_and_malformed_responses_fall_back_once(self):
        invalid_responses = [
            {},
            question_payload(expected_topics="SQL"),
            question_payload(question=""),
        ]
        for invalid in invalid_responses:
            with self.subTest(invalid=invalid), patch.object(service, "_json_call", return_value=invalid) as call:
                result = service.generate_question("Data Analyst", "SQL", "", "technical", 1, [])
            self.assertEqual(call.call_count, 2)
            self.assertEqual(result["source"], "deterministic_fallback")
        with patch.object(service, "_json_call", side_effect=ValueError("Groq returned invalid interview JSON.")) as call:
            result = service.generate_question("Data Analyst", "SQL", "", "technical", 1, [])
        self.assertEqual(call.call_count, 2)
        self.assertEqual(result["source"], "deterministic_fallback")

    def test_provider_failure_uses_fallback_without_repeating_request(self):
        with patch.object(service, "_json_call", side_effect=RuntimeError("Groq timed out.")) as call:
            result = service.generate_question("Data Analyst", "Uses SQL", "", "technical", 1, [])
        call.assert_called_once()
        self.assertEqual(result["source"], "deterministic_fallback")
        self.assertEqual(result["fallback_reason"], "timeout")
        self.assertIn("SQL", result["expected_topics"])

    def test_evaluation_validates_and_returns_complete_zero_to_hundred_contract(self):
        with patch.object(service, "_json_call", return_value=evaluation_payload()) as call:
            result = service.evaluate_answer("Analyst", "SQL role", "Used SQL", "How use joins?", "I join on IDs.")
        self.assertEqual(result["score"], 82)
        self.assertEqual(result["score_breakdown"][0]["name"], "Technical correctness")
        self.assertEqual(result["score_breakdown"][0]["weight"], 40)
        self.assertEqual(result["strengths"], ["Technical correctness is demonstrated in this answer excerpt: “I join on IDs.”"])
        self.assertEqual(result["improvements"], ["Mention duplicate and null checks"])
        self.assertTrue(result["ideal_answer"])
        self.assertTrue(result["feedback"])
        self.assertEqual(result["good"], result["strengths"])  # compatibility for old readers
        self.assertEqual(result["resume_evidence"], ["Used SQL"])
        self.assertEqual(result["sample_answer_source"], "resume_grounded_suggestion")
        prompt = call.call_args.args[0]
        self.assertIn("I join on IDs.", prompt)
        self.assertIn("Situation, Task, Action, Result", prompt)
        self.assertIn("Direct answer, Explanation, Implementation", prompt)
        self.assertIn("Technical correctness", prompt)
        self.assertNotIn("Technical correctness: 40%", prompt)
        self.assertIn("Do not return a weight", prompt)
        self.assertEqual(call.call_args.args[1], service.EVALUATION_SCHEMA)
        breakdown_schema = service.EVALUATION_SCHEMA["properties"]["score_breakdown"]["items"]
        self.assertEqual(set(breakdown_schema["required"]), {"name", "score", "reason"})
        self.assertNotIn("weight", breakdown_schema["properties"])
        self.assertTrue(call.call_args.args[-1])
        self.assertEqual(call.call_args.kwargs["stage"], "answer_evaluation")
        self.assertIn("Google Cloud", prompt)
        self.assertIn("does not establish BigQuery experience", prompt)
        self.assertIn("EVERY ideal_answer_parts item MUST contain all three keys", prompt)
        self.assertIn("Never create or paraphrase a quote to fill the field", prompt)
        ideal_item_schema = service.EVALUATION_SCHEMA["properties"]["ideal_answer_parts"]["items"]
        self.assertEqual(set(ideal_item_schema["required"]), {"kind", "text", "source_quote"})
        self.assertIn("empty string for guidance or placeholders", ideal_item_schema["properties"]["source_quote"]["description"])

    def test_invalid_or_missing_evaluation_fields_are_rejected(self):
        invalid_payloads = [
            evaluation_payload(score_breakdown=evaluation_payload()["score_breakdown"][:-1]),
            evaluation_payload(score_breakdown=[
                {**item, "name": "Unexpected criterion"} if index == 0 else item
                for index, item in enumerate(evaluation_payload()["score_breakdown"])
            ]),
            evaluation_payload(score_breakdown=[
                *evaluation_payload()["score_breakdown"][:-1],
                evaluation_payload()["score_breakdown"][0],
            ]),
            evaluation_payload(score_breakdown=[{**item, "score": 101} if index == 0 else item
                                                 for index, item in enumerate(evaluation_payload()["score_breakdown"])]),
            evaluation_payload(score_breakdown=[{**item, "score": True} if index == 0 else item
                                                 for index, item in enumerate(evaluation_payload()["score_breakdown"])]),
            evaluation_payload(score_breakdown=[{**item, "score": 82.0} if index == 0 else item
                                                 for index, item in enumerate(evaluation_payload()["score_breakdown"])]),
            evaluation_payload(correctness=""),
            evaluation_payload(improvements="add checks"),
            evaluation_payload(feedback=""),
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload), patch.object(service, "_json_call", return_value=payload):
                with self.assertRaises(ValueError):
                    service.evaluate_answer("Analyst", "SQL role", "Used SQL", "Question?", "I join on IDs.")

    def test_each_category_uses_its_configured_rubric_and_weights_total_one_hundred(self):
        self.assertEqual(set(service.EVALUATION_RUBRICS), {"Technical", "Project", "Behavioral", "HR"})
        for category, rubric in service.EVALUATION_RUBRICS.items():
            with self.subTest(category=category):
                self.assertEqual(sum(weight for _, weight in rubric), 100)
                result = service._validate_evaluation(
                    evaluation_payload(category=category), "Used SQL", "How do you use this?", category, "I join on IDs.",
                )
                self.assertEqual(
                    [(item["name"], item["weight"]) for item in result["score_breakdown"]],
                    list(rubric),
                )
                self.assertTrue(all("weight" in item for item in result["score_breakdown"]))

    def test_weighted_score_is_calculated_in_python_and_ignores_provider_score(self):
        scores = [100, 80, 60, 40, 20]
        payload = evaluation_payload(category="Behavioral")
        payload["score_breakdown"] = [
            {"name": name, "score": score, "reason": "Evidence in the answer supports this rating."}
            for (name, _), score in zip(service.EVALUATION_RUBRICS["Behavioral"], scores)
        ]
        payload["score"] = 100  # Deliberately contradictory; the provider score is ignored.
        result = service._validate_evaluation(payload, "Used SQL", "Tell me about a challenge", "Behavioral", "I join on IDs.")
        self.assertEqual(result["score"], 63)
        self.assertEqual(result["score"], (sum(score * weight for score, (_, weight) in zip(scores, service.EVALUATION_RUBRICS["Behavioral"])) + 50) // 100)

    def test_blank_and_placeholder_answers_are_deterministic_and_do_not_call_groq(self):
        for answer in ("", "   ", "NA", "N/A", "I don't know.", "idk", "pass"):
            with self.subTest(answer=answer), patch.object(service, "_json_call") as call:
                result = service.evaluate_answer("Analyst", "SQL role", "Used SQL", "How use joins?", answer)
            call.assert_not_called()
            self.assertEqual(result["score"], 0)
            self.assertEqual(result["answer_assessment"], "no_answer")
            self.assertEqual(result["strengths"], [])
            self.assertEqual(result["good"], [])

    def test_partially_correct_answer_uses_partial_credit_with_weighted_score(self):
        payload = evaluation_payload(answer_assessment="partially_relevant")
        payload["score_breakdown"] = [
            {"name": name, "score": score, "reason": "Correct in part; one relevant detail is missing."}
            for (name, _), score in zip(service.EVALUATION_RUBRICS["Technical"], [75, 100, 50, 80, 0])
        ]
        with patch.object(service, "_json_call", return_value=payload):
            result = service.evaluate_answer("Analyst", "SQL role", "Used SQL", "How use joins?", "I join on IDs.")
        self.assertEqual(result["score"], 68)
        self.assertIn("Partially relevant", result["correctness"])

    def test_short_correct_technical_answer_can_score_well_without_an_example(self):
        payload = evaluation_payload(answer="A left join keeps every left-side row.", resume="")
        payload["answer_evidence"] = ["A left join keeps every left-side row."]
        payload["strengths"] = [{"criterion": "Technical correctness", "evidence_quote": "A left join keeps every left-side row."}]
        payload["score_breakdown"] = [
            {"name": name, "score": score, "reason": "The concise answer accurately explains the requested behavior."}
            for (name, _), score in zip(service.EVALUATION_RUBRICS["Technical"], [95, 100, 90, 70, 0])
        ]
        with patch.object(service, "_json_call", return_value=payload):
            result = service.evaluate_answer("Analyst", "SQL role", "", "What does a left join do?", "A left join keeps every left-side row.")
        self.assertEqual(result["score"], 83)
        self.assertEqual(result["resume_evidence"], [])
        self.assertEqual(result["sample_answer_source"], "personalize_outline")

    def test_sql_solution_is_not_penalized_for_lacking_a_separate_example(self):
        payload = evaluation_payload(resume="")
        payload["score_breakdown"] = [
            {"name": name, "score": score, "reason": "The submitted SQL solution demonstrates this criterion."}
            for (name, _), score in zip(
                service.EVALUATION_RUBRICS["Technical"], [90, 100, 90, 80, 0],
            )
        ]
        question = "Write a SQL query to return the second-highest salary from Employees."
        result = service._validate_evaluation(payload, "", question, "Technical", "SELECT MAX(salary) FROM Employees;")
        examples = result["score_breakdown"][-1]
        self.assertFalse(examples["applicable"])
        self.assertIsNone(examples["score"])
        self.assertEqual(examples["weight"], 10)
        self.assertIn("excluded from the score", examples["reason"])
        self.assertEqual(result["applicable_weight_total"], 90)
        self.assertEqual(result["score"], 91)

    def test_explicitly_requested_example_remains_applicable(self):
        payload = evaluation_payload(resume="")
        question = "Write a SQL query for the highest salary and give a separate example with sample rows."
        result = service._validate_evaluation(payload, "", question, "Technical", "SELECT MAX(salary) FROM Employees;")
        examples = result["score_breakdown"][-1]
        self.assertTrue(examples["applicable"])
        self.assertEqual(examples["score"], 82)
        self.assertEqual(result["applicable_weight_total"], 100)
        self.assertEqual(result["score"], 82)

    def test_suggested_answer_is_coherent_and_keeps_candidate_evidence_separate(self):
        answer = "I used ROW_NUMBER to assign sequential ranks."
        resume = "Built a SQL sales dashboard for coursework."
        payload = evaluation_payload(answer=answer, resume=resume)
        payload["ideal_answer_parts"] = [
            {"kind": "guidance", "text": "Use ROW_NUMBER when one fixed row position is required; add a unique tie-breaker for deterministic ordering.", "source_quote": ""},
            {"kind": "guidance", "text": "Explain that DENSE_RANK preserves ties and can return multiple rows at a rank.", "source_quote": ""},
            {"kind": "answer_fact", "text": answer, "source_quote": answer},
            {"kind": "resume_fact", "text": resume, "source_quote": resume},
        ]
        result = service._validate_evaluation(
            payload, resume, "How would you rank salaries in SQL?", "Technical", answer,
        )
        suggested = result["ideal_answer"]
        self.assertIn("Suggested answer (general guidance", suggested)
        self.assertLess(suggested.index("Use ROW_NUMBER"), suggested.index("Explain that DENSE_RANK"))
        self.assertEqual(suggested.count("Evidence from your submitted answer"), 1)
        self.assertNotIn("Your submitted answer states:", suggested)
        self.assertIn(f"Evidence from your submitted answer (verbatim): “{answer}”", suggested)
        self.assertIn(f"Relevant resume context (not proof it was part of your answer): “{resume}”", suggested)

    def test_sql_feedback_prompt_distinguishes_correctness_from_style_and_ranking_semantics(self):
        with patch.object(service, "_json_call", return_value=evaluation_payload()) as call:
            service.evaluate_answer(
                "Analyst", "SQL role", "Used SQL", "Write a SQL query to rank salaries.",
                "SELECT ROW_NUMBER() OVER (ORDER BY salary DESC) FROM employees;",
            )
        prompt = call.call_args.args[0]
        self.assertIn("requested working solution first", prompt)
        self.assertIn("do not require or add a separate example unless the question asks for one", prompt)
        self.assertIn("DENSE_RANK preserves ties while ROW_NUMBER assigns unique sequential row numbers", prompt)
        self.assertIn("Distinguish correctness issues from optional style improvements", prompt)

    def test_irrelevant_answer_is_scored_zero_and_does_not_receive_strengths(self):
        payload = evaluation_payload(answer="I enjoy music.", answer_assessment="unrelated")
        with patch.object(service, "_json_call", return_value=payload):
            result = service.evaluate_answer("Analyst", "SQL role", "Used SQL", "How use joins?", "I enjoy music.")
        self.assertEqual(result["score"], 0)
        self.assertTrue(all(item["score"] == 0 for item in result["score_breakdown"]))
        self.assertEqual(result["strengths"], [])
        self.assertIn("did not address the question", result["correctness"])

    def test_evaluation_provider_failure_preserves_retry_contract(self):
        with patch.object(service, "_json_call", side_effect=RuntimeError("Groq timeout.")) as call:
            with self.assertRaisesRegex(RuntimeError, "Groq timeout"):
                service.evaluate_answer("Analyst", "SQL role", "Resume", "Question?", "My answer")
        call.assert_called_once()
        self.assertTrue(call.call_args.args[-1])

    def test_resume_profile_extracts_skills_projects_education_internships_and_awards(self):
        profile = service.extract_resume_profile(
            "Skills\nPython, SQL\nProjects\nBuilt a sales dashboard in Python\n"
            "Internships\nSupported weekly reports\nEducation\nBSc Statistics\nAchievements\nWon a college prize"
        )
        self.assertEqual(profile["recognized_skills"], ["Python", "SQL", "Statistics"])
        self.assertEqual(profile["projects"], ["Built a sales dashboard in Python"])
        self.assertEqual(profile["experience"], ["Supported weekly reports"])
        self.assertEqual(profile["education"], ["BSc Statistics"])
        self.assertEqual(profile["achievements"], ["Won a college prize"])

    def test_fabricated_resume_fact_is_rejected_and_technical_numbers_are_not_filtered(self):
        payload = evaluation_payload(answer="I would return HTTP 404 when a resource is missing.")
        payload["answer_evidence"] = ["I would return HTTP 404 when a resource is missing."]
        payload["strengths"] = [{
            "criterion": "Technical correctness", "evidence_quote": "I would return HTTP 404 when a resource is missing."
        }]
        payload["ideal_answer_parts"] = [
            {"kind": "guidance", "text": "For this technical example, explain when HTTP 404 is appropriate.", "source_quote": ""},
            {"kind": "resume_fact", "text": "Increased sales by 40%", "source_quote": "Increased sales by 40%"},
        ]
        result = service._validate_evaluation(
            payload, "Used SQL", "What status should a missing API resource return?", "Technical",
            "I would return HTTP 404 when a resource is missing.",
        )
        self.assertNotIn("Increased sales by 40%", result["ideal_answer"])
        self.assertIn("Suggested answer (general guidance", result["ideal_answer"])

        payload["ideal_answer_parts"] = [
            {"kind": "guidance", "text": "Explain why HTTP 404 indicates that the requested resource was not found.", "source_quote": ""},
            {"kind": "placeholder", "text": "[Add a relevant example you can verify.]", "source_quote": ""},
        ]
        result = service._validate_evaluation(
            payload, "Used SQL", "What status should a missing API resource return?", "Technical",
            "I would return HTTP 404 when a resource is missing.",
        )
        self.assertIn("HTTP 404", result["ideal_answer"])

    def test_missing_source_quote_omits_candidate_fact_but_keeps_safe_guidance(self):
        answer = "I would use the existing service to validate the response."
        resume = "Built a small API project."
        payload = evaluation_payload(answer=answer, resume=resume)
        payload["ideal_answer_parts"] = [
            {"kind": "answer_fact", "text": "I used BigQuery."},
            {"kind": "resume_fact", "text": resume},
            {"kind": "guidance", "text": "Explain the validation steps and their purpose."},
            {"kind": "placeholder", "text": "[Add a result you can verify.]"},
        ]
        result = service._validate_evaluation(payload, resume, "How do you validate an API response?", "Technical", answer)
        self.assertIn("Suggested answer (general guidance", result["ideal_answer"])
        self.assertIn("Explain the validation steps and their purpose.", result["ideal_answer"])
        self.assertIn("[Add a result you can verify.]", result["ideal_answer"])
        self.assertNotIn("I used BigQuery", result["ideal_answer"])
        self.assertNotIn("Relevant resume detail", result["ideal_answer"])

    def test_invalid_ideal_answer_parts_are_omitted_and_all_invalid_parts_use_safe_outline(self):
        answer = "I validate the response status and required fields."
        question = "How would you validate an API response?"
        payload = evaluation_payload(answer=answer, resume="")
        payload["ideal_answer_parts"] = [
            None,
            {"kind": "answer_fact", "text": answer, "source_quote": "Not an exact quote."},
            {"kind": "resume_fact", "text": "Used BigQuery", "source_quote": "Used BigQuery"},
            {"kind": "placeholder", "text": "A made-up personal result", "source_quote": ""},
            {"kind": "unsupported_kind", "text": "Unsupported claim", "source_quote": ""},
        ]
        result = service._validate_evaluation(payload, "", question, "Technical", answer)
        self.assertIn(question, result["ideal_answer"])
        self.assertIn("Add a real example", result["ideal_answer"])
        self.assertNotIn("BigQuery", result["ideal_answer"])
        self.assertNotIn("Unsupported claim", result["ideal_answer"])

    def test_valid_ideal_answer_parts_keep_answer_resume_guidance_and_placeholder_distinct(self):
        answer = "I compare the response status and required fields."
        resume = "Built a Flask API for coursework."
        payload = evaluation_payload(answer=answer, resume=resume)
        payload["ideal_answer_parts"] = [
            {"kind": "guidance", "text": "Explain the expected status and validation checks.", "source_quote": ""},
            {"kind": "answer_fact", "text": answer, "source_quote": answer},
            {"kind": "resume_fact", "text": resume, "source_quote": resume},
            {"kind": "placeholder", "text": "[Add only an outcome you can verify.]", "source_quote": ""},
        ]
        result = service._validate_evaluation(payload, resume, "How would you validate an API response?", "Technical", answer)
        self.assertIn("Suggested answer (general guidance", result["ideal_answer"])
        self.assertIn(f"Evidence from your submitted answer (verbatim): “{answer}”", result["ideal_answer"])
        self.assertIn(f"Relevant resume context (not proof it was part of your answer): “{resume}”", result["ideal_answer"])
        self.assertIn("[Add only an outcome you can verify.]", result["ideal_answer"])

    def test_strengths_require_exact_answer_evidence_and_no_resume_fact_is_treated_as_answer(self):
        payload = evaluation_payload(answer="I check the join key.")
        payload["answer_evidence"] = ["I check the join key."]
        payload["strengths"] = [{"criterion": "Technical correctness", "evidence_quote": "Used SQL"}]
        result = service._validate_evaluation(payload, "Used SQL", "How do you use SQL?", "Technical", "I check the join key.")
        self.assertEqual(result["strengths"], [])
        self.assertEqual(result["good"], [])

    def test_invalid_strengths_are_omitted_and_valid_exact_quotes_are_kept(self):
        answer = "I JOIN  on IDs, then check the row count."
        payload = evaluation_payload(answer=answer)
        payload["strengths"] = [
            None,
            {"criterion": "Technical correctness", "evidence_quote": "I match records with keys."},
            {"criterion": "Not a criterion", "evidence_quote": answer},
            {"criterion": "Technical correctness", "evidence_quote": "i join on IDs, then check the row count."},
        ]
        result = service._validate_evaluation(payload, "Used SQL", "How do you validate a join?", "Technical", answer)
        self.assertEqual(len(result["strengths"]), 1)
        self.assertIn("“i join on IDs, then check the row count.”", result["strengths"][0])

    def test_answer_evidence_keeps_only_bounded_exact_matches_without_rejecting_evaluation(self):
        answer = "I checked NULLs, then shared the result."
        payload = evaluation_payload(answer=answer)
        payload["answer_evidence"] = [
            "I checked NULLs",                    # Valid excerpt.
            "I checked NULLs then shared it",     # Punctuation/text mismatch.
            None,
            "   ",
            "x" * 241,
            {"quote": "I shared the result"},
        ]
        result = service._validate_evaluation(payload, "Used SQL", "How did you validate it?", "Technical", answer)
        self.assertEqual(result["score"], 82)
        self.assertEqual(result["answer_evidence"], ["I checked NULLs"])
        self.assertEqual(len(result["strengths"]), 1)

    def test_missing_or_malformed_answer_evidence_is_safe_and_empty(self):
        missing = object()
        for evidence in (missing, None, "I checked the result", {}, 12, [], [None, "", "not in answer"]):
            with self.subTest(evidence=type(evidence).__name__):
                payload = evaluation_payload(answer="I checked the row count.")
                if evidence is missing:
                    payload.pop("answer_evidence")
                else:
                    payload["answer_evidence"] = evidence
                result = service._validate_evaluation(
                    payload, "Used SQL", "How did you validate it?", "Technical", "I checked the row count."
                )
                self.assertEqual(result["answer_evidence"], [])

    def test_answer_evidence_unicode_normalization_does_not_ignore_punctuation(self):
        answer = "I reviewed cafe\u0301 data; then shared the candidate’s summary."
        payload = evaluation_payload(answer=answer)
        payload["answer_evidence"] = [
            "I reviewed café data",                       # Canonically equivalent NFC/NFD text.
            "I reviewed café data, then shared it.",      # Punctuation differs.
            "the candidate's summary",                    # Curly and straight apostrophes differ.
        ]
        result = service._validate_evaluation(payload, "Used SQL", "How did you review it?", "Technical", answer)
        self.assertEqual(result["answer_evidence"], ["I reviewed café data"])

    def test_candidate_answer_fact_cannot_claim_unstated_bigquery_experience(self):
        answer = "I used Google Cloud to host the application."
        payload = evaluation_payload(answer=answer, resume="Used SQL")
        payload["answer_evidence"] = [answer]
        payload["ideal_answer_parts"] = [
            {"kind": "answer_fact", "text": "I used BigQuery.", "source_quote": "I used BigQuery."},
        ]
        result = service._validate_evaluation(
            payload, "Used SQL", "Which cloud technology did you use?", "Technical", answer,
        )
        self.assertNotIn("I used BigQuery", result["ideal_answer"])
        self.assertNotIn("Your submitted answer states", result["ideal_answer"])

    def test_resume_fact_remains_distinct_from_submitted_answer_fact(self):
        answer = "I would validate the result before sharing it."
        resume = "Built SQL reports for a class project."
        payload = evaluation_payload(answer=answer, resume=resume)
        payload["answer_evidence"] = [answer]
        payload["strengths"] = [{"criterion": "Technical correctness", "evidence_quote": answer}]
        payload["resume_evidence"] = [{"quote": resume, "relevance_reason": "It gives related SQL context."}]
        payload["ideal_answer_parts"] = [
            {"kind": "answer_fact", "text": answer, "source_quote": answer},
            {"kind": "resume_fact", "text": resume, "source_quote": resume},
        ]
        result = service._validate_evaluation(payload, resume, "How would you validate a result?", "Technical", answer)
        self.assertIn("Evidence from your submitted answer (verbatim)", result["ideal_answer"])
        self.assertIn("Relevant resume context (not proof it was part of your answer)", result["ideal_answer"])
        self.assertEqual(result["answer_evidence"], [answer])

    def test_resume_evidence_must_be_exact_and_include_question_relevance(self):
        payload = evaluation_payload()
        payload["resume_evidence"] = [{"quote": "Used SQL in projects", "relevance_reason": "SQL relates to the question."}]
        with self.assertRaisesRegex(ValueError, "resume evidence"):
            service._validate_evaluation(payload, "Used SQL", "How do you use SQL?", "Technical", "I join on IDs.")

    def test_missing_resume_evidence_uses_clear_answer_outline(self):
        payload = evaluation_payload(resume="")
        result = service._validate_evaluation(payload, "", "How would you handle this task?", "Technical", "I join on IDs.")
        self.assertEqual(result["sample_answer_source"], "personalize_outline")
        self.assertIn("Add a real example", result["ideal_answer"])

    def test_long_ai_feedback_is_clipped_readably_instead_of_failing(self):
        payload = evaluation_payload(feedback="Keep the answer focused. " * 60)
        result = service._validate_evaluation(payload, "Used SQL", "How do you use SQL?", "Technical", "I join on IDs.")
        self.assertEqual(result["sample_answer_source"], "resume_grounded_suggestion")
        self.assertLessEqual(len(result["ideal_answer"]), 900)
        self.assertLessEqual(len(result["feedback"]), 300)

    def test_schema_is_strict_closed_and_every_field_is_required(self):
        self.assertTrue(service.QUESTION_SCHEMA["additionalProperties"] is False)
        self.assertEqual(set(service.QUESTION_SCHEMA["required"]), set(service.QUESTION_SCHEMA["properties"]))
        self.assertEqual(set(service.EVALUATION_SCHEMA["required"]), set(service.EVALUATION_SCHEMA["properties"]))
        self.assertIn("ideal_answer_parts", service.EVALUATION_SCHEMA["required"])
        self.assertNotIn("score", service.EVALUATION_SCHEMA["required"])  # Python calculates the public score.
        self.assertFalse(service.EVALUATION_SCHEMA["additionalProperties"])


if __name__ == "__main__":
    unittest.main()

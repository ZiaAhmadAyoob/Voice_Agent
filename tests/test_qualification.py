import unittest

from langchain_agent.qualification import (
    QUALIFICATION_DIMENSIONS,
    evaluate_opportunity,
)


class EvaluateOpportunityTests(unittest.TestCase):
    def test_documented_score_threshold_boundaries(self):
        assessments = {
            4: "low current fit; do not force a sales cycle",
            5: "early-stage or weakly qualified; nurture without heavy solutioning",
            8: "early-stage or weakly qualified; nurture without heavy solutioning",
            9: "promising but incomplete; continue focused discovery",
            12: "promising but incomplete; continue focused discovery",
            13: "strong opportunity; prioritize human follow-up and solution discovery",
            16: "strong opportunity; prioritize human follow-up and solution discovery",
        }

        for expected_score, expected_assessment in assessments.items():
            with self.subTest(score=expected_score):
                remaining = expected_score
                scores = {}
                for dimension in QUALIFICATION_DIMENSIONS:
                    scores[dimension] = min(remaining, 2)
                    remaining -= scores[dimension]

                self.assertEqual(
                    evaluate_opportunity(scores),
                    (expected_score, expected_assessment),
                )

    def test_rejects_missing_dimensions_and_out_of_range_scores(self):
        with self.assertRaises(ValueError):
            evaluate_opportunity({})

        scores = dict.fromkeys(QUALIFICATION_DIMENSIONS, 2)
        scores["urgency"] = 3
        with self.assertRaises(ValueError):
            evaluate_opportunity(scores)


if __name__ == "__main__":
    unittest.main()

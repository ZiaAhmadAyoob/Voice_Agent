from collections.abc import Mapping


QUALIFICATION_DIMENSIONS = (
    "problem_severity",
    "process_clarity",
    "data_system_access",
    "sponsor",
    "urgency",
    "economic_value",
    "technical_feasibility",
    "governance_adoption",
)


def evaluate_opportunity(scores: Mapping[str, int]) -> tuple[int, str]:
    """Validate and total the eight 0-to-2 opportunity dimensions."""
    if set(scores) != set(QUALIFICATION_DIMENSIONS):
        raise ValueError("Provide a score for each of the eight qualification dimensions.")

    if any(type(score) is not int or score not in (0, 1, 2) for score in scores.values()):
        raise ValueError("Each qualification score must be 0, 1, or 2.")

    total = sum(scores.values())
    if total >= 13:
        assessment = "strong opportunity; prioritize human follow-up and solution discovery"
    elif total >= 9:
        assessment = "promising but incomplete; continue focused discovery"
    elif total >= 5:
        assessment = "early-stage or weakly qualified; nurture without heavy solutioning"
    else:
        assessment = "low current fit; do not force a sales cycle"

    return total, assessment

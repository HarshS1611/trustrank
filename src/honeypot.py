"""Detects honeypot candidates: profiles with subtly impossible internal
contradictions, planted as traps in the TrustRank dataset (per
data/README.docx: "~80 honeypots with subtly impossible profiles").

Honeypots aren't bad-fit candidates -- they're profiles that couldn't
exist in reality. Each check below looks for a specific kind of internal
impossibility rather than anything related to job fit.

Known gap, found via hand-labeling (see src/eval.py): CAND_0000031 scored
74.4 (would-be top-5) but was hand-labeled 0 because its Uber/Transportation
role description is a verbatim copy of its food-delivery role's description
("discovery feed" content makes no sense for that industry). This module
does not detect narrative inconsistency across career_history entries --
only structural/numeric impossibilities. A detector wasn't built for this:
duplicate descriptions occur in 36% of the full 100k pool (a synthetic-data
generation artifact, not a rare trap), and most of those are presumably
harmless template reuse rather than fabrication. Distinguishing the two
would need a content-level industry-contradiction check, which risks being
its own fragile heuristic rather than a real fix.
"""

from datetime import datetime

_TODAY = datetime(2026, 6, 23)


def _has_unassessed_skill(candidate):
    """Checks for a skill_assessment_score on a skill the candidate
    doesn't list. Redrob can only assess a skill the candidate has
    actually added to their profile, so a score for an absent skill is
    a data impossibility, not a real candidate behavior.
    """
    skill_names = {s.get("name") for s in candidate.get("skills", [])}
    assessments = candidate.get("redrob_signals", {}).get("skill_assessment_scores", {})
    return any(skill not in skill_names for skill in assessments)


def _has_duration_mismatch(candidate):
    """Checks whether any career_history entry's stated duration_months
    disagrees with the duration implied by its own start_date/end_date.
    A large mismatch means the record's two ways of expressing the same
    fact contradict each other -- a sign the profile was fabricated
    rather than lived.
    """
    for role in candidate.get("career_history", []):
        start = datetime.strptime(role["start_date"], "%Y-%m-%d")
        end_str = role.get("end_date")
        end = datetime.strptime(end_str, "%Y-%m-%d") if end_str else _TODAY
        implied_months = (end.year - start.year) * 12 + (end.month - start.month)
        if abs(implied_months - role.get("duration_months", implied_months)) > 6:
            return True
    return False


def _has_extreme_skill_tenure(candidate):
    """Checks whether the candidate claims to have used a skill for far
    longer than their entire career has lasted. A small overshoot is
    plausible (e.g. a skill picked up before their first job started),
    but using a skill for roughly 5x their total years of experience is
    not -- it implies time travel, not rounding noise.
    """
    years = candidate.get("profile", {}).get("years_of_experience", 0)
    if years <= 0:
        return False
    max_skill_months = max(
        (s.get("duration_months", 0) for s in candidate.get("skills", [])), default=0
    )
    return max_skill_months / (years * 12) >= 4.9


def _has_invalid_education_dates(candidate):
    """Checks for an education entry whose end_year precedes its
    start_year. A degree can't finish before it starts.
    """
    return any(
        edu["end_year"] < edu["start_year"] for edu in candidate.get("education", [])
    )


def _has_overlapping_current_roles(candidate):
    """Checks for more than one career_history entry marked is_current.
    A candidate can hold exactly one current full-time role at a time.
    """
    current_count = sum(1 for role in candidate.get("career_history", []) if role.get("is_current"))
    return current_count > 1


def check_honeypot(candidate):
    """Runs all impossibility checks on a candidate and returns whether
    it's a honeypot, along with which checks tripped.

    Any single tripped check is sufficient -- these are impossibilities,
    not soft signals to be combined or weighed against each other.
    """
    checks = {
        "unassessed_skill": _has_unassessed_skill(candidate),
        "duration_mismatch": _has_duration_mismatch(candidate),
        "extreme_skill_tenure": _has_extreme_skill_tenure(candidate),
        "invalid_education_dates": _has_invalid_education_dates(candidate),
        "overlapping_current_roles": _has_overlapping_current_roles(candidate),
    }
    reasons = [name for name, tripped in checks.items() if tripped]
    return {"is_honeypot": bool(reasons), "reasons": reasons}

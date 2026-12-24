"""Deterministic candidate-vs-job-description scoring for TrustRank.

Candidates follow the schema in data/candidate_schema.json (profile,
career_history, education, skills, redrob_signals). No ML libraries are
used -- every component is plain stdlib logic so scores are explainable
and reproducible.
"""

from datetime import date, datetime

_SKILL_WEIGHTS = {
    "beginner": 0.4,
    "intermediate": 0.7,
    "advanced": 0.9,
    "expert": 1.0,
}

_GENERIC_ROLE_WORDS = {
    "engineer", "manager", "specialist", "officer", "lead", "senior",
    "staff", "junior", "scientist", "analyst", "developer", "architect",
}

# Pure consulting/services shops named explicitly in this JD as a
# disqualifier when someone's *entire* career has been spent at one.
_CONSULTING_FIRMS = {"tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini"}

_WORK_MODE_COMPAT = {
    # (jd_work_mode, candidate_preferred_work_mode) -> compatibility 0-1
    ("remote", "remote"): 1.0,
    ("remote", "flexible"): 0.9,
    ("remote", "hybrid"): 0.4,
    ("remote", "onsite"): 0.1,
    ("hybrid", "hybrid"): 1.0,
    ("hybrid", "flexible"): 0.9,
    ("hybrid", "remote"): 0.5,
    ("hybrid", "onsite"): 0.6,
    ("onsite", "onsite"): 1.0,
    ("onsite", "flexible"): 0.8,
    ("onsite", "hybrid"): 0.5,
    ("onsite", "remote"): 0.1,
}


def _normalize(text):
    return text.strip().lower()


def _parse_date(value):
    """Parses an ISO date string, returning None if it can't be parsed."""
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        return None


def _skill_match_score(candidate, jd_requirements):
    """Checks how much of the JD's required and preferred skill list the
    candidate covers, weighted by how proficient they are in each skill.

    Required skills matter far more than preferred ones because they
    represent hard must-haves for the role; proficiency weighting rewards
    candidates who have actually mastered a skill over one who merely
    lists it.
    """
    candidate_skills = {
        _normalize(s.get("name", "")): _SKILL_WEIGHTS.get(s.get("proficiency"), 0.5)
        for s in candidate.get("skills", [])
    }

    required = [_normalize(s) for s in jd_requirements.get("required_skills", [])]
    preferred = [_normalize(s) for s in jd_requirements.get("preferred_skills", [])]

    required_score = 1.0
    if required:
        required_score = sum(candidate_skills.get(skill, 0.0) for skill in required) / len(required)

    preferred_score = 1.0
    if preferred:
        preferred_score = sum(candidate_skills.get(skill, 0.0) for skill in preferred) / len(preferred)

    return 100 * (0.8 * required_score + 0.2 * preferred_score)


def _title_career_fit_score(candidate, jd_requirements, consulting_penalty=True):
    """Checks whether the candidate's current and past job titles align
    with the titles the JD is hiring for.

    Exact title matches are the strongest signal of career fit; partial
    word overlap (e.g. "Senior Backend Engineer" vs "Backend Engineer")
    still counts since seniority modifiers shouldn't tank an otherwise
    good match. Current title is weighted more than historical titles
    since it reflects the candidate's present scope and seniority.
    """
    jd_titles = [_normalize(t) for t in jd_requirements.get("titles", [])]
    if not jd_titles:
        return 100.0

    # Generic role words ("engineer", "manager", ...) are stripped before
    # comparing titles -- otherwise any two "X Engineer" titles share that
    # word and look similar regardless of domain (a Civil Engineer and an
    # ML Engineer both contain "engineer"). Only domain words like "ml",
    # "nlp", or "vision" should count as a real signal.
    jd_title_tokens = [
        set(t.split()) - _GENERIC_ROLE_WORDS for t in jd_titles
    ]

    def title_similarity(title):
        title = _normalize(title)
        if not title:
            return 0.0
        if title in jd_titles:
            return 1.0
        title_tokens = set(title.split()) - _GENERIC_ROLE_WORDS
        if not title_tokens:
            return 0.0
        best = 0.0
        for tokens in jd_title_tokens:
            if not tokens:
                continue
            overlap = len(title_tokens & tokens) / len(tokens | title_tokens)
            best = max(best, overlap)
        return best

    current_title = candidate.get("profile", {}).get("current_title", "")
    current_score = title_similarity(current_title)

    history_titles = [h.get("title", "") for h in candidate.get("career_history", [])]
    history_score = max((title_similarity(t) for t in history_titles), default=0.0)

    score = 100 * (0.7 * current_score + 0.3 * history_score)

    if consulting_penalty and _is_consulting_only_career(candidate):
        score *= 0.5

    return score


def _is_consulting_only_career(candidate):
    """Checks whether every role in the candidate's career history was at
    a pure IT-services/consulting firm (TCS, Infosys, Wipro, Accenture,
    Cognizant, Capgemini). This JD explicitly disqualifies consulting-only
    careers but says prior product-company experience is fine -- so this
    only trips when there's no such experience anywhere in the history,
    and it's a 0.5x penalty rather than a hard zero per the JD's wording.
    """
    history = candidate.get("career_history", [])
    if not history:
        return False
    return all(_normalize(role.get("company", "")) in _CONSULTING_FIRMS for role in history)


def _experience_fit_score(candidate, jd_requirements):
    """Checks whether the candidate's total years of experience falls
    within the JD's expected range.

    Being under-experienced is penalized more steeply than being
    over-experienced, since a candidate who lacks the required years is
    more likely to struggle with role scope, while an overqualified
    candidate is merely a softer (often acceptable) mismatch.
    """
    years = candidate.get("profile", {}).get("years_of_experience", 0)
    min_years = jd_requirements.get("min_years", 0)
    max_years = jd_requirements.get("max_years", min_years + 10)

    if min_years <= years <= max_years:
        return 100.0

    if years < min_years:
        gap = min_years - years
        return max(0.0, 100 - gap * 25)

    gap = years - max_years
    return max(0.0, 100 - gap * 10)


def _behavioral_availability_score(candidate):
    """Checks platform-engagement signals that indicate how responsive
    and reachable a candidate currently is.

    Recruiter response rate and interview completion rate reflect how
    likely the candidate is to actually engage if contacted; recent
    activity and a short notice period indicate they could realistically
    start a process soon. This component does NOT look at open_to_work --
    that flag is applied separately as a multiplier on the final score,
    since being closed to work should suppress the whole ranking rather
    than just one component.
    """
    signals = candidate.get("redrob_signals", {})

    response_rate = signals.get("recruiter_response_rate", 0.0)
    interview_rate = signals.get("interview_completion_rate", 0.0)

    notice_period = signals.get("notice_period_days", 90)
    notice_score = max(0.0, 1 - notice_period / 90)

    last_active = _parse_date(signals.get("last_active_date"))
    if last_active is None:
        recency_score = 0.0
    else:
        days_inactive = (date.today() - last_active).days
        recency_score = max(0.0, 1 - days_inactive / 60)

    return 100 * (
        0.35 * response_rate
        + 0.25 * interview_rate
        + 0.2 * notice_score
        + 0.2 * recency_score
    )


def _location_workmode_fit_score(candidate, jd_requirements):
    """Checks whether the candidate's location and work-mode preference
    are compatible with what the JD requires.

    A direct location match always satisfies the location half; if it
    doesn't match, willingness to relocate still earns partial credit.
    Work-mode compatibility uses a lookup of how well each candidate
    preference (remote/hybrid/onsite/flexible) suits the JD's required
    mode, since e.g. a remote-only candidate is a poor fit for an onsite
    role but a flexible candidate fits almost anything.
    """
    signals = candidate.get("redrob_signals", {})
    profile = candidate.get("profile", {})

    jd_location = _normalize(jd_requirements.get("location", ""))
    candidate_location = _normalize(profile.get("location", ""))

    if not jd_location:
        location_score = 1.0
    elif jd_location == candidate_location:
        location_score = 1.0
    elif signals.get("willing_to_relocate"):
        location_score = 0.5
    else:
        location_score = 0.0

    jd_work_mode = _normalize(jd_requirements.get("work_mode", ""))
    candidate_work_mode = _normalize(signals.get("preferred_work_mode", ""))
    work_mode_score = _WORK_MODE_COMPAT.get((jd_work_mode, candidate_work_mode), 0.5)

    return 100 * (0.5 * location_score + 0.5 * work_mode_score)


DEFAULT_WEIGHTS = {
    "skill": 0.35,
    "title": 0.25,
    "experience": 0.15,
    "behavioral": 0.15,
    "location": 0.10,
}


def score_candidate(candidate, jd_requirements, weights=None, consulting_penalty=True):
    """Scores a candidate against a job description's requirements,
    returning a float in [0, 100].

    Combines five weighted components -- skill_match (35%),
    title_career_fit (25%), experience_fit (15%), behavioral_availability
    (15%), and location_workmode_fit (10%) -- into a single weighted sum.
    If the candidate is not open to work, the whole result is scaled by
    0.4 rather than zeroed out: such a candidate could still change their
    mind or be worth a speculative outreach, so they shouldn't be
    indistinguishable from a true zero-fit candidate.
    """
    w = DEFAULT_WEIGHTS if weights is None else weights
    skill = _skill_match_score(candidate, jd_requirements)

    weighted_sum = (
        w["skill"] * skill
        + w["title"] * _title_career_fit_score(candidate, jd_requirements, consulting_penalty)
        + w["experience"] * _experience_fit_score(candidate, jd_requirements)
        + w["behavioral"] * _behavioral_availability_score(candidate)
        + w["location"] * _location_workmode_fit_score(candidate, jd_requirements)
    )

    # A candidate matching almost none of the required skills cannot be
    # a real fit no matter how available or experienced they are --
    # cap the total so other components can't compensate for missing
    # the role's actual hard requirements.
    if skill < 15.0:
        weighted_sum = min(weighted_sum, 25.0)

    open_to_work = candidate.get("redrob_signals", {}).get("open_to_work_flag", True)
    if not open_to_work:
        weighted_sum *= 0.4

    return max(0.0, min(100.0, weighted_sum))

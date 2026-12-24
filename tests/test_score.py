import json

import pytest

from src.ablate import _without
from src.honeypot import check_honeypot
from src.rank import JD_REQUIREMENTS
from src.score import DEFAULT_WEIGHTS, score_candidate

CANDIDATES = json.load(open("data/sample_candidates.json"))


def test_default_weights_sum_to_one():
    assert sum(DEFAULT_WEIGHTS.values()) == pytest.approx(1.0)


def test_explicit_default_weights_match_the_default():
    for c in CANDIDATES:
        assert score_candidate(c, JD_REQUIREMENTS) == score_candidate(c, JD_REQUIREMENTS, dict(DEFAULT_WEIGHTS))


@pytest.mark.parametrize("component", list(DEFAULT_WEIGHTS))
def test_removing_a_component_keeps_the_total_weight(component):
    w = _without(component)
    assert w[component] == 0.0 and sum(w.values()) == pytest.approx(1.0)
    rest = [k for k in DEFAULT_WEIGHTS if k != component]
    ratios = {k: w[k] / DEFAULT_WEIGHTS[k] for k in rest}
    assert max(ratios.values()) == pytest.approx(min(ratios.values()))


def test_scores_stay_in_range():
    for c in CANDIDATES:
        assert 0.0 <= score_candidate(c, JD_REQUIREMENTS) <= 100.0


def test_not_open_to_work_scales_the_score():
    c = json.loads(json.dumps(CANDIDATES[0]))
    c["redrob_signals"]["open_to_work_flag"] = True
    open_score = score_candidate(c, JD_REQUIREMENTS)
    c["redrob_signals"]["open_to_work_flag"] = False
    assert score_candidate(c, JD_REQUIREMENTS) == pytest.approx(open_score * 0.4)


def test_impossible_education_dates_are_a_honeypot():
    c = json.loads(json.dumps(CANDIDATES[0]))
    c["education"] = [{**(c.get("education") or [{}])[0], "start_year": 2020, "end_year": 2016}]
    assert "invalid_education_dates" in check_honeypot(c)["reasons"]


def test_two_current_roles_are_a_honeypot():
    c = json.loads(json.dumps(CANDIDATES[0]))
    role = {**c["career_history"][0], "is_current": True}
    c["career_history"] = [role, dict(role)]
    assert "overlapping_current_roles" in check_honeypot(c)["reasons"]

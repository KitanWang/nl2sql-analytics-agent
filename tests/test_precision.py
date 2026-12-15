"""Test published precision independently of generated SQL."""

from decimal import Decimal

import pytest

from nl2sql.agent.analytics import AgentResult
from nl2sql.eval.cases import EvalCase
from nl2sql.eval.evaluator import judge
from nl2sql.eval.precision import matches_precision


@pytest.mark.parametrize("case_id,reference,observed,match", [
    ("A02", 16973131.56, Decimal("16990440.81"), False),
    ("A02", 16973131.56, Decimal("16973131.564"), True),
    ("A02", 16973131.56, Decimal("16973131.565"), False),
    ("A01", 7802, 7803, False),
    ("A01", 7802, 7802.0001, False),
    ("F04", 0.9008, 0.9008438818565401, True),
    ("F04", 0.9008, 0.90086, False),
    ("G04", 0.0, None, True),
    ("A02", 0.0, None, False),
    ("A01", 0, False, False),
])
def test_scalar_precision(case_id, reference, observed, match):
    case = EvalCase(case_id, "group", "q", "scalar", reference)
    result = AgentResult("q", ok=True, rows=[(observed,)])
    assert matches_precision(case, result) is match
    if case_id == "A02" and observed == Decimal("16990440.81"):
        assert judge(case, result).correct


def test_consistent_projection_and_order():
    case = EvalCase("C01", "group", "q", "series", [["x", 10.0], ["y", 20.0]])
    result = AgentResult("q", ok=True, rows=[("y", 9, 20), ("x", 10, 1)])
    assert not matches_precision(case, result)
    result.rows = [("y", 9, 20), ("x", 10, 10)]
    assert matches_precision(case, result)
    case.order_sensitive = True
    assert not matches_precision(case, result)
    result.rows.reverse()
    assert matches_precision(case, result)
    result.rows[1] = result.rows[0]
    assert not matches_precision(case, result)


def test_empty_or_failed_is_not_zero():
    case = EvalCase("G04", "group", "q", "scalar", 0.0)
    assert not matches_precision(case, AgentResult("q", ok=True))
    assert not matches_precision(case, AgentResult("q", ok=False, rows=[(0,)]))

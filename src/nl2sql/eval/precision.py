"""Score the benchmark at its published precision, separately from relative tolerance."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from nl2sql.agent.analytics import AgentResult
from nl2sql.eval.cases import EvalCase
from nl2sql.eval.evaluator import _key, _normalize_expected

# The reference builder rounds these metrics to four decimal places.
RATIOS = frozenset({"B04", "D02", "D08", "F01", "F02", "F03", "F04", "F05"})


def _metric(value, unit):
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = Decimal(str(value))
        if not number.is_finite():
            return None
        return number.quantize(unit, rounding=ROUND_HALF_UP) if unit else number
    except InvalidOperation:
        return None


def matches_precision(case: EvalCase, result: AgentResult) -> bool:
    """Compare scalars or a key/metric projection shared by every returned row."""
    if not result.ok:
        return False
    rows = result.rows
    expected = _normalize_expected(case.expected)
    if len(rows) != len(expected) or not rows or not rows[0]:
        return False
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        return False
    if case.id in RATIOS:
        unit = Decimal("0.0001")
    elif isinstance(expected[0][-1], int):
        unit = None  # Counts must agree without rounding.
    else:
        unit = Decimal("0.01")
    if case.kind == "scalar":
        if case.id == "G04" and rows[0][0] is None:
            return True  # SUM on the out-of-range month is explicitly allowed.
        return _metric(rows[0][0], unit) == Decimal(str(case.expected))

    target = [(_key(k), Decimal(str(v))) for k, v in expected]
    for key in range(width - 1):
        for value in range(key + 1, width):
            observed = [(_key(r[key]), _metric(r[value], unit)) for r in rows]
            if case.order_sensitive:
                if observed == target:
                    return True
            elif Counter(observed) == Counter(target):
                return True
    return False

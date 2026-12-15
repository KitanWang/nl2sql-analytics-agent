"""Regression tests for the merchandise aggregation policy."""

import pytest

from nl2sql.semantics.grain import align_sales_grain

QUERY = """
SELECT p.brand, ROUND(SUM(ord.order_amount), 2) AS sales
FROM order_items li
JOIN products p ON li.product_id = p.product_id
JOIN v_order_fact ord ON li.order_id = ord.order_id
WHERE ord.status = 'paid'
GROUP BY p.brand ORDER BY sales DESC LIMIT 3
"""
QUESTION = "各品牌销售额排名"


def test_grain_rewrite_is_idempotent():
    revised = align_sales_grain(QUESTION, QUERY)
    assert '"li"."item_amount"' in revised
    assert "order_amount" not in revised
    assert "LIMIT 3" in revised and "'paid'" in revised
    assert align_sales_grain(QUESTION, revised) == revised


@pytest.mark.parametrize("question", [
    "各品牌的整单销售额", "商品净销售额", "各品类销售额占比", "各渠道的销售额",
    "包含各品牌的订单销售额", "品牌销售额按运费分摊", "每个商品的退款金额",
])
def test_different_intent_is_preserved(question):
    assert align_sales_grain(question, QUERY) == QUERY


@pytest.mark.parametrize("old,new", [
    ("SUM(ord.order_amount)", "SUM(li.item_amount)"),
    ("SUM(ord.order_amount)", "SUM(ord.order_amount) / 2"),
    ("SUM(ord.order_amount)", "SUM(DISTINCT ord.order_amount)"),
    ("p.brand", "ord.channel"),
    ("li.order_id", "li.product_id"),
    ("JOIN products", "LEFT JOIN products"),
    ("SELECT", "WITH example AS (SELECT 1) SELECT"),
    ("ord.order_amount", "ord.refund_amount"),
    ("ord.order_amount", "other.order_amount"),
    ("ord.order_amount", "ord.order_amount - ord.refund_amount"),
])
def test_complex_or_unrelated_query_is_preserved(old, new):
    sql = QUERY.replace(old, new)
    assert align_sales_grain(QUESTION, sql) == sql

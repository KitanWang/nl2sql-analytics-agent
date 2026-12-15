"""Apply the merchandise sales convention to simple, unambiguous aggregates."""

from __future__ import annotations

import re

from sqlglot import exp, parse_one
from sqlglot.errors import SqlglotError


def align_sales_grain(question: str, sql: str) -> str:
    """Only rewrite a direct sum at product / category / brand grain.

    Never infer an allocation of order-level discounts, fees or refunds.
    Caller must guard the resulting SQL again before execution.
    """
    if not re.search("商品|产品|品类|品牌", question) or not re.search("销售额|销售金额|采购额", question):
        return sql
    if re.search("整单|订单金额|订单总额|净额|净销售|分摊|运费|退款|优惠|折扣|客单|占比|平均|包含|含有", question):
        return sql
    try:
        tree = parse_one(sql, read="duckdb")
    except SqlglotError:
        return sql
    if not isinstance(tree, exp.Select) or tree.find(exp.Window, exp.CTE, exp.Subquery):
        return sql
    group = tree.args.get("group")
    if not group or tree.args.get("having"):
        return sql
    tables = list(tree.find_all(exp.Table))
    aliases = {t.name.lower(): t.alias_or_name for t in tables}
    if len(tables) != len(aliases) or set(aliases) not in (
        {"order_items", "v_order_fact"}, {"order_items", "v_order_fact", "products"}
    ):
        return sql
    fact, items = aliases["v_order_fact"], aliases["order_items"]
    products = aliases.get("products")
    if len({a.lower() for a in aliases.values()}) != len(tables):
        return sql

    def ref(col):
        if isinstance(col, exp.Column):
            return col.table.lower(), col.name.lower()
        return None

    dimensions = {(items.lower(), "product_id")}
    if products:
        dimensions.update((products.lower(), key) for key in
                          ("product_id", "product_name", "category", "brand"))
    if not any(ref(col) in dimensions for col in group.expressions):
        return sql

    edges = [{(fact.lower(), "order_id"), (items.lower(), "order_id")}]
    if products:
        edges.append({(products.lower(), "product_id"), (items.lower(), "product_id")})
    for join in tree.args.get("joins", []):
        on = join.args.get("on")
        if join.side or join.kind not in ("", "INNER") or not isinstance(on, exp.EQ):
            return sql
        edge = {ref(on.left), ref(on.right)}
        if edge not in edges:
            return sql
        edges.remove(edge)
    if edges:
        return sql

    aggregates = list(tree.find_all(exp.AggFunc))
    if len(aggregates) != 1 or not isinstance(aggregates[0], exp.Sum):
        return sql
    total = aggregates[0]
    if ref(total.this) not in {(fact.lower(), "order_amount"), ("", "order_amount")}:
        return sql
    projection = total
    while isinstance(projection.parent, (exp.Round, exp.Alias, exp.Paren)):
        projection = projection.parent
    if projection.parent is not tree or projection.arg_key != "expressions":
        return sql
    total.set("this", exp.column("item_amount", table=items, quoted=True))
    return tree.sql(dialect="duckdb")

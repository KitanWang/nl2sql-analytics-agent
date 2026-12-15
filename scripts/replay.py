"""Audit frozen model SQL against multiple local warehouses without API access."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from contextlib import closing
from pathlib import Path

from build_warehouse import ROOT, create_database
from nl2sql.agent.analytics import AgentResult
from nl2sql.data.pipeline import clean, write_parquet
from nl2sql.data.synth import SynthConfig, generate, inject_dirty
from nl2sql.eval.cases import build_cases
from nl2sql.eval.evaluator import judge
from nl2sql.eval.precision import matches_precision
from nl2sql.semantics.grain import align_sales_grain
from nl2sql.sqlsafe.executor import SQLRunner, cap_limit
from nl2sql.sqlsafe.guard import guard

PROFILES = ("baseline", "schema", "glossary", "fewshot", "full")
SEEDS = (20251018, 20251019, 20251020)


def load_predictions(profile, cases):
    path = ROOT / "reports" / "preds" / f"records_{profile}.jsonl"
    raw = path.read_bytes()
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    by_id = {r["case_id"]: r for r in records}
    if len(by_id) != len(records) or set(by_id) != {c.id for c in cases}:
        raise ValueError(f"Duplicate or missing cases in {profile}")
    for c in cases:
        r = by_id[c.id]
        if r["profile"] != profile or r["question"] != c.question:
            raise ValueError(f"Prediction mismatch: {profile}/{c.id}")
    return by_id, hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def score(runner, case, sql):
    result = AgentResult(question=case.question, sql=sql)
    if not sql:
        result.error_stage = "guard"
        result.error = "Missing final SQL"
    else:
        g = guard(sql)
        if g.ok:
            ex = runner.execute(cap_limit(g.sql, 500))
            result.ok, result.rows, result.error = ex.ok, ex.rows, ex.error
        else:
            result.error_stage, result.error = "guard", g.reason
    verdict = judge(case, result)
    strict = matches_precision(case, result)
    evidence = {
        "expected": case.expected,
        "observed": [[str(v) if v is not None else None for v in r] for r in result.rows],
    }
    if result.error:
        evidence["error"] = result.error.splitlines()[0][:120]
    return verdict.correct, strict, evidence


def replay(runner, cases, profile):
    preds, digest = load_predictions(profile, cases)
    rows = []
    for case in cases:
        record = preds[case.id]
        sql = record["sql"]
        before = score(runner, case, sql)
        g = guard(sql) if sql else None
        revised = align_sales_grain(case.question, g.sql) if g and g.ok else None
        changed = bool(revised and revised != g.sql)
        after = score(runner, case, revised) if changed else before
        row = dict(id=case.id, before=before[0], after=after[0],
                   strict_before=before[1], strict_after=after[1])
        if changed:
            row["revised_sql"] = revised
            row["original"] = before[2]
        if changed or not after[1]:
            row["evidence"] = after[2]
        rows.append(row)
    counts = {key: sum(r[key] for r in rows)
              for key in ("before", "after", "strict_before", "strict_after")}
    print(profile, len(rows), counts, "misses:", [r["id"] for r in rows if not r["strict_after"]])
    overlap = [c.id for c in cases if any(
        ex["question"] == c.question for ex in preds[c.id]["retrieved"]
    )]
    return dict(input_sha256=digest, n=len(rows), **counts, exact_prompt_overlap=overlap,
                cases=rows)


def run(seed, directory):
    snapshot = clean(inject_dirty(generate(SynthConfig(seed=seed))))
    write_parquet(snapshot.data, directory)
    db = directory / "replay.duckdb"
    create_database(directory, db)
    cases = build_cases(directory)
    print("Seed", seed, "orders", len(snapshot.data.orders))
    with closing(SQLRunner(db, threads=1)) as runner:
        profiles = {p: replay(runner, cases, p) for p in PROFILES}
    return dict(seed=seed, orders=len(snapshot.data.orders), profiles=profiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "replay.json")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        results = [run(seed, Path(tmp) / str(seed)) for seed in SEEDS]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

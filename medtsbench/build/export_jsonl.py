from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from medtsbench.benchmark.data import SCENARIO_FILES
from medtsbench.build.evidence import summarize_events
from medtsbench.config import ConfigBundle
from medtsbench.db import connect, parquet
from medtsbench.io_utils import write_jsonl


def _stable_hash(value: Any) -> str:
    return hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:16]


def _rows_as_dicts(cursor) -> list[dict[str, Any]]:
    names = [d[0] for d in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def _events_for_case(con, events_path: Path, case: dict[str, Any], limit: int) -> list[dict[str, Any]]:
    cur = con.execute(
        f"""
        SELECT time_hour, variable, value_num, value_text, unit, source_table
        FROM {parquet(events_path)}
        WHERE stay_id = ?
          AND time_hour >= ?
          AND time_hour <= ?
        ORDER BY time_hour, variable
        LIMIT {int(limit)}
        """,
        [case["stay_id"], case["observation_start_hour"], case["observation_end_hour"]],
    )
    out = []
    for row in _rows_as_dicts(cur):
        value = row.get("value_text")
        if value in {None, ""} and row.get("value_num") is not None:
            value = f"{float(row['value_num']):g}"
        item = {
            "time_hour": round(float(row["time_hour"]), 3),
            "variable": row["variable"],
            "value": value,
            "unit": row.get("unit") or "",
            "source_table": row.get("source_table") or "",
        }
        if row.get("value_num") is not None:
            item["value_num"] = float(row["value_num"])
        out.append(item)
    return out


def _task_prompt(case: dict[str, Any]) -> str:
    scenario = case["scenario"]
    current = float(case["current_time_hour"])
    horizon = float(case["horizon_hours"])
    if scenario == "AKI":
        target = "acute kidney injury"
    elif scenario == "Shock":
        target = "new vasopressor-requiring shock"
    elif scenario == "Respiratory_Failure":
        target = "new invasive ventilation or intubation"
    else:
        target = "sepsis-related deterioration"
    return f"At ICU hour {current:g}, predict whether this patient will develop {target} in the next {horizon:g} hours. Use only observations up to the current time."


def _case_record(case: dict[str, Any], events: list[dict[str, Any]]) -> dict[str, Any]:
    scenario = case["scenario"]
    evidence = summarize_events(events, scenario)
    case_prefix = str(scenario).lower().replace("_", "-")
    return {
        "case_id": f"{case_prefix}-{_stable_hash(case['case_id'])}",
        "scenario": scenario,
        "task_type": "future_event_prediction",
        "subject_id_hash": _stable_hash(case["subject_id"]),
        "hadm_id_hash": _stable_hash(case["hadm_id"]),
        "stay_id_hash": _stable_hash(case["stay_id"]),
        "current_time_hour": float(case["current_time_hour"]),
        "observation_window": {"start_hour": float(case["observation_start_hour"]), "end_hour": float(case["observation_end_hour"])},
        "prediction_window": {"start_hour": float(case["prediction_start_hour"]), "end_hour": float(case["prediction_end_hour"])},
        "patient_profile": {
            "age": int(case["age"]) if case.get("age") is not None else None,
            "sex": case.get("sex") or "Unknown",
            "icu_type": case.get("first_careunit") or "Unknown ICU",
            "race": case.get("race") or "Unknown",
        },
        "clinical_context": {
            "admission_type": case.get("admission_type") or "",
            "admission_location": case.get("admission_location") or "",
        },
        "time_series": {"event_view": events, "bin_view": None, "summary_view": None},
        "interventions": [e for e in events if e.get("source_table") in {"inputevents", "procedureevents"}],
        "available_tools": ["get_vitals", "get_labs", "get_outputs", "get_meds", "get_procedures", "get_microbiology", "submit_answer"],
        "task_prompt": _task_prompt(case),
        "expected_output_schema": {
            "prediction": "yes/no",
            "risk_score": "0-1",
            "risk_level": "low/moderate/high",
            "evidence": [],
            "reasoning": "short visible-data explanation",
            "next_check": [],
        },
        "gold_label": {
            "label": int(case["gold_label"]),
            "label_name": case.get("label_name"),
            "event_time_hour": float(case["event_time_hour"]) if case.get("event_time_hour") is not None else None,
            "definition": case.get("definition"),
        },
        "gold_evidence": evidence,
        "metadata": {
            "source_dataset": "MIMIC-IV v3.1",
            "construction_version": "medtsbench_mimic_v1",
            "horizon_hours": float(case["horizon_hours"]),
        },
    }


def _split_rows(rows: list[dict[str, Any]], benchmark_n: int, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    benchmark_n = min(benchmark_n, len(rows))
    pos = [r for r in rows if int(r["gold_label"]["label"]) == 1]
    neg = [r for r in rows if int(r["gold_label"]["label"]) == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    pos_n = round(benchmark_n * len(pos) / max(len(rows), 1))
    bench = pos[:pos_n] + neg[: benchmark_n - pos_n]
    bench_ids = {r["case_id"] for r in bench}
    skill = [r for r in rows if r["case_id"] not in bench_ids]
    rng.shuffle(bench)
    rng.shuffle(skill)
    return bench, skill


def export_jsonl(cfg: ConfigBundle, max_cases: int | None = None, benchmark_cases: int = 600) -> dict[str, dict[str, int]]:
    """Export MIMIC-IV MedTSBench cases and deterministic benchmark splits."""
    con = connect()
    labels = cfg.paths.processed_dir / "labels.parquet"
    events = cfg.paths.processed_dir / "events.parquet"
    event_limit = int(cfg.scenarios.get("global", {}).get("default_event_limit_for_json", 250))
    seed = int(cfg.scenarios.get("global", {}).get("random_seed", 20260617))
    counts: dict[str, dict[str, int]] = {}
    for scenario, (folder, file_name) in SCENARIO_FILES.items():
        limit_sql = f"LIMIT {int(max_cases)}" if max_cases is not None else ""
        cur = con.execute(f"""
            SELECT *
            FROM {parquet(labels)}
            WHERE scenario = ?
            ORDER BY case_id
            {limit_sql}
        """, [scenario])
        label_rows = _rows_as_dicts(cur)
        cases = [_case_record(case, _events_for_case(con, events, case, event_limit)) for case in label_rows]
        benchmark, skillbank = _split_rows(cases, benchmark_cases, seed + len(scenario))
        write_jsonl(cfg.paths.output_root / "cases" / folder / file_name, cases)
        write_jsonl(cfg.paths.output_root / "benchmarkdata" / folder / file_name, benchmark)
        write_jsonl(cfg.paths.output_root / "skillbankdata" / folder / file_name, skillbank)
        counts[scenario] = {
            "cases": len(cases),
            "benchmarkdata": len(benchmark),
            "skillbankdata": len(skillbank),
            "positives": sum(int(r["gold_label"]["label"]) for r in cases),
        }
    (cfg.paths.output_root / "build_summary.json").write_text(json.dumps(counts, indent=2, ensure_ascii=False), encoding="utf-8")
    return counts





from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from medtsbench.config import ConfigBundle
from medtsbench.db import connect, parquet


SCENARIO_CORE_VARIABLES = {
    "AKI": {"creatinine", "bun", "urine_output", "map", "heart_rate", "lactate", "ph", "bicarbonate"},
    "Shock": {"map", "systolic_bp", "heart_rate", "lactate", "ph", "bicarbonate", "creatinine", "urine_output"},
    "Respiratory_Failure": {"spo2", "respiratory_rate", "fio2", "peep", "pao2", "paco2", "ph"},
    "Sepsis_Deterioration": {"temperature", "wbc", "lactate", "map", "creatinine", "platelet", "bilirubin", "culture"},
}


def summarize_events(events: list[dict[str, Any]], scenario: str, max_items: int = 14) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        grouped[str(event.get("variable"))].append(event)
    core = SCENARIO_CORE_VARIABLES.get(scenario, set())
    evidence = []
    for variable, rows in grouped.items():
        rows = sorted(rows, key=lambda x: float(x.get("time_hour", 0.0)))
        numeric = [r for r in rows if r.get("value_num") is not None]
        if numeric:
            first = numeric[0]
            last = numeric[-1]
            delta = float(last["value_num"]) - float(first["value_num"])
            if abs(delta) < 1e-9:
                pattern = "stable"
            else:
                pattern = "increase" if delta > 0 else "decrease"
            strength = "strong" if variable in core and (len(numeric) >= 2 or variable in {"lactate", "ph", "fio2", "peep"}) else "supportive"
            value_change = f"{float(first['value_num']):.4g} -> {float(last['value_num']):.4g}"
        else:
            pattern = "present"
            strength = "strong" if variable in core else "supportive"
            value_change = str(rows[-1].get("value_text") or "present")
        evidence.append({
            "variable": variable,
            "pattern": pattern,
            "time_window": f"{float(rows[0].get('time_hour', 0.0)):.1f}-{float(rows[-1].get('time_hour', 0.0)):.1f}h",
            "value_change": value_change,
            "clinical_meaning": f"{variable} temporal signal for {scenario}",
            "strength": strength,
        })
    evidence.sort(key=lambda x: (x["strength"] != "strong", x["variable"]))
    return evidence[:max_items]


def build_evidence(cfg: ConfigBundle) -> Path:
    """Write an evidence coverage report for MIMIC-IV exported candidates."""
    labels = cfg.paths.processed_dir / "labels.parquet"
    events = cfg.paths.processed_dir / "events.parquet"
    out = cfg.paths.processed_dir / "evidence_report.json"
    con = connect()
    rows = con.execute(f"""
        SELECT l.scenario, COUNT(*) AS n_cases, COUNT(DISTINCT e.stay_id) AS stays_with_events
        FROM {parquet(labels)} l
        LEFT JOIN {parquet(events)} e
          ON e.stay_id = l.stay_id
         AND e.time_hour >= l.observation_start_hour
         AND e.time_hour <= l.observation_end_hour
        GROUP BY l.scenario
        ORDER BY l.scenario
    """).fetchall()
    report = {
        "note": "Gold evidence is generated during JSONL export from visible event trajectories only.",
        "scenario_coverage": [{"scenario": r[0], "n_cases": int(r[1]), "stays_with_visible_events": int(r[2] or 0)} for r in rows],
    }
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


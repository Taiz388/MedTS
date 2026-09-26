from __future__ import annotations

from pathlib import Path

from medtsbench.config import ConfigBundle
from medtsbench.db import connect, copy_to_parquet, parquet


def _scenario_select(name: str, spec: dict) -> str:
    current_times = [float(x) for x in spec.get("current_times", [])]
    horizons = [float(x) for x in spec.get("horizons", [])]
    min_los = float(spec.get("min_icu_length_hours", 0))
    rows = []
    for current in current_times:
        for horizon in horizons:
            required_los = max(min_los, current + horizon)
            rows.append(
                f"""
                SELECT
                  '{name}' AS scenario,
                  subject_id,
                  hadm_id,
                  stay_id,
                  first_careunit,
                  last_careunit,
                  age,
                  sex,
                  race,
                  admission_type,
                  admission_location,
                  intime,
                  outtime,
                  dischtime,
                  deathtime,
                  icu_los_hours,
                  0.0 AS observation_start_hour,
                  {current} AS observation_end_hour,
                  {current} AS current_time_hour,
                  {horizon} AS horizon_hours,
                  {current} AS prediction_start_hour,
                  {current + horizon} AS prediction_end_hour
                FROM cohort
                WHERE icu_los_hours >= {required_los}
                """
            )
    return " UNION ALL ".join(rows)


def build_candidates(cfg: ConfigBundle) -> Path:
    """Create patient-timepoint candidates for the four MIMIC-IV tasks."""
    cohort = cfg.paths.processed_dir / "cohort.parquet"
    out = cfg.paths.processed_dir / "candidates.parquet"
    con = connect()
    con.execute(f"CREATE OR REPLACE VIEW cohort AS SELECT * FROM {parquet(cohort)}")
    scenario_cfg = cfg.scenarios.get("scenarios", {})
    queries = [_scenario_select(name, spec) for name, spec in scenario_cfg.items()]
    queries = [q for q in queries if q.strip()]
    if not queries:
        raise ValueError("No scenarios are defined in configs/scenarios.yaml.")
    copy_to_parquet(con, " UNION ALL ".join(queries), out)
    return out


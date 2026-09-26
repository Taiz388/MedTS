from __future__ import annotations

from pathlib import Path
from typing import Any

from medtsbench.config import ConfigBundle
from medtsbench.db import connect, copy_to_parquet, csv, parquet


def _mapping_rows(cfg: ConfigBundle, source_table: str) -> list[tuple[int, str, str]]:
    rows: list[tuple[int, str, str]] = []
    for group in ["labs", "vitals", "outputs", "medications", "procedures"]:
        for variable, spec in cfg.mappings.get(group, {}).items():
            if spec.get("source_table") != source_table:
                continue
            unit = str(spec.get("unit") or spec.get("category") or "")
            for itemid in spec.get("itemids", []):
                rows.append((int(itemid), variable, unit))
    return rows


def _values(rows: list[tuple[int, str, str]]) -> str:
    if not rows:
        return "(SELECT NULL::INTEGER AS itemid, NULL::VARCHAR AS variable, NULL::VARCHAR AS unit WHERE false)"
    vals = ", ".join(f"({itemid}, '{var}', '{unit}')" for itemid, var, unit in rows)
    return f"(VALUES {vals}) AS m(itemid, variable, unit)"


def _event_query(
    *,
    source_expr: str,
    mapping_sql: str,
    time_expr: str,
    join_key: str,
    value_num_expr: str,
    value_text_expr: str,
    unit_expr: str,
    source_table: str,
) -> str:
    join_pred = "raw.stay_id = c.stay_id" if join_key == "stay_id" else "raw.hadm_id = c.hadm_id"
    return f"""
    SELECT
      c.subject_id,
      c.hadm_id,
      c.stay_id,
      datediff('minute', c.intime, CAST({time_expr} AS TIMESTAMP)) / 60.0 AS time_hour,
      m.variable,
      TRY_CAST({value_num_expr} AS DOUBLE) AS value_num,
      CAST({value_text_expr} AS VARCHAR) AS value_text,
      CAST({unit_expr} AS VARCHAR) AS unit,
      '{source_table}' AS source_table
    FROM {source_expr} raw
    JOIN {mapping_sql} ON TRY_CAST(raw.itemid AS INTEGER) = m.itemid
    JOIN {parquet_placeholder} c ON {join_pred}
    WHERE {time_expr} IS NOT NULL
      AND CAST({time_expr} AS TIMESTAMP) >= c.intime
      AND CAST({time_expr} AS TIMESTAMP) <= c.outtime
    """


# Placeholder token replaced inside extract_all_structured_events. Keeping the
# query template compact makes the individual source definitions easier to audit.
parquet_placeholder = "__COHORT_PARQUET__"


def extract_all_structured_events(cfg: ConfigBundle) -> list[Path]:
    """Extract MIMIC-IV raw rows into one normalized event table."""
    out = cfg.paths.processed_dir / "events.parquet"
    cohort = cfg.paths.processed_dir / "cohort.parquet"
    con = connect()
    queries: list[str] = []

    defs: list[dict[str, Any]] = [
        {
            "source_table": "chartevents",
            "path": cfg.paths.icu_dir / "chartevents.csv.gz",
            "join_key": "stay_id",
            "time_expr": "raw.charttime",
            "value_num_expr": "raw.valuenum",
            "value_text_expr": "raw.value",
            "unit_expr": "COALESCE(raw.valueuom, m.unit)",
        },
        {
            "source_table": "labevents",
            "path": cfg.paths.hosp_dir / "labevents.csv.gz",
            "join_key": "hadm_id",
            "time_expr": "raw.charttime",
            "value_num_expr": "raw.valuenum",
            "value_text_expr": "raw.value",
            "unit_expr": "COALESCE(raw.valueuom, m.unit)",
        },
        {
            "source_table": "outputevents",
            "path": cfg.paths.icu_dir / "outputevents.csv.gz",
            "join_key": "stay_id",
            "time_expr": "raw.charttime",
            "value_num_expr": "raw.value",
            "value_text_expr": "raw.value",
            "unit_expr": "COALESCE(raw.valueuom, m.unit)",
        },
        {
            "source_table": "inputevents",
            "path": cfg.paths.icu_dir / "inputevents.csv.gz",
            "join_key": "stay_id",
            "time_expr": "raw.starttime",
            "value_num_expr": "raw.amount",
            "value_text_expr": "m.variable",
            "unit_expr": "COALESCE(raw.amountuom, m.unit)",
        },
        {
            "source_table": "procedureevents",
            "path": cfg.paths.icu_dir / "procedureevents.csv.gz",
            "join_key": "stay_id",
            "time_expr": "raw.starttime",
            "value_num_expr": "1.0",
            "value_text_expr": "m.variable",
            "unit_expr": "m.unit",
        },
    ]

    for spec in defs:
        path = Path(spec["path"])
        if not path.exists():
            continue
        rows = _mapping_rows(cfg, spec["source_table"])
        if not rows:
            continue
        q = _event_query(
            source_expr=csv(path),
            mapping_sql=_values(rows),
            time_expr=spec["time_expr"],
            join_key=spec["join_key"],
            value_num_expr=spec["value_num_expr"],
            value_text_expr=spec["value_text_expr"],
            unit_expr=spec["unit_expr"],
            source_table=spec["source_table"],
        ).replace(parquet_placeholder, parquet(cohort))
        queries.append(q)

    micro = cfg.paths.hosp_dir / "microbiologyevents.csv.gz"
    if micro.exists():
        queries.append(f"""
        SELECT
          c.subject_id,
          c.hadm_id,
          c.stay_id,
          datediff('minute', c.intime, CAST(COALESCE(raw.charttime, raw.chartdate) AS TIMESTAMP)) / 60.0 AS time_hour,
          'culture' AS variable,
          NULL::DOUBLE AS value_num,
          CAST(COALESCE(raw.org_name, raw.spec_type_desc, 'culture') AS VARCHAR) AS value_text,
          '' AS unit,
          'microbiologyevents' AS source_table
        FROM {csv(micro)} raw
        JOIN {parquet(cohort)} c ON raw.hadm_id = c.hadm_id
        WHERE COALESCE(raw.charttime, raw.chartdate) IS NOT NULL
          AND CAST(COALESCE(raw.charttime, raw.chartdate) AS TIMESTAMP) >= c.intime
          AND CAST(COALESCE(raw.charttime, raw.chartdate) AS TIMESTAMP) <= c.outtime
        """)

    if not queries:
        raise FileNotFoundError("No MIMIC-IV event source tables were found under the configured hosp/icu directories.")

    query = f"""
    SELECT *
    FROM (
      {' UNION ALL '.join(queries)}
    )
    WHERE time_hour >= 0
      AND variable IS NOT NULL
      AND (value_num IS NOT NULL OR value_text IS NOT NULL)
    """
    copy_to_parquet(con, query, out)
    return [out]


def combine_events(cfg: ConfigBundle) -> Path:
    """Compatibility wrapper: extraction already writes the combined event table."""
    out = cfg.paths.processed_dir / "events.parquet"
    if not out.exists():
        extract_all_structured_events(cfg)
    return out


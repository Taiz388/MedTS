from __future__ import annotations

from pathlib import Path

from medtsbench.config import ConfigBundle
from medtsbench.db import connect, copy_to_parquet, parquet


def label_aki(cfg: ConfigBundle) -> Path:
    paths = cfg.paths
    out = paths.processed_dir / "labels_aki.parquet"
    candidates = paths.processed_dir / "candidates.parquet"
    events = paths.processed_dir / "events.parquet"
    con = connect()
    query = f"""
    WITH c AS (
      SELECT * FROM {parquet(candidates)} WHERE scenario = 'AKI'
    ),
    obs AS (
      SELECT c.case_key, MIN(e.value_num) AS baseline_creatinine, MAX(e.value_num) AS max_obs_creatinine,
             COUNT(*) AS obs_creatinine_count
      FROM (
        SELECT *, stay_id || '-' || current_time_hour || '-' || horizon_hours AS case_key FROM c
      ) c
      JOIN {parquet(events)} e ON e.stay_id = c.stay_id
      WHERE e.variable = 'creatinine'
        AND e.time_hour >= c.observation_start_hour
        AND e.time_hour <= c.observation_end_hour
      GROUP BY c.case_key
    ),
    pred AS (
      SELECT
        c.case_key,
        MIN(e.time_hour) FILTER (
          WHERE e.value_num >= o.baseline_creatinine + 0.3
             OR e.value_num >= o.baseline_creatinine * 1.5
        ) AS event_time_hour
      FROM (
        SELECT *, stay_id || '-' || current_time_hour || '-' || horizon_hours AS case_key FROM c
      ) c
      JOIN obs o USING (case_key)
      JOIN {parquet(events)} e ON e.stay_id = c.stay_id
      WHERE e.variable = 'creatinine'
        AND e.time_hour > c.prediction_start_hour
        AND e.time_hour <= c.prediction_end_hour
      GROUP BY c.case_key
    )
    SELECT
      'aki-' || CAST(c.stay_id AS VARCHAR) || '-' || CAST(CAST(c.current_time_hour AS INTEGER) AS VARCHAR) ||
        '-' || CAST(CAST(c.horizon_hours AS INTEGER) AS VARCHAR) AS case_id,
      c.*,
      CASE WHEN p.event_time_hour IS NOT NULL THEN 1 ELSE 0 END AS gold_label,
      p.event_time_hour,
      'future_AKI_by_creatinine' AS label_name,
      'KDIGO creatinine approximation: >=0.3 mg/dL rise or >=1.5x baseline in prediction window' AS definition
    FROM c
    JOIN obs o ON o.case_key = c.stay_id || '-' || c.current_time_hour || '-' || c.horizon_hours
    LEFT JOIN pred p ON p.case_key = c.stay_id || '-' || c.current_time_hour || '-' || c.horizon_hours
    WHERE o.obs_creatinine_count >= 1
      AND NOT (o.max_obs_creatinine >= o.baseline_creatinine + 0.3 AND c.current_time_hour <= 24)
    """
    copy_to_parquet(con, query, out)
    return out


def label_shock(cfg: ConfigBundle) -> Path:
    paths = cfg.paths
    out = paths.processed_dir / "labels_shock.parquet"
    candidates = paths.processed_dir / "candidates.parquet"
    events = paths.processed_dir / "events.parquet"
    con = connect()
    vasopressors = "('norepinephrine','epinephrine','phenylephrine','dopamine','vasopressin')"
    query = f"""
    WITH c AS (
      SELECT * FROM {parquet(candidates)} WHERE scenario = 'Shock'
    ),
    prior AS (
      SELECT c.stay_id, c.current_time_hour, c.horizon_hours, COUNT(*) AS n_prior
      FROM c JOIN {parquet(events)} e ON e.stay_id = c.stay_id
      WHERE e.variable IN {vasopressors}
        AND e.time_hour <= c.current_time_hour
      GROUP BY c.stay_id, c.current_time_hour, c.horizon_hours
    ),
    pred AS (
      SELECT c.stay_id, c.current_time_hour, c.horizon_hours, MIN(e.time_hour) AS event_time_hour
      FROM c JOIN {parquet(events)} e ON e.stay_id = c.stay_id
      WHERE e.variable IN {vasopressors}
        AND e.time_hour > c.prediction_start_hour
        AND e.time_hour <= c.prediction_end_hour
      GROUP BY c.stay_id, c.current_time_hour, c.horizon_hours
    ),
    has_bp AS (
      SELECT c.stay_id, c.current_time_hour, c.horizon_hours, COUNT(*) AS n_bp
      FROM c JOIN {parquet(events)} e ON e.stay_id = c.stay_id
      WHERE e.variable IN ('map','systolic_bp','heart_rate')
        AND e.time_hour <= c.current_time_hour
      GROUP BY c.stay_id, c.current_time_hour, c.horizon_hours
    )
    SELECT
      'shock-' || CAST(c.stay_id AS VARCHAR) || '-' || CAST(CAST(c.current_time_hour AS INTEGER) AS VARCHAR) ||
        '-' || CAST(CAST(c.horizon_hours AS INTEGER) AS VARCHAR) AS case_id,
      c.*,
      CASE WHEN pred.event_time_hour IS NOT NULL THEN 1 ELSE 0 END AS gold_label,
      pred.event_time_hour,
      'future_vasopressor_initiation' AS label_name,
      'New vasopressor initiation in prediction window' AS definition
    FROM c
    LEFT JOIN prior ON prior.stay_id=c.stay_id AND prior.current_time_hour=c.current_time_hour AND prior.horizon_hours=c.horizon_hours
    LEFT JOIN pred ON pred.stay_id=c.stay_id AND pred.current_time_hour=c.current_time_hour AND pred.horizon_hours=c.horizon_hours
    JOIN has_bp ON has_bp.stay_id=c.stay_id AND has_bp.current_time_hour=c.current_time_hour AND has_bp.horizon_hours=c.horizon_hours
    WHERE COALESCE(prior.n_prior, 0) = 0
      AND has_bp.n_bp >= 1
    """
    copy_to_parquet(con, query, out)
    return out


def label_respiratory(cfg: ConfigBundle) -> Path:
    paths = cfg.paths
    out = paths.processed_dir / "labels_respiratory_failure.parquet"
    candidates = paths.processed_dir / "candidates.parquet"
    events = paths.processed_dir / "events.parquet"
    con = connect()
    resp_events = "('invasive_ventilation','intubation')"
    query = f"""
    WITH c AS (
      SELECT * FROM {parquet(candidates)} WHERE scenario = 'Respiratory_Failure'
    ),
    prior AS (
      SELECT c.stay_id, c.current_time_hour, c.horizon_hours, COUNT(*) AS n_prior
      FROM c JOIN {parquet(events)} e ON e.stay_id = c.stay_id
      WHERE e.variable IN {resp_events}
        AND e.time_hour <= c.current_time_hour
      GROUP BY c.stay_id, c.current_time_hour, c.horizon_hours
    ),
    pred AS (
      SELECT c.stay_id, c.current_time_hour, c.horizon_hours, MIN(e.time_hour) AS event_time_hour
      FROM c JOIN {parquet(events)} e ON e.stay_id = c.stay_id
      WHERE e.variable IN {resp_events}
        AND e.time_hour > c.prediction_start_hour
        AND e.time_hour <= c.prediction_end_hour
      GROUP BY c.stay_id, c.current_time_hour, c.horizon_hours
    ),
    has_resp AS (
      SELECT c.stay_id, c.current_time_hour, c.horizon_hours, COUNT(*) AS n_resp
      FROM c JOIN {parquet(events)} e ON e.stay_id = c.stay_id
      WHERE e.variable IN ('spo2','respiratory_rate')
        AND e.time_hour <= c.current_time_hour
      GROUP BY c.stay_id, c.current_time_hour, c.horizon_hours
    )
    SELECT
      'resp-' || CAST(c.stay_id AS VARCHAR) || '-' || CAST(CAST(c.current_time_hour AS INTEGER) AS VARCHAR) ||
        '-' || CAST(CAST(c.horizon_hours AS INTEGER) AS VARCHAR) AS case_id,
      c.*,
      CASE WHEN pred.event_time_hour IS NOT NULL THEN 1 ELSE 0 END AS gold_label,
      pred.event_time_hour,
      'future_invasive_ventilation_or_intubation' AS label_name,
      'New invasive ventilation or intubation in prediction window' AS definition
    FROM c
    LEFT JOIN prior ON prior.stay_id=c.stay_id AND prior.current_time_hour=c.current_time_hour AND prior.horizon_hours=c.horizon_hours
    LEFT JOIN pred ON pred.stay_id=c.stay_id AND pred.current_time_hour=c.current_time_hour AND pred.horizon_hours=c.horizon_hours
    JOIN has_resp ON has_resp.stay_id=c.stay_id AND has_resp.current_time_hour=c.current_time_hour AND has_resp.horizon_hours=c.horizon_hours
    WHERE COALESCE(prior.n_prior, 0) = 0
      AND has_resp.n_resp >= 1
    """
    copy_to_parquet(con, query, out)
    return out


def label_sepsis(cfg: ConfigBundle) -> Path:
    paths = cfg.paths
    out = paths.processed_dir / "labels_sepsis_deterioration.parquet"
    candidates = paths.processed_dir / "candidates.parquet"
    events = paths.processed_dir / "events.parquet"
    con = connect()
    vasopressors = "('norepinephrine','epinephrine','phenylephrine','dopamine','vasopressin')"
    query = f"""
    WITH c AS (
      SELECT * FROM {parquet(candidates)} WHERE scenario = 'Sepsis_Deterioration'
    ),
    infection AS (
      SELECT c.stay_id, c.current_time_hour, c.horizon_hours, COUNT(*) AS n_infection
      FROM c JOIN {parquet(events)} e ON e.stay_id = c.stay_id
      WHERE e.variable = 'culture'
        AND e.time_hour <= c.prediction_end_hour
      GROUP BY c.stay_id, c.current_time_hour, c.horizon_hours
    ),
    pred_lactate AS (
      SELECT c.stay_id, c.current_time_hour, c.horizon_hours, MIN(e.time_hour) AS lactate_time
      FROM c JOIN {parquet(events)} e ON e.stay_id = c.stay_id
      WHERE e.variable = 'lactate'
        AND e.value_num >= 2.0
        AND e.time_hour > c.prediction_start_hour
        AND e.time_hour <= c.prediction_end_hour
      GROUP BY c.stay_id, c.current_time_hour, c.horizon_hours
    ),
    pred_shock AS (
      SELECT c.stay_id, c.current_time_hour, c.horizon_hours, MIN(e.time_hour) AS shock_time
      FROM c JOIN {parquet(events)} e ON e.stay_id = c.stay_id
      WHERE (
          e.variable IN {vasopressors}
          OR (e.variable = 'map' AND e.value_num < 65)
        )
        AND e.time_hour > c.prediction_start_hour
        AND e.time_hour <= c.prediction_end_hour
      GROUP BY c.stay_id, c.current_time_hour, c.horizon_hours
    )
    SELECT
      'sepsis-' || CAST(c.stay_id AS VARCHAR) || '-' || CAST(CAST(c.current_time_hour AS INTEGER) AS VARCHAR) ||
        '-' || CAST(CAST(c.horizon_hours AS INTEGER) AS VARCHAR) AS case_id,
      c.*,
      CASE WHEN infection.n_infection > 0 AND pred_lactate.lactate_time IS NOT NULL AND pred_shock.shock_time IS NOT NULL
        THEN 1 ELSE 0 END AS gold_label,
      LEAST(pred_lactate.lactate_time, pred_shock.shock_time) AS event_time_hour,
      'future_sepsis_deterioration_proxy' AS label_name,
      'Culture evidence plus future lactate >=2 and hypotension/vasopressor proxy' AS definition
    FROM c
    JOIN infection ON infection.stay_id=c.stay_id AND infection.current_time_hour=c.current_time_hour AND infection.horizon_hours=c.horizon_hours
    LEFT JOIN pred_lactate ON pred_lactate.stay_id=c.stay_id AND pred_lactate.current_time_hour=c.current_time_hour AND pred_lactate.horizon_hours=c.horizon_hours
    LEFT JOIN pred_shock ON pred_shock.stay_id=c.stay_id AND pred_shock.current_time_hour=c.current_time_hour AND pred_shock.horizon_hours=c.horizon_hours
    WHERE infection.n_infection > 0
    """
    copy_to_parquet(con, query, out)
    return out


def build_all_labels(cfg: ConfigBundle) -> list[Path]:
    outputs = [label_aki(cfg), label_shock(cfg), label_respiratory(cfg), label_sepsis(cfg)]
    existing = [p for p in outputs if p.exists()]
    con = connect()
    union = " UNION ALL ".join(f"SELECT * FROM {parquet(p)}" for p in existing)
    copy_to_parquet(con, union, cfg.paths.processed_dir / "labels.parquet")
    return outputs

from __future__ import annotations

from pathlib import Path

from medtsbench.config import ConfigBundle
from medtsbench.db import connect, copy_to_parquet, csv


def build_base_cohort(cfg: ConfigBundle) -> Path:
    """Build the adult ICU stay cohort used by the MIMIC-IV MedTSBench tasks."""
    out = cfg.paths.processed_dir / "cohort.parquet"
    adult_age_min = int(cfg.scenarios.get("global", {}).get("adult_age_min", 18))
    admissions = cfg.paths.hosp_dir / "admissions.csv.gz"
    patients = cfg.paths.hosp_dir / "patients.csv.gz"
    icustays = cfg.paths.icu_dir / "icustays.csv.gz"
    con = connect()
    query = f"""
    WITH ie AS (
      SELECT
        subject_id,
        hadm_id,
        stay_id,
        first_careunit,
        last_careunit,
        CAST(intime AS TIMESTAMP) AS intime,
        CAST(outtime AS TIMESTAMP) AS outtime
      FROM {csv(icustays)}
      WHERE stay_id IS NOT NULL AND intime IS NOT NULL AND outtime IS NOT NULL
    ),
    adm AS (
      SELECT
        subject_id,
        hadm_id,
        admission_type,
        admission_location,
        race,
        CAST(admittime AS TIMESTAMP) AS admittime,
        CAST(dischtime AS TIMESTAMP) AS dischtime,
        TRY_CAST(deathtime AS TIMESTAMP) AS deathtime
      FROM {csv(admissions)}
    ),
    pat AS (
      SELECT subject_id, gender, anchor_age
      FROM {csv(patients)}
    )
    SELECT
      ie.subject_id,
      ie.hadm_id,
      ie.stay_id,
      ie.first_careunit,
      ie.last_careunit,
      ie.intime,
      ie.outtime,
      adm.admittime,
      adm.dischtime,
      adm.deathtime,
      adm.admission_type,
      adm.admission_location,
      adm.race,
      pat.gender AS sex,
      pat.anchor_age AS age,
      datediff('minute', ie.intime, ie.outtime) / 60.0 AS icu_los_hours,
      datediff('minute', ie.intime, adm.dischtime) / 60.0 AS hospital_los_from_icu_hours
    FROM ie
    JOIN adm ON adm.subject_id = ie.subject_id AND adm.hadm_id = ie.hadm_id
    JOIN pat ON pat.subject_id = ie.subject_id
    WHERE pat.anchor_age >= {adult_age_min}
      AND datediff('minute', ie.intime, ie.outtime) > 0
    """
    copy_to_parquet(con, query, out)
    return out


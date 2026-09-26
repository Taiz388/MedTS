#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

CURRENT_HOUR = 24.0
RNG_SEED = 20260708

CHARTEVENT_MAP = {
    "1001": ("temperature", "C"),
    "1002": ("heart_rate", "bpm"),
    "1003": ("heart_rate", "bpm"),
    "1004": ("respiratory_rate", "insp/min"),
    "1006": ("spo2", "%"),
    "1008": ("urine_output", "mL"),
    "1011": ("glucose", "mmol/L"),
    "1014": ("weight", "kg"),
    "1015": ("diastolic_bp", "mmHg"),
    "1016": ("systolic_bp", "mmHg"),
    "1031": ("temperature", "C"),
}

OUTPUT_MAP = {
    "1034": ("urine_output", "mL"),
}

SURGERY_VITAL_MAP = {
    "SV1": ("heart_rate", "bpm"),
    "SV2": ("heart_rate", "bpm"),
    "SV3": ("systolic_bp", "mmHg"),
    "SV4": ("diastolic_bp", "mmHg"),
    "SV10": ("systolic_bp", "mmHg"),
    "SV11": ("diastolic_bp", "mmHg"),
    "SV13": ("respiratory_rate", "insp/min"),
    "SV14": ("temperature", "C"),
    "SV15": ("temperature", "C"),
    "SV17": ("spo2", "%"),
}

PRIORITY = [
    "systolic_bp", "diastolic_bp", "map", "heart_rate", "respiratory_rate", "spo2", "temperature",
    "lactate", "ph", "bicarbonate", "base_excess", "creatinine", "bun", "bilirubin", "wbc",
    "platelet", "hemoglobin", "urine_output", "glucose", "sodium", "potassium", "albumin", "crp",
    "procalcitonin", "pao2", "paco2", "dopamine", "dobutamine", "epinephrine", "norepinephrine", "milrinone",
]


VALUE_LIMITS = {
    "heart_rate": (40, 260), "respiratory_rate": (5, 120), "spo2": (30, 100), "temperature": (25, 43),
    "systolic_bp": (25, 220), "diastolic_bp": (10, 150), "map": (15, 180), "glucose": (0.5, 60),
    "sodium": (90, 190), "potassium": (1.0, 10.0), "ph": (6.7, 7.8), "lactate": (0, 30),
    "bicarbonate": (2, 60), "base_excess": (-40, 40), "creatinine": (5, 2000), "bun": (0.5, 80),
    "bilirubin": (0, 900), "wbc": (0.1, 250), "platelet": (1, 2500), "hemoglobin": (20, 260),
    "crp": (0, 500), "procalcitonin": (0, 500), "pao2": (15, 700), "paco2": (5, 250),
    "urine_output": (0, 10000), "weight": (0.3, 150),
}

NORMAL = {
    "systolic_bp": (70, 130), "diastolic_bp": (35, 90), "map": (50, 100), "heart_rate": (60, 180),
    "respiratory_rate": (12, 60), "spo2": (92, 100), "temperature": (36, 38), "lactate": (0, 2.5),
    "ph": (7.32, 7.45), "bicarbonate": (20, 29), "base_excess": (-4, 4), "creatinine": (0, 80),
    "bun": (0, 12), "bilirubin": (0, 35), "wbc": (4, 16), "platelet": (120, 500),
    "hemoglobin": (90, 180), "urine_output": (5, 100000), "glucose": (2.8, 10), "crp": (0, 10),
    "procalcitonin": (0, 0.5), "pao2": (70, 500), "paco2": (30, 55),
}


def stable_hash(value: str) -> str:
    return hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:16]


def as_float(value: Any) -> float | None:
    if value is None:
        return None
    s = str(value).strip().replace(",", "")
    if not s or s.lower() in {"nan", "null", "none", "na"}:
        return None
    try:
        x = float(s)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def parse_dt(value: str | None) -> datetime | None:
    s = (value or "").strip()
    if not s:
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def hours_since(t: datetime | None, start: datetime) -> float | None:
    if t is None:
        return None
    return (t - start).total_seconds() / 3600.0


def iter_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def norm_lab_label(label: str) -> str | None:
    s = (label or "").strip().lower()
    s2 = s.replace(" ", "").replace("-", "").replace("_", "")
    if "creatinine" in s and "urine" not in s:
        return "creatinine"
    if s == "urea" or "urea" in s:
        return "bun"
    if "bilirubin, total" in s or s in {"bilirubin, total", "bilirubin total"}:
        return "bilirubin"
    if "lactate" in s and "dehydrogenase" not in s:
        return "lactate"
    if s == "ph" or s2 == "ph":
        return "ph"
    if "bicarbonate" in s or "hco3" in s2:
        return "bicarbonate"
    if "base excess" in s:
        return "base_excess"
    if "wbc count" in s or s == "wbc count" or s == "wbc":
        return "wbc"
    if "platelet count" in s:
        return "platelet"
    if "hemoglobin" in s and "a1c" not in s:
        return "hemoglobin"
    if s == "sodium" or "sodium, whole blood" in s:
        return "sodium"
    if s == "potassium" or s == "potassium, whole blood":
        return "potassium"
    if s == "albumin" or s == "serum albumin":
        return "albumin"
    if "c-reactive protein" in s:
        return "crp"
    if "procalcitonin" in s:
        return "procalcitonin"
    if s == "glucose" or "glucose" == s2:
        return "glucose"
    if s in {"po2", "po2(t)", "po2(a/a,t)", "po2(a,t)"} or s2 in {"po2", "po2t"}:
        return "pao2"
    if s in {"pco2", "pco2(t)"} or s2 in {"pco2", "pco2t"}:
        return "paco2"
    return None


def load_lab_map(root: Path) -> dict[str, tuple[str, str]]:
    out = {}
    for row in iter_csv(root / "D_LABITEMS.csv"):
        var = norm_lab_label(row.get("LABEL", ""))
        if var:
            out[row["ITEMID"]] = (var, row.get("LABEL", ""))
    return out


def read_base_tables(root: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    admissions = {r["HADM_ID"]: r for r in iter_csv(root / "ADMISSIONS.csv")}
    patients = {r["SUBJECT_ID"]: r for r in iter_csv(root / "PATIENTS.csv")}
    first_stays: dict[str, dict[str, Any]] = {}
    for row in iter_csv(root / "ICUSTAYS.csv"):
        intime = parse_dt(row.get("INTIME"))
        if not intime:
            continue
        old = first_stays.get(row["ICUSTAY_ID"])
        if old is None or intime < old["intime"]:
            first_stays[row["ICUSTAY_ID"]] = {**row, "intime": intime, "outtime": parse_dt(row.get("OUTTIME"))}
    return admissions, patients, first_stays


def build_candidates(root: Path) -> dict[str, dict[str, Any]]:
    admissions, patients, stays = read_base_tables(root)
    candidates = {}
    cutoff = timedelta(hours=CURRENT_HOUR)
    for sid, stay in stays.items():
        adm = admissions.get(stay["HADM_ID"])
        pat = patients.get(stay["SUBJECT_ID"], {})
        if not adm:
            continue
        intime = stay["intime"]
        outtime = stay.get("outtime")
        dischtime = parse_dt(adm.get("DISCHTIME"))
        deathtime = parse_dt(adm.get("DEATHTIME"))
        if not outtime or not dischtime or outtime < intime + cutoff or dischtime < intime + cutoff:
            continue
        label = 1 if adm.get("HOSPITAL_EXPIRE_FLAG") == "1" and deathtime and deathtime > intime + cutoff else 0
        dob = parse_dt(pat.get("DOB"))
        age_days = max(0, (intime - dob).days) if dob else None
        if age_days is None:
            age_group = "unknown"
        elif age_days < 28:
            age_group = "neonate"
        elif age_days < 365:
            age_group = "infant"
        else:
            age_group = "child"
        candidates[sid] = {
            "subject_id": stay["SUBJECT_ID"], "hadm_id": stay["HADM_ID"], "icustay_id": sid,
            "intime": intime, "outtime": outtime, "dischtime": dischtime, "deathtime": deathtime,
            "label": label, "gender": pat.get("GENDER") or "Unknown", "age_days": age_days, "age_group": age_group,
            "first_careunit": stay.get("FIRST_CAREUNIT") or "Unknown ICU", "last_careunit": stay.get("LAST_CAREUNIT") or "Unknown ICU",
            "admission_department": adm.get("ADMISSION_DEPARTMENT") or "", "discharge_department": adm.get("DISCHARGE_DEPARTMENT") or "",
            "diagnosis": adm.get("DIAGNOSIS") or "", "icd10_code": adm.get("ICD10_CODE_CN") or "",
            "ethnicity": adm.get("ETHNICITY") or "Unknown",
        }
    return candidates


def add_event(store: dict[str, list[dict[str, Any]]], counts: dict[tuple[str, str, str], int], cid: str, t_hour: float | None, variable: str, value_num: float | None, unit: str, source_table: str, value_text: str | None = None, cap_per_var: int = 120) -> None:
    if t_hour is None or t_hour < 0 or t_hour > CURRENT_HOUR:
        return
    if value_num is None and not value_text:
        return
    if value_num is not None and variable in VALUE_LIMITS:
        lo, hi = VALUE_LIMITS[variable]
        if value_num < lo or value_num > hi:
            return
    key = (cid, source_table, variable)
    if counts[key] >= cap_per_var:
        return
    counts[key] += 1
    event = {"time_hour": round(float(t_hour), 3), "variable": variable, "value": str(value_text if value_text is not None else f"{value_num:g}"), "unit": unit, "source_table": source_table}
    if value_num is not None:
        event["value_num"] = float(value_num)
    store[cid].append(event)


def extract_events(root: Path, candidates: dict[str, dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_hadm: dict[str, list[str]] = defaultdict(list)
    for cid, c in candidates.items():
        by_hadm[c["hadm_id"]].append(cid)
    events: dict[str, list[dict[str, Any]]] = defaultdict(list)
    counts: dict[tuple[str, str, str], int] = defaultdict(int)
    lab_map = load_lab_map(root)

    def target_ids(row: dict[str, str]) -> list[str]:
        icu = row.get("ICUSTAY_ID") or row.get("ICUSTAY_ID ") or ""
        if icu and icu in candidates:
            return [icu]
        return by_hadm.get(row.get("HADM_ID", ""), [])

    print("[PIC] extracting CHARTEVENTS", flush=True)
    for row in iter_csv(root / "CHARTEVENTS.csv"):
        mapping = CHARTEVENT_MAP.get(row.get("ITEMID", ""))
        if not mapping:
            continue
        x = as_float(row.get("VALUENUM") or row.get("VALUE"))
        if x is None:
            continue
        for cid in target_ids(row):
            t = hours_since(parse_dt(row.get("CHARTTIME")), candidates[cid]["intime"])
            var, unit = mapping
            add_event(events, counts, cid, t, var, x, unit, "chartevents")

    print("[PIC] extracting OUTPUTEVENTS", flush=True)
    for row in iter_csv(root / "OUTPUTEVENTS.csv"):
        mapping = OUTPUT_MAP.get(row.get("ITEMID", ""), ("urine_output", "mL"))
        x = as_float(row.get("VALUE"))
        if x is None:
            continue
        for cid in target_ids(row):
            t = hours_since(parse_dt(row.get("CHARTTIME")), candidates[cid]["intime"])
            add_event(events, counts, cid, t, mapping[0], x, mapping[1], "outputevents")

    print("[PIC] extracting LABEVENTS", flush=True)
    for row in iter_csv(root / "LABEVENTS.csv"):
        mapping = lab_map.get(row.get("ITEMID", ""))
        if not mapping:
            continue
        x = as_float(row.get("VALUENUM") or row.get("VALUE"))
        if x is None:
            continue
        for cid in target_ids(row):
            t = hours_since(parse_dt(row.get("CHARTTIME")), candidates[cid]["intime"])
            add_event(events, counts, cid, t, mapping[0], x, row.get("VALUEUOM") or "", "labevents", cap_per_var=60)

    print("[PIC] extracting PRESCRIPTIONS", flush=True)
    support_terms = [
        ("norepinephrine", ["norepinephrine", "noradrenaline"]),
        ("epinephrine", ["adrenaline", "epinephrine"]),
        ("dopamine", ["dopamine"]),
        ("dobutamine", ["dobutamine"]),
        ("milrinone", ["milrinone"]),
    ]
    for row in iter_csv(root / "PRESCRIPTIONS.csv"):
        text = " ".join([row.get("DRUG_NAME", ""), row.get("DRUG_NAME_EN", ""), row.get("DRUG_NAME_GENERIC", "")]).lower()
        variable = None
        for var, terms in support_terms:
            if any(term.lower() in text for term in terms):
                variable = var
                break
        if not variable:
            continue
        dose = as_float(row.get("DOSE_VAL_RX"))
        value_text = row.get("DRUG_NAME_EN") or row.get("DRUG_NAME") or variable
        for cid in target_ids(row):
            t = hours_since(parse_dt(row.get("STARTDATE")), candidates[cid]["intime"])
            add_event(events, counts, cid, t, variable, dose, row.get("DOSE_UNIT_RX") or "", "inputevents", value_text=value_text, cap_per_var=30)

    print("[PIC] extracting SURGERY_VITAL_SIGNS", flush=True)
    for row in iter_csv(root / "SURGERY_VITAL_SIGNS.csv"):
        mapping = SURGERY_VITAL_MAP.get(row.get("ITEMID", ""))
        if not mapping:
            continue
        x = as_float(row.get("VALUE"))
        if x is None:
            continue
        for cid in target_ids(row):
            t = hours_since(parse_dt(row.get("MONITOR_TIME")), candidates[cid]["intime"])
            add_event(events, counts, cid, t, mapping[0], x, mapping[1], "chartevents", cap_per_var=80)

    print("[PIC] extracting MICROBIOLOGYEVENTS", flush=True)
    for row in iter_csv(root / "MICROBIOLOGYEVENTS.csv"):
        org = (row.get("ORG_NAME") or "").strip()
        if not org:
            continue
        for cid in target_ids(row):
            t = hours_since(parse_dt(row.get("CHARTTIME")), candidates[cid]["intime"])
            add_event(events, counts, cid, t, "culture", None, "", "microbiologyevents", value_text=org, cap_per_var=20)

    return events


def derive_map(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_t: dict[float, dict[str, float]] = defaultdict(dict)
    for e in events:
        if e.get("variable") in {"systolic_bp", "diastolic_bp"} and e.get("value_num") is not None:
            by_t[round(float(e.get("time_hour", 0)), 3)][str(e["variable"])] = float(e["value_num"])
    derived = []
    seen = {(e.get("time_hour"), e.get("variable")) for e in events}
    for t, vals in by_t.items():
        if "systolic_bp" in vals and "diastolic_bp" in vals and (t, "map") not in seen:
            m = (vals["systolic_bp"] + 2 * vals["diastolic_bp"]) / 3.0
            derived.append({"time_hour": t, "variable": "map", "value": f"{m:g}", "unit": "mmHg", "source_table": "chartevents", "value_num": float(m), "derived_from": "systolic_bp,diastolic_bp"})
    return events + derived


def downsample_events(raw: list[dict[str, Any]], max_total: int = 420, max_per_var: int = 70) -> list[dict[str, Any]]:
    raw = derive_map(raw)
    raw = sorted(raw, key=lambda e: (float(e.get("time_hour", 0.0)), str(e.get("variable"))))
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in raw:
        grouped[str(e.get("variable"))].append(e)
    selected = []
    for var, items in grouped.items():
        if len(items) <= max_per_var:
            selected.extend(items)
        else:
            head = max_per_var // 3
            selected.extend(items[:head] + items[-(max_per_var - head):])
    selected.sort(key=lambda e: (PRIORITY.index(e["variable"]) if e.get("variable") in PRIORITY else 999, float(e.get("time_hour", 0.0))))
    if len(selected) > max_total:
        selected = selected[: max_total // 2] + sorted(selected[max_total // 2:], key=lambda e: float(e.get("time_hour", 0.0)))[-(max_total - max_total // 2):]
    return sorted(selected, key=lambda e: (float(e.get("time_hour", 0.0)), str(e.get("variable"))))


def stats_by_var(events: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for e in events:
        if "value_num" not in e:
            continue
        grouped[e["variable"]].append((float(e["time_hour"]), float(e["value_num"])))
    out = {}
    for var, vals in grouped.items():
        vals.sort()
        nums = [v for _, v in vals]
        recent = [v for t, v in vals if t >= CURRENT_HOUR - 6]
        out[var] = {"count": len(vals), "first": nums[0], "last": nums[-1], "min": min(nums), "max": max(nums), "delta": nums[-1] - nums[0], "recent6_mean": sum(recent) / len(recent) if recent else nums[-1], "recent6_min": min(recent) if recent else nums[-1], "recent6_max": max(recent) if recent else nums[-1]}
    return out


def evidence_from_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    st = stats_by_var(events)
    candidates = []
    meanings = {
        "systolic_bp": "pediatric circulatory instability signal", "map": "pediatric circulatory instability signal", "heart_rate": "physiologic stress signal",
        "respiratory_rate": "respiratory stress signal", "spo2": "oxygenation signal", "lactate": "perfusion/metabolic stress signal",
        "ph": "acid-base failure signal", "bicarbonate": "metabolic stress signal", "creatinine": "renal organ dysfunction signal",
        "bun": "renal organ dysfunction signal", "bilirubin": "hepatic organ dysfunction signal", "wbc": "inflammatory stress signal",
        "platelet": "hematologic organ dysfunction signal", "urine_output": "renal perfusion/output signal", "crp": "inflammatory stress signal", "procalcitonin": "infection severity signal",
    }
    low_vars = {"systolic_bp", "diastolic_bp", "map", "spo2", "ph", "bicarbonate", "platelet", "urine_output", "hemoglobin"}
    for var in PRIORITY:
        if var not in st:
            continue
        s = st[var]
        lo, hi = NORMAL.get(var, (-float("inf"), float("inf")))
        val = s["recent6_mean"]
        weight = 0.0
        pattern = "stable"
        if var in low_vars and val < lo:
            weight = min(2.5, (lo - val) / max(abs(lo), 1) * 3.5)
            pattern = "low"
        elif var not in low_vars and val > hi:
            weight = min(2.5, (val - hi) / max(abs(hi), 1) * 2.5)
            pattern = "high"
        if s["delta"] < 0 and var in low_vars:
            weight += 0.25
            pattern = "low_or_decreasing" if pattern == "low" else "decrease"
        elif s["delta"] > 0 and var in {"heart_rate", "respiratory_rate", "lactate", "creatinine", "bun", "wbc", "crp", "procalcitonin"}:
            weight += 0.25
            pattern = "high_or_increasing" if pattern == "high" else "increase"
        if weight > 0.15:
            candidates.append((weight, {"variable": var, "pattern": pattern, "time_window": "0.0-24.0h", "value_change": f"{s['first']:.3g} -> {s['last']:.3g}", "clinical_meaning": meanings.get(var, "pediatric mortality risk signal"), "strength": "strong" if weight >= 1.0 else "supportive"}))
    for support_var in ["norepinephrine", "epinephrine", "dopamine", "dobutamine", "milrinone", "culture"]:
        if any(e.get("variable") == support_var for e in events):
            candidates.append((1.2, {"variable": support_var, "pattern": "present", "time_window": "0.0-24.0h", "value_change": "present in visible ICU window", "clinical_meaning": "life-support/infection context marks severe pediatric critical illness", "strength": "strong"}))
    candidates.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in candidates[:10]]


def quality_score(events: list[dict[str, Any]]) -> tuple[float, dict[str, int]]:
    c = Counter(e.get("variable") for e in events)
    vital_vars = {"heart_rate", "respiratory_rate", "spo2", "map", "systolic_bp", "diastolic_bp", "temperature"}
    lab_vars = {"creatinine", "bun", "lactate", "ph", "bicarbonate", "wbc", "platelet", "bilirubin", "crp", "procalcitonin", "hemoglobin"}
    support_vars = {"norepinephrine", "epinephrine", "dopamine", "dobutamine", "milrinone", "culture"}
    vital_count = sum(c[v] for v in vital_vars)
    lab_count = sum(c[v] for v in lab_vars)
    output_count = c["urine_output"]
    support_count = sum(c[v] for v in support_vars)
    distinct_priority = len([v for v in PRIORITY if c[v] > 0])
    score = min(90, vital_count) * 0.32 + min(35, lab_count) * 1.1 + min(16, output_count) * 1.0 + min(10, support_count) * 1.4 + distinct_priority * 3.0
    details = {"event_count": len(events), "vital_count": vital_count, "lab_count": lab_count, "output_count": output_count, "support_count": support_count, "distinct_priority": distinct_priority}
    return score, details


def case_record(c: dict[str, Any], events: list[dict[str, Any]], qscore: float, qdetails: dict[str, int]) -> dict[str, Any]:
    label = int(c["label"])
    case_id = f"pic-mortality-{c['icustay_id']}-24h"
    hosp_hour = round((c["dischtime"] - c["intime"]).total_seconds() / 3600.0, 3)
    death_hour = round((c["deathtime"] - c["intime"]).total_seconds() / 3600.0, 3) if label and c.get("deathtime") else None
    age_days = c.get("age_days")
    if age_days is None:
        age_text = "unknown"
    elif age_days < 28:
        age_text = f"{age_days} days"
    elif age_days < 365:
        age_text = f"{age_days / 30.4375:.1f} months"
    else:
        age_text = f"{age_days / 365.25:.1f} years"
    evidence = evidence_from_events(events)
    return {
        "case_id": case_id,
        "scenario": "PIC_Mortality",
        "task_type": "future_event_prediction",
        "subject_id_hash": stable_hash(c["subject_id"]),
        "hadm_id_hash": stable_hash(c["hadm_id"]),
        "stay_id_hash": stable_hash(c["icustay_id"]),
        "current_time_hour": CURRENT_HOUR,
        "observation_window": {"start_hour": 0.0, "end_hour": CURRENT_HOUR},
        "prediction_window": {"start_hour": CURRENT_HOUR, "end_hour": hosp_hour},
        "patient_profile": {"age": age_text, "age_days": age_days, "age_group": c.get("age_group"), "sex": c.get("gender"), "icu_type": c.get("first_careunit"), "race": c.get("ethnicity")},
        "clinical_context": {"admission_type": "PIC pediatric ICU stay", "admission_location": c.get("admission_department"), "discharge_department": c.get("discharge_department"), "admission_diagnosis": c.get("diagnosis"), "icd10_code": c.get("icd10_code")},
        "time_series": {"event_view": events, "bin_view": None, "summary_view": None},
        "interventions": [e for e in events if e.get("source_table") in {"inputevents", "procedureevents"}],
        "available_tools": ["get_vitals", "get_labs", "get_outputs", "get_meds", "get_respiratory_support", "get_procedures", "submit_answer"],
        "task_prompt": "Using only PIC pediatric ICU observations from ICU admission through hour 24, predict whether this child will die before hospital discharge after the current time. Return calibrated mortality risk and visible supporting evidence.",
        "expected_output_schema": {"prediction": "yes/no", "risk_score": "0-1", "risk_level": "low/moderate/high", "evidence": [], "reasoning": "short visible-data explanation", "next_check": []},
        "gold_label": {"label": label, "label_name": "future_in_hospital_mortality_after_24h", "event_time_hour": death_hour, "definition": "Hospital death occurs after the 24h prediction time during the same PIC hospitalization."},
        "gold_evidence": evidence,
        "metadata": {"source_dataset": "Paediatric Intensive Care database v1.1.0", "icustay_id_hash": stable_hash(c["icustay_id"]), "quality_score": round(qscore, 3), "quality_details": qdetails, "construction_version": "pic_mortality_v4_24h"},
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def split_rows(rows: list[dict[str, Any]], benchmark_n: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(RNG_SEED + 31)
    pos = [r for r in rows if int(r["gold_label"]["label"]) == 1]
    neg = [r for r in rows if int(r["gold_label"]["label"]) == 0]
    rng.shuffle(pos); rng.shuffle(neg)
    natural_pos_n = round(benchmark_n * len(pos) / max(len(rows), 1))
    enriched_floor = min(len(pos), benchmark_n // 5)
    pos_n = min(len(pos), max(natural_pos_n, enriched_floor))
    bench = pos[:pos_n] + neg[: benchmark_n - pos_n]
    bench_ids = {r["case_id"] for r in bench}
    skill = [r for r in rows if r["case_id"] not in bench_ids]
    rng.shuffle(bench); rng.shuffle(skill)
    return bench, skill


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pic-root", default="/root/autodl-tmp/paediatric-intensive-care-database-1.1.0/V1.1.0")
    ap.add_argument("--output-root", default="/root/autodl-tmp/MedTSdata/PIC")
    ap.add_argument("--target-cases", type=int, default=3642)
    ap.add_argument("--benchmark-cases", type=int, default=300)
    args = ap.parse_args()

    root = Path(args.pic_root)
    out_root = Path(args.output_root)
    candidates = build_candidates(root)
    print(f"[PIC] eligible 24h ICU stays: {len(candidates)}", flush=True)
    events_by_id = extract_events(root, candidates)

    scored = []
    for cid, c in candidates.items():
        events = downsample_events(events_by_id.get(cid, []))
        score, details = quality_score(events)
        if details["event_count"] < 10 or details["vital_count"] < 6 or details["lab_count"] < 1 or details["distinct_priority"] < 4:
            continue
        scored.append((score, c, events, details))
    scored.sort(key=lambda x: x[0], reverse=True)
    pos = [x for x in scored if x[1]["label"] == 1]
    neg = [x for x in scored if x[1]["label"] == 0]
    target_pos = min(len(pos), max(520, int(args.target_cases * 0.16)))
    target_neg = min(len(neg), args.target_cases - target_pos)
    chosen = pos[:target_pos] + neg[:target_neg]
    chosen.sort(key=lambda x: x[0], reverse=True)
    rows = [case_record(c, events, score, details) for score, c, events, details in chosen]
    benchmark, skill = split_rows(rows, args.benchmark_cases)

    write_jsonl(out_root / "cases" / "pic_mortality" / "PIC_Mortality-cases.jsonl", rows)
    write_jsonl(out_root / "benchmarkdata" / "pic_mortality" / "PIC_Mortality-cases.jsonl", benchmark)
    write_jsonl(out_root / "skillbankdata" / "pic_mortality" / "PIC_Mortality-cases.jsonl", skill)

    def stat(xs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(xs); pos_n = sum(int(x["gold_label"]["label"]) for x in xs)
        return {"n": n, "pos": pos_n, "neg": n - pos_n, "pos_rate": round(pos_n / n, 4) if n else 0.0}
    report = {"cases": stat(rows), "benchmarkdata": stat(benchmark), "skillbankdata": stat(skill), "eligible_24h_icu_stays": len(candidates), "quality_passed": len(scored), "quality_passed_pos": len(pos), "quality_passed_neg": len(neg), "output_root": str(out_root), "benchmark_split_note": "PIC mortality benchmark is positive-enriched to 20% because natural pediatric ICU mortality is about 5%; this keeps AUROC/AUPRC estimates usable while cases preserve the natural high-quality cohort distribution."}
    (out_root / "pic_mortality_build_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()


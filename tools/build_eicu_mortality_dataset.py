#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

CURRENT_HOUR = 24.0
CURRENT_MIN = int(CURRENT_HOUR * 60)
RNG_SEED = 20260708

VITAL_MAP = {
    "temperature": ("temperature", "C"),
    "sao2": ("spo2", "%"),
    "heartrate": ("heart_rate", "bpm"),
    "respiration": ("respiratory_rate", "insp/min"),
    "systemicsystolic": ("systolic_bp", "mmHg"),
    "systemicdiastolic": ("diastolic_bp", "mmHg"),
    "systemicmean": ("map", "mmHg"),
    "noninvasivesystolic": ("systolic_bp", "mmHg"),
    "noninvasivediastolic": ("diastolic_bp", "mmHg"),
    "noninvasivemean": ("map", "mmHg"),
    "cvp": ("cvp", "mmHg"),
}

APACHE_EVENT_MAP = {
    "urine": ("urine_output", "mL"),
    "wbc": ("wbc", "K/uL"),
    "temperature": ("temperature", "C"),
    "respiratoryrate": ("respiratory_rate", "insp/min"),
    "heartrate": ("heart_rate", "bpm"),
    "meanbp": ("map", "mmHg"),
    "ph": ("ph", ""),
    "creatinine": ("creatinine", "mg/dL"),
    "pao2": ("pao2", "mmHg"),
    "pco2": ("paco2", "mmHg"),
    "bun": ("bun", "mg/dL"),
    "glucose": ("glucose", "mg/dL"),
    "bilirubin": ("bilirubin", "mg/dL"),
    "fio2": ("fio2", "%"),
}

NORMAL = {
    "map": (65, 110), "systolic_bp": (90, 160), "heart_rate": (50, 110),
    "respiratory_rate": (8, 24), "spo2": (92, 100), "temperature": (36, 38),
    "gcs": (13, 15), "lactate": (0, 2.2), "ph": (7.35, 7.45),
    "bicarbonate": (22, 29), "base_excess": (-3, 3), "creatinine": (0, 1.3),
    "bun": (0, 25), "bilirubin": (0, 1.2), "wbc": (4, 12),
    "platelet": (150, 450), "urine_output": (40, 100000), "fio2": (21, 50),
    "peep": (0, 10),
}

PRIORITY = [
    "map", "systolic_bp", "heart_rate", "respiratory_rate", "spo2", "temperature", "gcs",
    "lactate", "ph", "bicarbonate", "base_excess", "creatinine", "bun", "bilirubin",
    "wbc", "platelet", "urine_output", "fio2", "peep", "norepinephrine",
    "vasopressin", "dopamine", "epinephrine", "phenylephrine", "mechanical_ventilation",
]


def stable_hash(value: str) -> str:
    return hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:16]


def as_float(value: Any) -> float | None:
    if value is None:
        return None
    s = str(value).strip().replace(",", "")
    if not s or s.lower() in {"nan", "null", "none", "na", ""}:
        return None
    try:
        x = float(s)
    except ValueError:
        return None
    if not math.isfinite(x):
        return None
    return x


def age_value(raw: str) -> int | None:
    raw = (raw or "").strip()
    if not raw:
        return None
    if raw.startswith(">"):
        return 90
    try:
        return int(float(raw))
    except ValueError:
        return None


def norm_lab(name: str) -> str | None:
    s = (name or "").strip().lower()
    s2 = s.replace(" ", "").replace("-", "").replace("_", "")
    if s in {"bun", "blood urea nitrogen"} or s2 == "bun":
        return "bun"
    if "creatinine" in s:
        return "creatinine"
    if "lactate" in s:
        return "lactate"
    if s in {"ph", "pH".lower()} or s2 == "ph":
        return "ph"
    if "bicarbonate" in s or s in {"hco3", "total co2"} or "hco3" in s2:
        return "bicarbonate"
    if "base excess" in s or s2 == "baseexcess":
        return "base_excess"
    if s in {"wbc", "wbc x 1000", "white blood cell count"} or "wbc" in s2:
        return "wbc"
    if "platelet" in s or "plt" == s2:
        return "platelet"
    if "bilirubin" in s and "total" in s:
        return "bilirubin"
    if s == "bilirubin":
        return "bilirubin"
    if s in {"pao2", "pa o2"} or "pao2" in s2:
        return "pao2"
    if s in {"paco2", "pa co2"} or "paco2" in s2 or s2 == "pco2":
        return "paco2"
    if s == "sodium":
        return "sodium"
    if s == "glucose":
        return "glucose"
    return None


def norm_resp_label(label: str, value: str) -> tuple[str | None, float | None, str, str | None]:
    l = (label or "").strip().lower()
    v = as_float(value)
    if "fio2" in l:
        return "fio2", v, "%", None
    if l == "peep" or "peep" in l:
        return "peep", v, "cmH2O", None
    if "vent on/off" in l or "vent mode" in l or "rt vent" in l:
        val = (value or "").strip()
        if val:
            return "mechanical_ventilation", None, "", val
    return None, None, "", None


def add_event(store: dict[str, list[dict[str, Any]]], counts: dict[tuple[str, str, str], int], pid: str, t_min: float | None, variable: str, value_num: float | None, unit: str, source_table: str, value_text: str | None = None, cap_per_var: int = 120) -> None:
    if t_min is None or t_min < 0 or t_min > CURRENT_MIN:
        return
    if value_num is None and not value_text:
        return
    key = (pid, source_table, variable)
    if counts[key] >= cap_per_var:
        return
    counts[key] += 1
    event = {
        "time_hour": round(float(t_min) / 60.0, 3),
        "variable": variable,
        "value": str(value_text if value_text is not None else f"{value_num:g}"),
        "unit": unit,
        "source_table": source_table,
    }
    if value_num is not None:
        event["value_num"] = float(value_num)
    store[pid].append(event)


def read_patients(eicu_root: Path, pool_positive: int, pool_negative: int) -> dict[str, dict[str, Any]]:
    rng = random.Random(RNG_SEED)
    positives, negatives = [], []
    path = eicu_root / "patient.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            age = age_value(row.get("age", ""))
            if age is None or age < 18:
                continue
            unit_off = as_float(row.get("unitdischargeoffset"))
            hosp_off = as_float(row.get("hospitaldischargeoffset"))
            if unit_off is None or hosp_off is None or unit_off < CURRENT_MIN or hosp_off < CURRENT_MIN:
                continue
            status = (row.get("hospitaldischargestatus") or "").strip().lower()
            if status not in {"alive", "expired"}:
                continue
            item = {
                "patientunitstayid": row["patientunitstayid"],
                "patienthealthsystemstayid": row.get("patienthealthsystemstayid"),
                "uniquepid": row.get("uniquepid"),
                "age": age,
                "sex": row.get("gender") or "Unknown",
                "ethnicity": row.get("ethnicity") or "Unknown",
                "hospitalid": row.get("hospitalid"),
                "wardid": row.get("wardid"),
                "unittype": row.get("unittype") or "Unknown ICU",
                "apacheadmissiondx": row.get("apacheadmissiondx") or "",
                "hospitaladmitsource": row.get("hospitaladmitsource") or "",
                "unitadmitsource": row.get("unitadmitsource") or "",
                "unitdischargeoffset": unit_off,
                "hospitaldischargeoffset": hosp_off,
                "hospitaldischargestatus": row.get("hospitaldischargestatus") or "",
                "label": 1 if status == "expired" else 0,
            }
            (positives if item["label"] else negatives).append(item)
    rng.shuffle(positives)
    rng.shuffle(negatives)
    selected = positives[:pool_positive] + negatives[:pool_negative]
    rng.shuffle(selected)
    return {x["patientunitstayid"]: x for x in selected}


def iter_csv_gz(path: Path) -> Iterable[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def extract_events(eicu_root: Path, patients: dict[str, dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    ids = set(patients)
    events: dict[str, list[dict[str, Any]]] = defaultdict(list)
    counts: dict[tuple[str, str, str], int] = defaultdict(int)

    print("[eICU] extracting apacheApsVar")
    for row in iter_csv_gz(eicu_root / "apacheApsVar.csv.gz"):
        pid = row.get("patientunitstayid")
        if pid not in ids:
            continue
        for col, (var, unit) in APACHE_EVENT_MAP.items():
            x = as_float(row.get(col))
            if x is None or x < 0:
                continue
            source = "labevents" if var in {"wbc", "ph", "creatinine", "pao2", "paco2", "bun", "glucose", "bilirubin"} else "chartevents"
            add_event(events, counts, pid, CURRENT_MIN, var, x, unit, source, cap_per_var=8)
        eyes, motor, verbal = as_float(row.get("eyes")), as_float(row.get("motor")), as_float(row.get("verbal"))
        if eyes and motor and verbal and min(eyes, motor, verbal) > 0:
            add_event(events, counts, pid, CURRENT_MIN, "gcs", eyes + motor + verbal, "", "chartevents", cap_per_var=8)
        for col, var in [("vent", "mechanical_ventilation"), ("intubated", "intubation"), ("dialysis", "hemodialysis")]:
            x = as_float(row.get(col))
            if x and x > 0:
                add_event(events, counts, pid, CURRENT_MIN, var, 1.0, "", "procedureevents", value_text="present", cap_per_var=8)

    print("[eICU] extracting vitalPeriodic")
    for row in iter_csv_gz(eicu_root / "vitalPeriodic.csv.gz"):
        pid = row.get("patientunitstayid")
        if pid not in ids:
            continue
        t = as_float(row.get("observationoffset"))
        for col, (var, unit) in VITAL_MAP.items():
            if col.startswith("noninvasive"):
                continue
            x = as_float(row.get(col))
            if x is not None:
                add_event(events, counts, pid, t, var, x, unit, "chartevents")

    print("[eICU] extracting vitalAperiodic")
    for row in iter_csv_gz(eicu_root / "vitalAperiodic.csv.gz"):
        pid = row.get("patientunitstayid")
        if pid not in ids:
            continue
        t = as_float(row.get("observationoffset"))
        for col, (var, unit) in VITAL_MAP.items():
            if not col.startswith("noninvasive"):
                continue
            x = as_float(row.get(col))
            if x is not None:
                add_event(events, counts, pid, t, var, x, unit, "chartevents")

    print("[eICU] extracting lab")
    for row in iter_csv_gz(eicu_root / "lab.csv.gz"):
        pid = row.get("patientunitstayid")
        if pid not in ids:
            continue
        var = norm_lab(row.get("labname", ""))
        if not var:
            continue
        x = as_float(row.get("labresult"))
        unit = row.get("labmeasurenamesystem") or row.get("labmeasurenameinterface") or ""
        add_event(events, counts, pid, as_float(row.get("labresultoffset")), var, x, unit, "labevents")

    print("[eICU] extracting intakeOutput")
    for row in iter_csv_gz(eicu_root / "intakeOutput.csv.gz"):
        pid = row.get("patientunitstayid")
        if pid not in ids:
            continue
        t = as_float(row.get("intakeoutputoffset"))
        label = (row.get("celllabel") or "").lower()
        x = as_float(row.get("cellvaluenumeric"))
        out_total = as_float(row.get("outputtotal"))
        if x is not None and "urine" in label:
            add_event(events, counts, pid, t, "urine_output", x, "mL", "outputevents")
        elif out_total is not None and out_total > 0:
            add_event(events, counts, pid, t, "urine_output", out_total, "mL", "outputevents", cap_per_var=30)

    print("[eICU] extracting infusionDrug")
    vaso_terms = {
        "norepinephrine": "norepinephrine", "levophed": "norepinephrine", "phenylephrine": "phenylephrine",
        "epinephrine": "epinephrine", "vasopressin": "vasopressin", "dopamine": "dopamine",
    }
    for row in iter_csv_gz(eicu_root / "infusionDrug.csv.gz"):
        pid = row.get("patientunitstayid")
        if pid not in ids:
            continue
        name = (row.get("drugname") or "").lower()
        var = next((v for k, v in vaso_terms.items() if k in name), None)
        if not var:
            continue
        rate = as_float(row.get("drugrate")) or as_float(row.get("infusionrate"))
        add_event(events, counts, pid, as_float(row.get("infusionoffset")), var, rate, "", "inputevents", value_text=row.get("drugname"), cap_per_var=40)

    print("[eICU] extracting respiratoryCharting")
    for row in iter_csv_gz(eicu_root / "respiratoryCharting.csv.gz"):
        pid = row.get("patientunitstayid")
        if pid not in ids:
            continue
        var, x, unit, text = norm_resp_label(row.get("respchartvaluelabel", ""), row.get("respchartvalue", ""))
        if not var:
            continue
        src = "chartevents" if var in {"fio2", "peep"} else "procedureevents"
        add_event(events, counts, pid, as_float(row.get("respchartoffset")), var, x, unit, src, value_text=text, cap_per_var=60)

    return events


def downsample_events(raw: list[dict[str, Any]], max_total: int = 420, max_per_var: int = 70) -> list[dict[str, Any]]:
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
        keep = selected[: max_total // 2] + sorted(selected[max_total // 2:], key=lambda e: float(e.get("time_hour", 0.0)))[-(max_total - max_total // 2):]
        selected = keep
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
        out[var] = {
            "count": len(vals), "first": nums[0], "last": nums[-1], "min": min(nums), "max": max(nums),
            "delta": nums[-1] - nums[0], "recent6_mean": sum(recent) / len(recent) if recent else nums[-1],
            "recent6_min": min(recent) if recent else nums[-1], "recent6_max": max(recent) if recent else nums[-1],
        }
    return out


def evidence_from_events(events: list[dict[str, Any]], label: int) -> list[dict[str, Any]]:
    st = stats_by_var(events)
    candidates = []
    meanings = {
        "map": "circulatory instability signal", "systolic_bp": "circulatory instability signal", "heart_rate": "physiologic stress signal",
        "respiratory_rate": "respiratory stress signal", "spo2": "oxygenation signal", "gcs": "neurologic dysfunction signal",
        "lactate": "perfusion/metabolic stress signal", "ph": "acid-base failure signal", "bicarbonate": "metabolic stress signal",
        "creatinine": "renal organ dysfunction signal", "bun": "renal organ dysfunction signal", "platelet": "hematologic organ dysfunction signal",
        "wbc": "inflammatory stress signal", "urine_output": "renal perfusion/output signal", "fio2": "oxygen support burden signal", "peep": "ventilatory support signal",
    }
    for var in PRIORITY:
        if var not in st:
            continue
        s = st[var]
        lo, hi = NORMAL.get(var, (-float("inf"), float("inf")))
        val = s["recent6_mean"]
        weight = 0.0
        pattern = "stable"
        if var in {"map", "systolic_bp", "spo2", "gcs", "ph", "bicarbonate", "platelet", "urine_output"} and val < lo:
            weight = min(2.5, (lo - val) / max(abs(lo), 1) * 4)
            pattern = "low"
        elif var not in {"map", "systolic_bp", "spo2", "gcs", "ph", "bicarbonate", "platelet", "urine_output"} and val > hi:
            weight = min(2.5, (val - hi) / max(abs(hi), 1) * 3)
            pattern = "high"
        if abs(s["delta"]) > 0 and var in {"map", "systolic_bp", "spo2", "gcs", "ph", "bicarbonate", "platelet", "urine_output"} and s["delta"] < 0:
            weight += 0.3
            pattern = "low_or_decreasing" if pattern == "low" else "decrease"
        elif s["delta"] > 0 and var in {"heart_rate", "respiratory_rate", "lactate", "creatinine", "bun", "wbc", "fio2", "peep"}:
            weight += 0.3
            pattern = "high_or_increasing" if pattern == "high" else "increase"
        if weight > 0.15:
            candidates.append((weight, {
                "variable": var,
                "pattern": pattern,
                "time_window": "0.0-24.0h",
                "value_change": f"{s['first']:.3g} -> {s['last']:.3g}",
                "clinical_meaning": meanings.get(var, "mortality risk signal"),
                "strength": "strong" if weight >= 1.0 else "supportive",
            }))
    # Add non-numeric support events.
    for support_var in ["mechanical_ventilation", "intubation", "norepinephrine", "vasopressin", "dopamine", "epinephrine", "phenylephrine"]:
        if any(e.get("variable") == support_var for e in events):
            candidates.append((1.4, {
                "variable": support_var,
                "pattern": "present",
                "time_window": "0.0-24.0h",
                "value_change": "present in visible ICU window",
                "clinical_meaning": "life-support exposure marks severe acute illness",
                "strength": "strong",
            }))
    candidates.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in candidates[:10]]


def quality_score(events: list[dict[str, Any]]) -> tuple[float, dict[str, int]]:
    c = Counter(e.get("variable") for e in events)
    vital_vars = {"heart_rate", "respiratory_rate", "spo2", "map", "systolic_bp", "temperature", "gcs"}
    lab_vars = {"creatinine", "bun", "lactate", "ph", "bicarbonate", "wbc", "platelet", "bilirubin"}
    support_vars = {"mechanical_ventilation", "intubation", "norepinephrine", "vasopressin", "dopamine", "epinephrine", "phenylephrine"}
    vital_count = sum(c[v] for v in vital_vars)
    lab_count = sum(c[v] for v in lab_vars)
    output_count = c["urine_output"]
    support_count = sum(c[v] for v in support_vars)
    distinct_priority = len([v for v in PRIORITY if c[v] > 0])
    score = min(80, vital_count) * 0.35 + min(30, lab_count) * 1.2 + min(12, output_count) * 1.0 + min(10, support_count) * 1.5 + distinct_priority * 3.0
    details = {"event_count": len(events), "vital_count": vital_count, "lab_count": lab_count, "output_count": output_count, "support_count": support_count, "distinct_priority": distinct_priority}
    return score, details


def case_record(patient: dict[str, Any], events: list[dict[str, Any]], qscore: float, qdetails: dict[str, int]) -> dict[str, Any]:
    pid = patient["patientunitstayid"]
    label = int(patient["label"])
    hosp_hour = round(float(patient["hospitaldischargeoffset"]) / 60.0, 3)
    case_id = f"eicu-mortality-{pid}-24h"
    evidence = evidence_from_events(events, label)
    return {
        "case_id": case_id,
        "scenario": "eICU_Mortality",
        "task_type": "future_event_prediction",
        "subject_id_hash": stable_hash(patient.get("uniquepid") or pid),
        "hadm_id_hash": stable_hash(patient.get("patienthealthsystemstayid") or pid),
        "stay_id_hash": stable_hash(pid),
        "current_time_hour": CURRENT_HOUR,
        "observation_window": {"start_hour": 0.0, "end_hour": CURRENT_HOUR},
        "prediction_window": {"start_hour": CURRENT_HOUR, "end_hour": hosp_hour},
        "patient_profile": {"age": patient["age"], "sex": patient["sex"], "icu_type": patient["unittype"], "race": patient["ethnicity"]},
        "clinical_context": {"admission_type": "eICU ICU stay", "admission_location": patient.get("unitadmitsource") or patient.get("hospitaladmitsource"), "apache_admission_diagnosis": patient.get("apacheadmissiondx")},
        "time_series": {"event_view": events, "bin_view": None, "summary_view": None},
        "interventions": [e for e in events if e.get("source_table") in {"inputevents", "procedureevents"}],
        "available_tools": ["get_vitals", "get_labs", "get_outputs", "get_meds", "get_respiratory_support", "get_procedures", "submit_answer"],
        "task_prompt": "Using only eICU observations from ICU admission through hour 24, predict whether this adult ICU patient will die before hospital discharge after the current time. Return calibrated mortality risk and visible supporting evidence.",
        "expected_output_schema": {"prediction": "yes/no", "risk_score": "0-1", "risk_level": "low/moderate/high", "evidence": [], "reasoning": "short visible-data explanation", "next_check": []},
        "gold_label": {"label": label, "label_name": "future_in_hospital_mortality_after_24h", "event_time_hour": hosp_hour if label else None, "definition": "Hospital discharge status is Expired and hospital discharge occurs after the 24h prediction time."},
        "gold_evidence": evidence,
        "metadata": {"source_dataset": "eICU Collaborative Research Database v2.0", "patientunitstayid_hash": stable_hash(pid), "quality_score": round(qscore, 3), "quality_details": qdetails, "construction_version": "eicu_mortality_v1_24h"},
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def split_rows(rows: list[dict[str, Any]], benchmark_n: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(RNG_SEED + 13)
    pos = [r for r in rows if int(r["gold_label"]["label"]) == 1]
    neg = [r for r in rows if int(r["gold_label"]["label"]) == 0]
    rng.shuffle(pos); rng.shuffle(neg)
    pos_n = round(benchmark_n * len(pos) / max(len(rows), 1))
    bench = pos[:pos_n] + neg[: benchmark_n - pos_n]
    bench_ids = {r["case_id"] for r in bench}
    skill = [r for r in rows if r["case_id"] not in bench_ids]
    rng.shuffle(bench); rng.shuffle(skill)
    return bench, skill


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eicu-root", default="/root/autodl-tmp/eicu-collaborative-research-database-2.0")
    ap.add_argument("--output-root", default="/root/autodl-tmp/MedTSdata/eICU")
    ap.add_argument("--target-cases", type=int, default=3600)
    ap.add_argument("--benchmark-cases", type=int, default=300)
    ap.add_argument("--pool-positive", type=int, default=2200)
    ap.add_argument("--pool-negative", type=int, default=5200)
    args = ap.parse_args()

    eicu_root = Path(args.eicu_root)
    out_root = Path(args.output_root)
    patients = read_patients(eicu_root, args.pool_positive, args.pool_negative)
    print(f"[eICU] selected candidate pool: {len(patients)}")
    events_by_pid = extract_events(eicu_root, patients)

    scored = []
    for pid, patient in patients.items():
        events = downsample_events(events_by_pid.get(pid, []))
        score, details = quality_score(events)
        # Require genuine time-series signal across vital and laboratory axes.
        if details["event_count"] < 35 or details["vital_count"] < 20 or details["lab_count"] < 4 or details["distinct_priority"] < 7:
            continue
        scored.append((score, patient, events, details))
    scored.sort(key=lambda x: x[0], reverse=True)

    # Preserve a useful mortality signal while still favoring quality. This is an external validation set, not a prevalence study.
    pos = [x for x in scored if x[1]["label"] == 1]
    neg = [x for x in scored if x[1]["label"] == 0]
    target_pos = min(len(pos), max(700, int(args.target_cases * 0.25)))
    target_neg = args.target_cases - target_pos
    chosen = pos[:target_pos] + neg[:target_neg]
    chosen.sort(key=lambda x: x[0], reverse=True)
    rows = [case_record(patient, events, score, details) for score, patient, events, details in chosen]

    benchmark, skill = split_rows(rows, args.benchmark_cases)
    case_dir = out_root / "cases" / "eicu_mortality"
    bench_dir = out_root / "benchmarkdata" / "eicu_mortality"
    skill_dir = out_root / "skillbankdata" / "eicu_mortality"
    write_jsonl(case_dir / "eICU_Mortality-cases.jsonl", rows)
    write_jsonl(bench_dir / "eICU_Mortality-cases.jsonl", benchmark)
    write_jsonl(skill_dir / "eICU_Mortality-cases.jsonl", skill)

    def stat(xs: list[dict[str, Any]]) -> dict[str, int]:
        return {"n": len(xs), "pos": sum(int(x["gold_label"]["label"]) for x in xs), "neg": sum(1 - int(x["gold_label"]["label"]) for x in xs)}
    report = {"cases": stat(rows), "benchmarkdata": stat(benchmark), "skillbankdata": stat(skill), "output_root": str(out_root)}
    (out_root / "eicu_mortality_build_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

from __future__ import annotations

import re
from typing import Iterable


VARIABLE_ALIASES = {
    "creatinine": ["creatinine", "cr"],
    "urine_output": ["urine", "urine output", "uo"],
    "map": ["map", "mean arterial pressure"],
    "heart_rate": ["heart rate", "hr", "tachycardia"],
    "lactate": ["lactate"],
    "spo2": ["spo2", "oxygen saturation"],
    "fio2": ["fio2"],
    "respiratory_rate": ["respiratory rate", "rr"],
    "wbc": ["wbc", "white blood"],
}

PATTERN_ALIASES = {
    "increase": ["increase", "rising", "rose", "elevated", "up"],
    "decrease": ["decrease", "falling", "dropped", "down"],
    "low": ["low", "hypotension", "hypoxemia", "oliguria"],
    "high": ["high", "elevated"],
    "abnormal": ["abnormal"],
}


def normalize_evidence_item(item) -> dict:
    if isinstance(item, dict):
        return {
            "variable": str(item.get("variable", "")).lower(),
            "pattern": str(item.get("pattern", "")).lower(),
            "time_window": str(item.get("time_window", "")).lower(),
        }
    text = str(item).lower()
    variable = ""
    pattern = ""
    for canonical, aliases in VARIABLE_ALIASES.items():
        if any(a in text for a in aliases):
            variable = canonical
            break
    for canonical, aliases in PATTERN_ALIASES.items():
        if any(a in text for a in aliases):
            pattern = canonical
            break
    m = re.search(r"(\d+)\s*-\s*(\d+)\s*h", text)
    return {"variable": variable, "pattern": pattern, "time_window": m.group(0) if m else ""}


def compatible_pattern(a: str, b: str) -> bool:
    if a == b:
        return True
    return {a, b} <= {"increase", "high"} or {a, b} <= {"decrease", "low"}


def evidence_scores(predicted: Iterable, gold: Iterable[dict]) -> dict:
    pred = [normalize_evidence_item(x) for x in predicted]
    gold_norm = [normalize_evidence_item(x) for x in gold]
    matched_gold = set()
    hits = 0
    for p in pred:
        for idx, g in enumerate(gold_norm):
            if idx in matched_gold:
                continue
            if p["variable"] == g["variable"] and compatible_pattern(p["pattern"], g["pattern"]):
                hits += 1
                matched_gold.add(idx)
                break
    precision = hits / len(pred) if pred else 0.0
    recall = hits / len(gold_norm) if gold_norm else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"evidence_precision": precision, "evidence_recall": recall, "evidence_f1": f1}

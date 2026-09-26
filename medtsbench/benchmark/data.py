from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

SCENARIO_FILES = {
    "AKI": ("aki", "AKI-cases.jsonl"),
    "Shock": ("shock", "Shock-cases.jsonl"),
    "Respiratory_Failure": ("respiratory_failure", "Respiratory_Failure-cases.jsonl"),
    "Sepsis_Deterioration": ("sepsis_deterioration", "Sepsis_Deterioration-cases.jsonl"),
}

# External validation tasks are registered here but deliberately excluded from
# SCENARIO_FILES so existing MIMIC-IV default runs remain unchanged. They are
# activated only when passed explicitly via --scenarios.
EXTERNAL_SCENARIO_FILES = {
    "eICU_Mortality": ("eicu_mortality", "eICU_Mortality-cases.jsonl"),
    "PIC_Mortality": ("pic_mortality", "PIC_Mortality-cases.jsonl"),
}

ALL_SCENARIO_FILES = {**SCENARIO_FILES, **EXTERNAL_SCENARIO_FILES}


def scenario_names() -> list[str]:
    return list(ALL_SCENARIO_FILES)


def scenario_path(data_root: str | Path, split: str, scenario: str) -> Path:
    disease_dir, file_name = ALL_SCENARIO_FILES[scenario]
    return Path(data_root) / split / disease_dir / file_name


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            n += 1
    return n


def load_split(data_root: str | Path, split: str, scenario: str) -> list[dict]:
    return read_jsonl(scenario_path(data_root, split, scenario))


def gold_labels(cases: list[dict]) -> list[int]:
    return [int(c["gold_label"]["label"]) for c in cases]

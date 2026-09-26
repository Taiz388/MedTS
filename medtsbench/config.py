from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_DIR = PROJECT_ROOT / "configs"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


@dataclass(frozen=True)
class Paths:
    mimic_root: Path
    note_root: Path
    output_root: Path
    hosp_dir: Path
    icu_dir: Path
    intermediate_dir: Path
    processed_dir: Path
    jsonl_dir: Path
    interactive_dir: Path
    experience_dir: Path
    reports_dir: Path

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "Paths":
        cfg = load_yaml(path or DEFAULT_CONFIG_DIR / "paths.yaml")
        return cls(**{k: Path(v) for k, v in cfg.items()})

    def ensure_dirs(self) -> None:
        for p in [
            self.output_root,
            self.intermediate_dir,
            self.processed_dir,
            self.jsonl_dir,
            self.interactive_dir,
            self.experience_dir,
            self.reports_dir,
        ]:
            p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ConfigBundle:
    paths: Paths
    scenarios: dict[str, Any]
    mappings: dict[str, Any]
    abnormal_ranges: dict[str, Any]

    @classmethod
    def load(cls, config_dir: str | Path | None = None) -> "ConfigBundle":
        root = Path(config_dir or DEFAULT_CONFIG_DIR)
        return cls(
            paths=Paths.from_yaml(root / "paths.yaml"),
            scenarios=load_yaml(root / "scenarios.yaml"),
            mappings=load_yaml(root / "variable_mappings.yaml"),
            abnormal_ranges=load_yaml(root / "abnormal_ranges.yaml"),
        )


def flatten_itemids(mappings: dict[str, Any], source_table: str | None = None) -> dict[int, str]:
    """Return itemid -> canonical variable for structured item mappings."""
    out: dict[int, str] = {}
    for group in ["labs", "vitals", "outputs", "medications", "procedures"]:
        for variable, spec in mappings.get(group, {}).items():
            if source_table and spec.get("source_table") != source_table:
                continue
            for itemid in spec.get("itemids", []):
                out[int(itemid)] = variable
    return out


def variables_for_source(mappings: dict[str, Any], source_table: str) -> dict[str, list[int]]:
    result: dict[str, list[int]] = {}
    for group in ["labs", "vitals", "outputs", "medications", "procedures"]:
        for variable, spec in mappings.get(group, {}).items():
            if spec.get("source_table") == source_table:
                result[variable] = [int(x) for x in spec.get("itemids", [])]
    return result

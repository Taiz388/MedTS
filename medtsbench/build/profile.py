from __future__ import annotations

from pathlib import Path

from medtsbench.config import Paths


RAW_TABLES = [
    "hosp/admissions.csv.gz",
    "hosp/patients.csv.gz",
    "hosp/labevents.csv.gz",
    "hosp/microbiologyevents.csv.gz",
    "icu/icustays.csv.gz",
    "icu/chartevents.csv.gz",
    "icu/outputevents.csv.gz",
    "icu/inputevents.csv.gz",
    "icu/procedureevents.csv.gz",
]


def _first_line(path: Path) -> str:
    import gzip

    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        return f.readline().strip()


def profile_raw_tables(paths: Paths, out_path: str | Path) -> Path:
    """Write a lightweight availability/header profile for required MIMIC-IV tables."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Raw Data Profile", "", "| table | status | columns |", "|---|---|---|"]
    for rel in RAW_TABLES:
        path = paths.mimic_root / rel
        if not path.exists():
            lines.append(f"| `{rel}` | missing |  |")
            continue
        header = _first_line(path)
        cols = ", ".join(header.split(",")[:12])
        suffix = " ..." if len(header.split(",")) > 12 else ""
        lines.append(f"| `{rel}` | found | {cols}{suffix} |")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


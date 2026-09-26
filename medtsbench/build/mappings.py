from __future__ import annotations

from pathlib import Path

from medtsbench.config import Paths, load_yaml


def search_item_mappings(paths: Paths, out_path: str | Path) -> Path:
    """Materialize the checked itemid mapping table used by the builder.

    The released pipeline uses curated itemids in `configs/variable_mappings.yaml`.
    This command writes a compact audit file so users can inspect the exact raw
    MIMIC-IV itemids used during construction.
    """
    del paths
    root = Path(__file__).resolve().parents[2]
    mappings = load_yaml(root / "configs" / "variable_mappings.yaml")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Curated Variable Mappings", "", "| group | variable | source_table | itemids | unit/category |", "|---|---|---|---|---|"]
    for group in ["labs", "vitals", "outputs", "medications", "procedures"]:
        for variable, spec in mappings.get(group, {}).items():
            itemids = ", ".join(str(x) for x in spec.get("itemids", []))
            unit = spec.get("unit") or spec.get("category") or ""
            lines.append(f"| {group} | `{variable}` | `{spec.get('source_table', '')}` | {itemids} | {unit} |")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


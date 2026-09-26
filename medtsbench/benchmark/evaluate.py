from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from medtsbench.benchmark.data import ALL_SCENARIO_FILES, SCENARIO_FILES, load_split, read_jsonl
from medtsbench.benchmark.evidence import evidence_scores
from medtsbench.benchmark.tool_use import tool_use_scores


def _binary_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    unique_scores, inverse = np.unique(scores, return_inverse=True)
    for idx in range(len(unique_scores)):
        mask = inverse == idx
        if mask.sum() > 1:
            ranks[mask] = ranks[mask].mean()
    rank_sum_pos = ranks[y_true == 1].sum()
    auc = (rank_sum_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    return float(auc)


def _average_precision(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    positives = int(y_true.sum())
    if positives == 0 or positives == len(y_true):
        return None
    order = np.argsort(-scores)
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    precision = tp / (np.arange(len(y_sorted)) + 1)
    return float((precision * y_sorted).sum() / positives)


def _prediction_metrics(y_true: list[int], scores: list[float], threshold: float = 0.5) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    pred = (s >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    accuracy = float((tp + tn) / len(y)) if len(y) else 0.0
    sensitivity = float(tp / (tp + fn)) if tp + fn else 0.0
    specificity = float(tn / (tn + fp)) if tn + fp else 0.0
    precision = float(tp / (tp + fp)) if tp + fp else 0.0
    f1 = float(2 * precision * sensitivity / (precision + sensitivity)) if precision + sensitivity else 0.0
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "negatives": int(len(y) - y.sum()),
        "accuracy": accuracy,
        "balanced_accuracy": float((sensitivity + specificity) / 2),
        "precision": precision,
        "f1": f1,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "brier": float(np.mean((s - y) ** 2)) if len(y) else 0.0,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "auroc": _binary_auc(y, s),
        "auprc": _average_precision(y, s),
    }


def _pred_to_int(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    s = str(value).strip().lower()
    return 1 if s in {"1", "yes", "y", "true", "positive", "high"} else 0


def evaluate_scenario(gold_cases: list[dict], result_rows: list[dict], threshold: float = 0.5) -> dict[str, Any]:
    by_id = {r.get("case_id"): r for r in result_rows if r.get("case_id")}
    y_true, scores = [], []
    ev_scores, tool_scores = [], []
    format_valid = []
    missing = []
    for case in gold_cases:
        cid = case["case_id"]
        row = by_id.get(cid)
        if row is None:
            missing.append(cid)
            continue
        y_true.append(int(case["gold_label"]["label"]))
        score = row.get("risk_score")
        if score is None:
            score = float(_pred_to_int(row.get("prediction")))
        scores.append(float(max(0.0, min(1.0, float(score)))))
        format_valid.append(bool(row.get("format_valid", all(k in row for k in ["case_id", "prediction", "risk_score"]))))
        ev_scores.append(evidence_scores(row.get("evidence", []), case.get("gold_evidence", [])))
        if "tool_calls" in row:
            tool_scores.append(tool_use_scores(row.get("tool_calls") or [], case.get("available_tools", [])))

    pred = _prediction_metrics(y_true, scores, threshold=threshold) if y_true else _prediction_metrics([], [], threshold=threshold)
    pred["expected_cases"] = len(gold_cases)
    pred["missing_results"] = len(missing)
    pred["coverage"] = float((len(gold_cases) - len(missing)) / len(gold_cases)) if gold_cases else 0.0
    pred["format_valid_rate"] = float(mean(format_valid)) if format_valid else 0.0
    if ev_scores:
        for key in ev_scores[0]:
            pred[key] = float(mean(x[key] for x in ev_scores))
    else:
        pred.update({"evidence_precision": 0.0, "evidence_recall": 0.0, "evidence_f1": 0.0})
    if tool_scores:
        for key in tool_scores[0]:
            pred[key] = float(mean(x[key] for x in tool_scores))
    else:
        pred.update({"tool_calls": 0.0, "key_tool_recall": 0.0, "redundant_tool_ratio": 0.0, "future_query_attempts": 0.0})
    return pred


def _macro_average(metrics: list[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    if not metrics:
        return out
    keys = sorted(set().union(*(m.keys() for m in metrics)))
    for key in keys:
        vals = [m[key] for m in metrics if isinstance(m.get(key), (int, float)) and m.get(key) is not None]
        if vals:
            out[key] = float(mean(vals))
    return out


def _write_summary_csv(path: Path, summary: dict[str, Any]) -> None:
    rows = []
    for scenario, metrics in summary.get("scenarios", {}).items():
        row = {"section": "scenario", "scenario": scenario}
        row.update(metrics)
        rows.append(row)
    if summary.get("overall"):
        row = {"section": "overall", "scenario": "ALL_POOLED"}
        row.update(summary["overall"])
        rows.append(row)
    if summary.get("macro_average"):
        row = {"section": "macro_average", "scenario": "ALL_MACRO"}
        row.update(summary["macro_average"])
        rows.append(row)
    keys = ["section", "scenario"] + sorted({k for row in rows for k in row if k not in {"section", "scenario"}})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def evaluate_result_dir(data_root: str | Path, result_dir: str | Path, output_dir: str | Path | None = None) -> dict[str, Any]:
    result_dir = Path(result_dir)
    output_dir = Path(output_dir) if output_dir else result_dir / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"scenarios": {}, "overall": {}, "macro_average": {}}
    scenario_metrics = []
    pooled_gold = []
    pooled_rows = []
    scenario_order = list(SCENARIO_FILES) + [
        scenario
        for scenario in ALL_SCENARIO_FILES
        if scenario not in SCENARIO_FILES and (result_dir / "predictions" / f"{scenario}.jsonl").exists()
    ]
    for scenario in scenario_order:
        result_file = result_dir / "predictions" / f"{scenario}.jsonl"
        if not result_file.exists():
            continue
        gold = load_split(data_root, "benchmarkdata", scenario)
        rows = read_jsonl(result_file)
        metrics = evaluate_scenario(gold, rows)
        summary["scenarios"][scenario] = metrics
        scenario_metrics.append(metrics)
        pooled_gold.extend(gold)
        pooled_rows.extend(rows)
        (output_dir / f"{scenario}_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    if pooled_gold:
        overall = evaluate_scenario(pooled_gold, pooled_rows)
        # Overall rate/score metrics are reported as disease-macro means. The
        # pooled versions are kept for calibration and mixed-cohort analyses.
        macro_overall_metrics = (
            "accuracy",
            "balanced_accuracy",
            "precision",
            "f1",
            "sensitivity",
            "specificity",
            "brier",
            "auroc",
            "auprc",
            "coverage",
            "format_valid_rate",
            "evidence_precision",
            "evidence_recall",
            "evidence_f1",
            "tool_calls",
            "key_tool_recall",
            "redundant_tool_ratio",
            "future_query_attempts",
        )
        for metric in macro_overall_metrics:
            pooled_value = overall.get(metric)
            if pooled_value is not None:
                overall[f"pooled_{metric}"] = pooled_value
            scenario_values = [m.get(metric) for m in scenario_metrics if m.get(metric) is not None]
            if scenario_values:
                overall[metric] = float(mean(scenario_values))
        overall["overall_metric_aggregation"] = "scenario_macro_mean_for_rates_and_scores"
        summary["overall"] = overall
        (output_dir / "overall_metrics.json").write_text(json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8")
    if scenario_metrics:
        summary["macro_average"] = _macro_average(scenario_metrics)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_summary_csv(output_dir / "summary.csv", summary)
    return summary

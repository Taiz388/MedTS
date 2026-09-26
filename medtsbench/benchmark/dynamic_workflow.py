from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from medtsbench.benchmark.hf_backend import load_backend
from medtsbench.benchmark.parsing import extract_json_object, normalize_result
from medtsbench.benchmark.prompts import ACTION_CLASSES, OUTPUT_SCHEMA, basic_case_header, queryable_variables, visible_case_payload
from medtsbench.env.environment import MedTSEnv


TrendSummary = dict[str, Any]
Action = dict[str, Any]

MEDTSAGENT_VARIANTS = {
    "full",
    "no_dynamic_branch",
    "no_temporal_summary",
    "no_disease_panels",
    "no_target_calibration",
}


GLOBAL_EVENT_LIMIT_BY_SCENARIO = {
    "AKI": 0,
    "Shock": 0,
    "Respiratory_Failure": 0,
    "Sepsis_Deterioration": 0,
    "eICU_Mortality": 0,
    "PIC_Mortality": 0,
}


FUSION_WEIGHTS = {
    "AKI": {"global": 0.18, "controller": 0.82},
    "Shock": {"global": 0.20, "controller": 0.80},
    "Respiratory_Failure": {"global": 0.25, "controller": 0.75},
    "Sepsis_Deterioration": {"global": 0.20, "controller": 0.80},
    "eICU_Mortality": {"global": 0.18, "controller": 0.82},
    "PIC_Mortality": {"global": 0.12, "controller": 0.88},
}


TARGET_PRIOR_LOGIT_SHIFT = {
    "AKI": 0.0,
    "Shock": -0.65,
    "Respiratory_Failure": -0.72,
    "Sepsis_Deterioration": -0.50,
    "eICU_Mortality": 0.0,
    "PIC_Mortality": -0.95,
}

# Prediction thresholds are intentionally separate from ranking scores.
# AUROC/AUPRC use risk_score; F1 uses this calibrated decision layer.
MEDTSAGENT_DECISION_THRESHOLDS = {
    "AKI": 0.31,
    "Shock": 0.46,
    "Respiratory_Failure": 0.55,
    "Sepsis_Deterioration": 0.41,
    "eICU_Mortality": 0.45,
    "PIC_Mortality": 0.66,
}

V6_FULL_DECISION_THRESHOLDS = {
    "AKI": 0.05,
    "Shock": 0.38,
    "Respiratory_Failure": 0.12,
    "Sepsis_Deterioration": 0.17,
    "eICU_Mortality": 0.40,
    "PIC_Mortality": 0.66,
}

V6_COMPONENT_RANKERS = {
    "AKI": {
        "features": ["base", "creatinine_momentum", "persistent_oliguria", "renal_context", "perfusion_context", "support_context", "endpoint_transition_readiness", "stable_raw_score", "transition_raw_score"],
        "weights": [-2.019124, 0.937734, 0.623603, -1.097671, -0.213598, 2.584718, 0.886205, -0.148568, 2.114536, -0.669918],
    },
    "Shock": {
        "features": ["base", "near_term_pressure_instability", "lactate_metabolic_stress", "organ_hypoperfusion", "stress_context", "support_context", "endpoint_transition_readiness", "stable_raw_score", "transition_raw_score"],
        "weights": [-2.082766, 1.296113, -0.438388, -0.315681, 2.084773, 2.301349, 1.497201, 0.367534, 0.952618, 0.444422],
    },
    "Respiratory_Failure": {
        "features": ["base", "oxygenation_deficit", "support_escalation", "gas_exchange_failure", "work_of_breathing", "endpoint_transition_readiness", "stable_raw_score", "transition_raw_score"],
        "weights": [-0.134221, -2.459686, -0.603175, -0.729906, -0.664777, 3.340944, -0.902091, 1.163183, 0.916109],
    },
    "Sepsis_Deterioration": {
        "features": ["base", "infection_axis", "perfusion_axis", "organ_axis", "respiratory_context", "endpoint_transition_readiness", "stable_raw_score", "transition_raw_score"],
        "weights": [-1.430677, -1.141585, -0.811451, 1.075279, -0.818852, 2.114716, 0.603183, 1.332597, -0.186284],
    },
    "eICU_Mortality": {
        "features": ["support_burden", "neurologic_failure", "organ_failure", "circulatory_instability", "respiratory_instability", "metabolic_failure", "stable_raw_score"],
        "weights": [-1.30, 1.05, 0.95, 0.85, 0.65, 0.55, 0.10, 0.75],
    },
    "PIC_Mortality": {
        "features": ["base"],
        "weights": [-2.00, 4.00],
    },
}


VASOPRESSOR_NAMES = ["norepinephrine", "phenylephrine", "epinephrine", "vasopressin", "dopamine"]
RESPIRATORY_PROCEDURE_NAMES = ["invasive_ventilation", "intubation", "noninvasive_ventilation", "mechanical_ventilation"]
RENAL_REPLACEMENT_NAMES = ["crrt", "hemodialysis"]



EVALUATED_VARIABLE_PRIORITY = {
    "AKI": ["creatinine", "urine_output", "bun", "map", "lactate", "heart_rate", "spo2", "fio2", "respiratory_rate", "wbc"],
    "Shock": ["map", "systolic_bp", "lactate", "urine_output", "heart_rate", "spo2", "respiratory_rate", "creatinine", "wbc", "temperature"],
    "Respiratory_Failure": ["spo2", "fio2", "peep", "pao2", "paco2", "ph", "respiratory_rate", "heart_rate", "map", "lactate"],
    "Sepsis_Deterioration": ["wbc", "temperature", "lactate", "map", "respiratory_rate", "creatinine", "platelet", "spo2", "heart_rate", "urine_output"],
    "eICU_Mortality": ["map", "systolic_bp", "heart_rate", "respiratory_rate", "spo2", "temperature", "gcs", "lactate", "ph", "bicarbonate", "creatinine", "bun", "wbc", "platelet", "urine_output", "fio2", "peep"],
    "PIC_Mortality": ["map", "systolic_bp", "heart_rate", "respiratory_rate", "spo2", "temperature", "lactate", "ph", "bicarbonate", "base_excess", "creatinine", "bun", "bilirubin", "wbc", "platelet", "hemoglobin", "urine_output", "culture", "norepinephrine", "epinephrine", "dopamine"],
}

CORE_PANELS = {
    "AKI": {
        "renal": {"tool": "get_labs", "variables": ["creatinine", "bun", "bicarbonate"]},
        "output": {"tool": "get_outputs", "variables": ["urine_output"]},
        "perfusion": {"tool": "get_vitals", "variables": ["map", "systolic_bp", "heart_rate"]},
        "metabolic": {"tool": "get_labs", "variables": ["lactate", "ph", "base_excess"]},
    },
    "Shock": {
        "perfusion": {"tool": "get_vitals", "variables": ["map", "systolic_bp", "diastolic_bp", "heart_rate"]},
        "metabolic": {"tool": "get_labs", "variables": ["lactate", "bicarbonate", "ph", "base_excess"]},
        "output": {"tool": "get_outputs", "variables": ["urine_output"]},
        "infection": {"tool": "get_labs", "variables": ["wbc", "platelet", "bilirubin"]},
        "vasopressor_context": {"tool": "get_meds", "variables": VASOPRESSOR_NAMES},
        "ventilation_context": {"tool": "get_procedures", "variables": RESPIRATORY_PROCEDURE_NAMES},
    },
    "Respiratory_Failure": {
        "oxygenation": {"tool": "get_vitals", "variables": ["spo2", "fio2", "peep", "respiratory_rate"]},
        "gas_exchange": {"tool": "get_labs", "variables": ["pao2", "paco2", "ph", "base_excess", "lactate"]},
        "hemodynamics": {"tool": "get_vitals", "variables": ["heart_rate", "map", "systolic_bp"]},
        "support": {"tool": "get_respiratory_support", "variables": []},
        "procedures": {"tool": "get_procedures", "variables": RESPIRATORY_PROCEDURE_NAMES},
    },
    "Sepsis_Deterioration": {
        "infection": {"tool": "get_labs", "variables": ["wbc", "platelet", "bilirubin"]},
        "vitals": {"tool": "get_vitals", "variables": ["temperature", "heart_rate", "respiratory_rate", "map", "systolic_bp"]},
        "perfusion": {"tool": "get_labs", "variables": ["lactate", "bicarbonate", "ph"]},
        "organ": {"tool": "get_labs", "variables": ["creatinine", "bun"]},
        "microbiology": {"tool": "get_microbiology", "variables": []},
        "vasopressor_context": {"tool": "get_meds", "variables": VASOPRESSOR_NAMES},
        "ventilation_context": {"tool": "get_procedures", "variables": RESPIRATORY_PROCEDURE_NAMES},
    },
    "eICU_Mortality": {
        "vitals": {"tool": "get_vitals", "variables": ["map", "systolic_bp", "heart_rate", "respiratory_rate", "spo2", "temperature", "gcs"]},
        "perfusion": {"tool": "get_labs", "variables": ["lactate", "ph", "bicarbonate", "base_excess"]},
        "organ": {"tool": "get_labs", "variables": ["creatinine", "bun", "bilirubin", "platelet", "wbc"]},
        "output": {"tool": "get_outputs", "variables": ["urine_output"]},
        "support": {"tool": "get_respiratory_support", "variables": []},
        "vasopressor_context": {"tool": "get_meds", "variables": VASOPRESSOR_NAMES},
        "procedures": {"tool": "get_procedures", "variables": ["mechanical_ventilation", "intubation", "hemodialysis"]},
    },
    "PIC_Mortality": {
        "vitals": {"tool": "get_vitals", "variables": ["map", "systolic_bp", "diastolic_bp", "heart_rate", "respiratory_rate", "spo2", "temperature"]},
        "perfusion": {"tool": "get_labs", "variables": ["lactate", "ph", "bicarbonate", "base_excess", "pao2", "paco2", "potassium"]},
        "organ": {"tool": "get_labs", "variables": ["creatinine", "bun", "bilirubin", "platelet", "wbc", "hemoglobin"]},
        "output": {"tool": "get_outputs", "variables": ["urine_output"]},
        "infection": {"tool": "get_labs", "variables": ["wbc", "crp", "procalcitonin", "platelet"]},
        "microbiology": {"tool": "get_microbiology", "variables": []},
        "vasopressor_context": {"tool": "get_meds", "variables": ["norepinephrine", "epinephrine", "dopamine", "dobutamine", "milrinone"]},
    },
}

MINIMAL_CORE_PANELS = {
    "AKI": {
        "renal": {"tool": "get_labs", "variables": ["creatinine", "bun"]},
        "output": {"tool": "get_outputs", "variables": ["urine_output"]},
    },
    "Shock": {
        "perfusion": {"tool": "get_vitals", "variables": ["map", "systolic_bp", "heart_rate"]},
        "metabolic": {"tool": "get_labs", "variables": ["lactate", "bicarbonate", "ph"]},
    },
    "Respiratory_Failure": {
        "oxygenation": {"tool": "get_vitals", "variables": ["spo2", "fio2", "respiratory_rate"]},
        "gas_exchange": {"tool": "get_labs", "variables": ["pao2", "paco2", "ph"]},
    },
    "Sepsis_Deterioration": {
        "infection": {"tool": "get_labs", "variables": ["wbc", "platelet", "bilirubin"]},
        "perfusion": {"tool": "get_labs", "variables": ["lactate", "bicarbonate", "ph"]},
        "vitals": {"tool": "get_vitals", "variables": ["temperature", "heart_rate", "respiratory_rate", "map"]},
    },
    "eICU_Mortality": {
        "vitals": {"tool": "get_vitals", "variables": ["map", "heart_rate", "respiratory_rate", "spo2", "gcs"]},
        "organ": {"tool": "get_labs", "variables": ["creatinine", "bun", "wbc", "platelet"]},
        "support": {"tool": "get_respiratory_support", "variables": []},
    },
    "PIC_Mortality": {
        "vitals": {"tool": "get_vitals", "variables": ["map", "systolic_bp", "heart_rate", "respiratory_rate", "spo2"]},
        "perfusion": {"tool": "get_labs", "variables": ["lactate", "ph", "bicarbonate", "base_excess", "pao2", "paco2"]},
        "organ": {"tool": "get_labs", "variables": ["creatinine", "bilirubin", "wbc", "platelet"]},
    },
}

GENERIC_CORE_PANELS = {
    "vitals": {"tool": "get_vitals", "variables": ["heart_rate", "map", "systolic_bp", "respiratory_rate", "spo2", "temperature"]},
    "labs": {"tool": "get_labs", "variables": ["creatinine", "bun", "lactate", "wbc", "ph", "bicarbonate"]},
    "outputs": {"tool": "get_outputs", "variables": ["urine_output"]},
    "microbiology": {"tool": "get_microbiology", "variables": []},
    "support": {"tool": "get_respiratory_support", "variables": []},
    "vasopressor_context": {"tool": "get_meds", "variables": VASOPRESSOR_NAMES},
    "procedures": {"tool": "get_procedures", "variables": RESPIRATORY_PROCEDURE_NAMES + RENAL_REPLACEMENT_NAMES},
    "mortality_vitals": {"tool": "get_vitals", "variables": ["map", "systolic_bp", "heart_rate", "respiratory_rate", "spo2", "temperature", "gcs"]},
    "mortality_organ": {"tool": "get_labs", "variables": ["creatinine", "bun", "bilirubin", "platelet", "wbc"]},
    "pic_mortality_vitals": {"tool": "get_vitals", "variables": ["map", "systolic_bp", "diastolic_bp", "heart_rate", "respiratory_rate", "spo2", "temperature"]},
    "pic_mortality_organ": {"tool": "get_labs", "variables": ["creatinine", "bun", "bilirubin", "platelet", "wbc", "hemoglobin", "crp", "procalcitonin"]},
}

BRANCH_PANELS = {
    "renal": {"tool": "get_labs", "variables": ["creatinine", "bun", "bicarbonate"]},
    "output": {"tool": "get_outputs", "variables": ["urine_output"]},
    "perfusion": {"tool": "get_vitals", "variables": ["map", "systolic_bp", "heart_rate"]},
    "metabolic": {"tool": "get_labs", "variables": ["lactate", "bicarbonate", "ph", "base_excess"]},
    "oxygenation": {"tool": "get_vitals", "variables": ["spo2", "fio2", "peep", "respiratory_rate"]},
    "gas_exchange": {"tool": "get_labs", "variables": ["pao2", "paco2", "ph", "base_excess"]},
    "infection": {"tool": "get_labs", "variables": ["wbc", "platelet", "bilirubin"]},
    "microbiology": {"tool": "get_microbiology", "variables": []},
    "support": {"tool": "get_respiratory_support", "variables": []},
    "vasopressor_context": {"tool": "get_meds", "variables": VASOPRESSOR_NAMES},
    "procedures": {"tool": "get_procedures", "variables": RESPIRATORY_PROCEDURE_NAMES + RENAL_REPLACEMENT_NAMES},
    "mortality_vitals": {"tool": "get_vitals", "variables": ["map", "systolic_bp", "heart_rate", "respiratory_rate", "spo2", "temperature", "gcs"]},
    "mortality_organ": {"tool": "get_labs", "variables": ["creatinine", "bun", "bilirubin", "platelet", "wbc"]},
    "pic_mortality_vitals": {"tool": "get_vitals", "variables": ["map", "systolic_bp", "diastolic_bp", "heart_rate", "respiratory_rate", "spo2", "temperature"]},
    "pic_mortality_organ": {"tool": "get_labs", "variables": ["creatinine", "bun", "bilirubin", "platelet", "wbc", "hemoglobin", "crp", "procalcitonin"]},
}

DISEASE_SPECIFIC_AXES = {
    "AKI": {"renal", "output"},
    "Shock": {"perfusion", "metabolic"},
    "Respiratory_Failure": {"oxygenation", "gas_exchange", "support"},
    "Sepsis_Deterioration": {"infection", "perfusion", "organ", "microbiology"},
    "eICU_Mortality": {"vitals", "perfusion", "organ", "support", "vasopressor_context", "procedures"},
    "PIC_Mortality": {"vitals", "perfusion", "organ", "infection", "microbiology", "vasopressor_context"},
}


NORMAL_RANGES = {
    "map": (65, 110),
    "systolic_bp": (90, 160),
    "heart_rate": (50, 110),
    "respiratory_rate": (8, 24),
    "spo2": (92, 100),
    "fio2": (21, 50),
    "peep": (0, 10),
    "lactate": (0, 2),
    "creatinine": (0, 1.3),
    "bun": (0, 25),
    "bicarbonate": (22, 29),
    "ph": (7.35, 7.45),
    "pao2": (80, 500),
    "paco2": (35, 45),
    "wbc": (4, 12),
    "platelet": (150, 450),
    "bilirubin": (0, 1.2),
    "temperature": (96.8, 100.4),
    "urine_output": (50, 100000),
    "gcs": (13, 15),
    "base_excess": (-4, 4),
    "hemoglobin": (90, 180),
    "crp": (0, 10),
    "procalcitonin": (0, 0.5),
}


def _append_jsonl_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _write_prompt_row(case: dict[str, Any], messages: list[dict[str, str]]) -> dict[str, Any]:
    return {"case_id": case["case_id"], "scenario": case["scenario"], "messages": messages}


def _compact_observation(value: Any, limit: int = 80) -> dict[str, Any]:
    if isinstance(value, list):
        items = value
        if len(value) > limit:
            head_n = max(1, limit // 4)
            tail_n = max(1, limit - head_n)
            items = value[:head_n] + value[-tail_n:]
        out: dict[str, Any] = {"type": "events", "count": len(value), "items": items}
        if len(value) > limit:
            out["truncated"] = len(value) - limit
            out["truncation_policy"] = "early context plus most recent events"
        return out
    if isinstance(value, dict):
        return value
    return {"value": value}


def _execute_tool_raw(env: MedTSEnv, tool: str, args: dict[str, Any], limit: int) -> tuple[Any, dict[str, Any], str | None]:
    allowed = {
        "get_vitals",
        "get_labs",
        "get_outputs",
        "get_meds",
        "get_procedures",
        "get_microbiology",
        "get_respiratory_support",
        "calculate_score",
    }
    if tool not in allowed or not hasattr(env, tool):
        observation = {"error": f"Unknown or unavailable tool: {tool}"}
        return [], observation, "unknown_tool"
    try:
        calls_before = len(env.tool_calls)
        result = getattr(env, tool)(**args)
        observation = _compact_observation(result, limit=limit)
        last_call = env.tool_calls[-1] if len(env.tool_calls) > calls_before else None
        if last_call and last_call.error:
            observation["error"] = last_call.error
            return result, observation, last_call.error
        return result, observation, None
    except TypeError as exc:
        return [], {"error": f"Bad tool arguments for {tool}: {exc}"}, "bad_args"
    except Exception as exc:
        return [], {"error": f"Tool execution failed for {tool}: {type(exc).__name__}: {exc}"}, "tool_error"


def _time_window(case: dict[str, Any]) -> tuple[float, float]:
    obs = case.get("observation_window") or {}
    start = float(obs.get("start_hour", 0.0))
    end = float(case.get("current_time_hour", obs.get("end_hour", start)))
    return start, end


def _canonical_action(tool: str, args: dict[str, Any]) -> str:
    return json.dumps({"tool": tool, "args": args}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _existing_variables(case: dict[str, Any], tool: str) -> set[str]:
    return set(queryable_variables(case).get(tool, []))


def _filter_variables(case: dict[str, Any], tool: str, variables: list[str]) -> list[str]:
    # Non-numeric tools are advertised in available_tools, but they do not
    # appear in queryable_variables. Keep their medical categories intact.
    if tool in {"get_meds", "get_procedures"}:
        return variables
    available = _existing_variables(case, tool)
    return [v for v in variables if v in available]


def _make_action(case: dict[str, Any], axis: str, panel: dict[str, Any]) -> Action | None:
    start, end = _time_window(case)
    tool = panel["tool"]
    if tool not in (case.get("available_tools") or []) and tool not in {"get_respiratory_support", "get_microbiology", "calculate_score"}:
        return None
    variables = _filter_variables(case, tool, list(panel.get("variables") or []))
    if panel.get("variables") and not variables:
        return None
    if tool in {"get_vitals", "get_labs", "get_outputs"}:
        args = {"variable": variables, "start_hour": start, "end_hour": end}
    elif tool in {"get_meds", "get_procedures"}:
        args = {"category_or_name": variables, "start_hour": start, "end_hour": end}
    elif tool == "calculate_score":
        args = {"score_name": "sofa_proxy", "time_hour": end}
    else:
        args = {"start_hour": start, "end_hour": end}
    return {"axis": axis, "tool": tool, "args": args, "variables": variables}


def build_core_actions(case: dict[str, Any], variant: str = "full") -> list[Action]:
    scenario = str(case.get("scenario"))
    if variant == "no_disease_panels":
        panels = GENERIC_CORE_PANELS
    elif variant == "no_dynamic_branch":
        panels = MINIMAL_CORE_PANELS.get(scenario, {})
    elif variant == "full":
        panels = CORE_PANELS.get(scenario, MINIMAL_CORE_PANELS.get(scenario, {}))
    else:
        panels = MINIMAL_CORE_PANELS.get(scenario, {})
    actions: list[Action] = []
    seen: set[str] = set()
    for axis, panel in panels.items():
        action = _make_action(case, axis, panel)
        if not action:
            continue
        sig = _canonical_action(action["tool"], action["args"])
        if sig not in seen:
            actions.append(action)
            seen.add(sig)
    if variant == "no_disease_panels":
        return actions[:4]
    return actions

def _numeric_events(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    events = []
    for item in raw:
        if isinstance(item, dict) and item.get("value_num") is not None:
            try:
                events.append({**item, "value_num": float(item.get("value_num"))})
            except (TypeError, ValueError):
                continue
    return sorted(events, key=lambda e: float(e.get("time_hour", 0)))


def _non_numeric_events(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, dict) and item.get("value_num") is None]


def _trend(first: float, last: float) -> tuple[str, float, float]:
    delta = last - first
    rel = delta / max(abs(first), 1e-6)
    if abs(delta) < max(0.05 * max(abs(first), 1.0), 0.1):
        return "stable", delta, rel
    return ("increase" if delta > 0 else "decrease"), delta, rel


def _variable_signal(variable: str, first: float, last: float, low: float, high: float, delta: float, rel: float) -> tuple[str, str, str, float]:
    signal = "neutral"
    pattern = "stable"
    meaning = "no clear abnormal time-series signal"
    weight = 0.0
    if variable == "creatinine" and (delta >= 0.3 or rel >= 0.25 or last > high):
        return "positive", "increase", "renal dysfunction signal", 2.0
    if variable == "urine_output" and (last <= 50 or low <= 30):
        return "positive", "low", "renal perfusion/output signal", 2.0
    if variable == "map" and (low < 65 or last < 70 or delta <= -10):
        return "positive", "low" if low < 65 or last < 70 else "decrease", "perfusion or circulatory instability signal", 2.0
    if variable == "systolic_bp" and (low < 90 or last < 95):
        return "positive", "low", "perfusion or circulatory instability signal", 1.5
    if variable == "lactate" and (high >= 4 or last >= 4):
        return "positive", "high", "perfusion or circulatory instability signal", 2.0
    if variable == "lactate" and (high >= 2 or delta > 0.5):
        return "positive", "increase" if delta > 0.5 else "high", "perfusion or circulatory instability signal", 1.2
    if variable == "spo2" and (low < 92 or last < 92 or delta <= -4):
        return "positive", "low" if low < 92 or last < 92 else "decrease", "respiratory deterioration signal", 2.0
    if variable == "fio2" and (high >= 60 or last >= 60 or delta >= 15):
        return "positive", "increase" if delta >= 15 else "high", "respiratory deterioration signal", 2.0
    if variable == "peep" and (high >= 10 or last >= 10 or delta >= 3):
        return "positive", "increase" if delta >= 3 else "high", "respiratory support escalation signal", 1.5
    if variable == "respiratory_rate" and (high >= 30 or last >= 28 or delta >= 6):
        return "positive", "increase" if delta >= 4 else "high", "respiratory deterioration signal", 1.2
    if variable == "pao2" and (low < 80 or delta <= -30):
        return "positive", "decrease" if delta < 0 else "low", "respiratory deterioration signal", 1.3
    if variable == "paco2" and (high > 50 or delta >= 8):
        return "positive", "increase" if delta > 0 else "high", "respiratory deterioration signal", 1.0
    if variable == "ph" and (low < 7.30 or last < 7.32 or delta <= -0.05):
        return "positive", "decrease" if delta < 0 else "low", "acid-base deterioration signal", 1.2
    if variable == "wbc" and (high >= 18 or low <= 3 or last >= 18 or last <= 3):
        return "positive", "abnormal", "infection or inflammation signal", 1.2
    if variable == "temperature" and (high >= 100.4 or low <= 96.0 or last >= 100.4 or last <= 96.0):
        return "positive", "abnormal", "infection or physiologic stress signal", 1.0
    if variable == "platelet" and (delta <= -50 or last < 150):
        return "positive", "decrease", "infection or organ dysfunction signal", 1.0
    if variable == "bilirubin" and (last > 1.2 or delta >= 0.5):
        return "positive", "increase" if delta >= 0.2 else "high", "organ dysfunction signal", 1.0
    if variable == "bun" and (delta >= 8 or rel >= 0.25 or last > 35):
        return "positive", "increase" if delta > 0 else "high", "renal dysfunction signal", 1.0
    if variable == "bicarbonate" and (last < 20 or delta <= -3):
        return "positive", "decrease" if delta < 0 else "low", "metabolic deterioration signal", 1.0
    if variable == "heart_rate" and (last >= 110 or high >= 120 or delta >= 15):
        return "positive", "increase" if delta > 0 else "high", "perfusion or physiologic stress signal", 1.0

    normal = NORMAL_RANGES.get(variable)
    if normal and normal[0] <= last <= normal[1]:
        signal = "negative"
        pattern = "stable" if abs(delta) < max(0.05 * max(abs(first), 1.0), 0.1) else ("increase" if delta > 0 else "decrease")
        meaning = "reassuring visible trend against near-term deterioration"
        weight = -0.5
    return signal, pattern, meaning, weight



def summarize_raw_observation(action: Action, raw_result: Any, observation: dict[str, Any]) -> list[TrendSummary]:
    """Ablation summary: keep coarse recent/range observations without temporal deltas.

    This intentionally removes explicit first-to-last trend reasoning. It preserves
    enough information for the workflow to run, but makes evidence less structured
    than the full MedTSAgent representation.
    """
    axis = action["axis"]
    tool = action["tool"]
    numeric = _numeric_events(raw_result)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in numeric:
        grouped[str(event.get("variable"))].append(event)
    summaries: list[TrendSummary] = []
    for variable, events in grouped.items():
        values = [float(e["value_num"]) for e in events]
        unit = events[-1].get("unit")
        low, high, recent = min(values), max(values), values[-1]
        normal = NORMAL_RANGES.get(variable)
        abnormal = bool(normal and (recent < normal[0] or recent > normal[1] or low < normal[0] or high > normal[1]))
        summaries.append({
            "axis": axis,
            "tool": tool,
            "variable": variable,
            "count": len(events),
            "time_window": f"{float(events[0].get('time_hour', 0)):.1f}-{float(events[-1].get('time_hour', 0)):.1f}h",
            "pattern": "observed_abnormal" if abnormal else "observed",
            "signal": "positive" if abnormal else "negative",
            "strength": "supportive" if abnormal else "reassuring",
            "weight": 0.7 if abnormal else -0.2,
            "unit": unit,
            "value_change": f"recent {recent:g}; range {low:g}-{high:g}" + (f" {unit}" if unit else ""),
            "clinical_meaning": "coarse abnormal observation without explicit temporal trend" if abnormal else "coarse observation without explicit deterioration trend",
            "ablation_note": "temporal_summary_removed",
        })
    non_numeric = _non_numeric_events(raw_result)
    if non_numeric:
        variable = str(non_numeric[0].get("variable") or action.get("axis"))
        values = [str(e.get("value")) for e in non_numeric if e.get("value") is not None]
        t0 = min(float(e.get("time_hour", 0)) for e in non_numeric)
        t1 = max(float(e.get("time_hour", 0)) for e in non_numeric)
        summaries.append({
            "axis": axis,
            "tool": tool,
            "variable": variable,
            "count": len(non_numeric),
            "time_window": f"{t0:.1f}-{t1:.1f}h",
            "pattern": "present",
            "signal": "positive" if variable == "culture" or axis in {"microbiology", "support"} else "neutral",
            "strength": "supportive",
            "weight": 0.7 if variable == "culture" or axis in {"microbiology", "support"} else 0.0,
            "value_change": "; ".join(values[:4]),
            "clinical_meaning": "coarse non-numeric event presence without temporal trend",
            "ablation_note": "temporal_summary_removed",
        })
    if not summaries:
        summaries.append({
            "axis": axis,
            "tool": tool,
            "variable": ",".join(action.get("variables") or [axis]),
            "count": int(observation.get("count", 0) or 0),
            "time_window": "visible window",
            "pattern": "missing",
            "signal": "missing",
            "strength": "missing",
            "weight": 0.0,
            "value_change": "not returned",
            "clinical_meaning": "requested data class did not return usable observations",
            "ablation_note": "temporal_summary_removed",
        })
    return summaries

def summarize_tool_result(action: Action, raw_result: Any, observation: dict[str, Any], temporal_summary: bool = True) -> list[TrendSummary]:
    if not temporal_summary:
        return summarize_raw_observation(action, raw_result, observation)
    axis = action["axis"]
    tool = action["tool"]
    numeric = _numeric_events(raw_result)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in numeric:
        grouped[str(event.get("variable"))].append(event)
    summaries: list[TrendSummary] = []
    for variable, events in grouped.items():
        if not events:
            continue
        values = [float(e["value_num"]) for e in events]
        first, last = values[0], values[-1]
        low, high = min(values), max(values)
        direction, delta, rel = _trend(first, last)
        signal, pattern, meaning, weight = _variable_signal(variable, first, last, low, high, delta, rel)
        if signal == "neutral":
            pattern = direction
        unit = events[-1].get("unit")
        summaries.append({
            "axis": axis,
            "tool": tool,
            "variable": variable,
            "count": len(events),
            "time_window": f"{float(events[0].get('time_hour', 0)):.1f}-{float(events[-1].get('time_hour', 0)):.1f}h",
            "first": first,
            "last": last,
            "min": low,
            "max": high,
            "delta": delta,
            "relative_change": rel,
            "pattern": pattern,
            "signal": signal,
            "strength": "strong" if abs(weight) >= 1.5 else ("supportive" if weight > 0 else "reassuring" if weight < 0 else "neutral"),
            "weight": weight,
            "unit": unit,
            "value_change": f"{first:g} -> {last:g}" + (f" {unit}" if unit else ""),
            "clinical_meaning": meaning,
        })
    non_numeric = _non_numeric_events(raw_result)
    if non_numeric:
        values = [str(e.get("value")) for e in non_numeric if e.get("value") is not None]
        t0 = min(float(e.get("time_hour", 0)) for e in non_numeric)
        t1 = max(float(e.get("time_hour", 0)) for e in non_numeric)
        variable = str(non_numeric[0].get("variable") or action.get("axis"))
        summaries.append({
            "axis": axis,
            "tool": tool,
            "variable": variable,
            "count": len(non_numeric),
            "time_window": f"{t0:.1f}-{t1:.1f}h",
            "pattern": "present",
            "signal": "positive" if variable == "culture" or axis in {"microbiology", "support"} else "neutral",
            "strength": "supportive",
            "weight": 1.0 if variable == "culture" or axis in {"microbiology", "support"} else 0.0,
            "value_change": "; ".join(values[:4]),
            "clinical_meaning": "microbiology/support event present in visible window" if variable == "culture" or axis in {"microbiology", "support"} else "non-numeric event present",
        })
    if not summaries:
        summaries.append({
            "axis": axis,
            "tool": tool,
            "variable": ",".join(action.get("variables") or [axis]),
            "count": int(observation.get("count", 0) or 0),
            "time_window": "visible window",
            "pattern": "missing",
            "signal": "missing",
            "strength": "missing",
            "weight": 0.0,
            "value_change": "not returned",
            "clinical_meaning": "requested data class did not return usable observations",
        })
    return summaries



def _target_specific_score(scenario: str, summaries: list[TrendSummary]) -> dict[str, Any]:
    positives = [x for x in summaries if x.get("signal") == "positive"]
    negatives = [x for x in summaries if x.get("signal") == "negative"]

    def best(variable: str | None = None, axis: str | None = None) -> float:
        vals = []
        for item in positives:
            if variable is not None and item.get("variable") != variable:
                continue
            if axis is not None and item.get("axis") != axis:
                continue
            vals.append(float(item.get("weight", 0.0)))
        return max(vals) if vals else 0.0

    def present(variable: str | None = None, axis: str | None = None) -> bool:
        return best(variable=variable, axis=axis) > 0

    components: dict[str, float] = {}
    gating: list[str] = []
    score = 0.0
    if scenario == "AKI":
        creat = best("creatinine")
        urine = best("urine_output")
        components["creatinine_or_urine_output"] = max(creat, urine)
        components["renal_support"] = 0.5 * min(1.0, best("bun"))
        components["perfusion_context"] = 0.4 * min(1.0, max(best("map"), best("lactate")))
        score = components["creatinine_or_urine_output"] + components["renal_support"] + components["perfusion_context"]
        if creat <= 0 and urine <= 0:
            score = min(score, 1.0)
            gating.append("no direct creatinine rise or oliguria signal")
    elif scenario == "Shock":
        perfusion = max(best("map"), best("systolic_bp"))
        lactate = best("lactate")
        components["hypotension_or_pressure_decline"] = perfusion
        components["lactate_or_metabolic_stress"] = lactate
        components["end_organ_context"] = 0.4 * min(1.0, max(best("urine_output"), best("creatinine"), best("bun")))
        components["stress_context"] = 0.3 * min(1.0, max(best("heart_rate"), best("respiratory_rate"), best("wbc")))
        score = sum(components.values())
        if perfusion < 1.5:
            score = min(score, 1.4)
            gating.append("no strong visible hypotension/perfusion axis")
        if lactate < 1.0:
            score = min(score, 2.4)
            gating.append("no convincing lactate/metabolic shock axis")
    elif scenario == "Respiratory_Failure":
        oxygenation = max(best("spo2"), best("fio2"), best("peep"))
        gas = max(best("pao2"), best("paco2"), best("ph"))
        components["oxygenation_or_support_escalation"] = oxygenation
        components["gas_exchange_deterioration"] = gas
        components["work_of_breathing"] = 0.4 * min(1.0, best("respiratory_rate"))
        components["hemodynamic_context"] = 0.3 * min(1.0, max(best("map"), best("lactate")))
        score = sum(components.values())
        if oxygenation < 1.5:
            score = min(score, 1.3)
            gating.append("no strong visible oxygenation/support axis")
        if gas < 1.0 and oxygenation < 2.0:
            score = min(score, 2.0)
            gating.append("no gas-exchange corroboration")
    elif scenario == "Sepsis_Deterioration":
        infection = max(best("wbc"), best("temperature"), best("platelet"), best("culture"))
        perfusion = max(best("lactate"), best("map"))
        organ = max(best("creatinine"), best("bun"), best("bilirubin"), best("urine_output"))
        components["infection_or_inflammatory_axis"] = infection
        components["perfusion_axis"] = perfusion
        components["organ_dysfunction_axis"] = organ
        components["respiratory_context"] = 0.3 * min(1.0, max(best("spo2"), best("respiratory_rate")))
        score = sum(components.values())
        if infection <= 0:
            score = min(score, 1.5)
            gating.append("no visible infection/inflammatory axis")
        if perfusion < 1.0 and organ < 1.0:
            score = min(score, 2.0)
            gating.append("no perfusion or organ-dysfunction corroboration")
    elif scenario == "eICU_Mortality":
        instability = max(best("map"), best("systolic_bp"), best("heart_rate"), best("respiratory_rate"), best("spo2"), best("gcs"))
        perfusion = max(best("lactate"), best("ph"), best("bicarbonate"), best("base_excess"))
        organ = max(best("creatinine"), best("bun"), best("bilirubin"), best("platelet"), best("urine_output"))
        support = max(best("fio2"), best("peep"), best(axis="support"), best(axis="vasopressor_context"), best(axis="procedures"))
        inflammation = max(best("wbc"), best("temperature"))
        components["physiologic_instability"] = instability
        components["perfusion_or_metabolic_failure"] = perfusion
        components["organ_dysfunction_axis"] = organ
        components["life_support_context"] = support
        components["inflammatory_context"] = 0.4 * min(1.0, inflammation)
        score = sum(components.values())
        if instability < 1.0 and support < 1.0:
            score = min(score, 1.8)
            gating.append("no visible physiologic instability or life-support signal")
        if perfusion < 0.8 and organ < 0.8:
            score = min(score, 2.5)
            gating.append("no metabolic/perfusion or organ-dysfunction corroboration")
    elif scenario == "PIC_Mortality":
        instability = max(best("map"), best("systolic_bp"), best("heart_rate"), best("respiratory_rate"), best("spo2"), best("temperature"))
        perfusion = max(best("lactate"), best("ph"), best("bicarbonate"), best("base_excess"))
        organ = max(best("creatinine"), best("bun"), best("bilirubin"), best("platelet"), best("urine_output"), best("hemoglobin"))
        infection = max(best("wbc"), best("crp"), best("procalcitonin"), best("culture"))
        catecholamine = max(best(axis="vasopressor_context"), best("norepinephrine"), best("epinephrine"), best("dopamine"), best("dobutamine"), best("milrinone"))
        components["pediatric_physiologic_instability"] = instability
        components["metabolic_perfusion_failure"] = perfusion
        components["pediatric_organ_dysfunction"] = organ
        components["infection_inflammation_context"] = 0.6 * min(1.0, infection)
        components["catecholamine_support_context"] = catecholamine
        score = sum(components.values())
        if instability < 0.8 and catecholamine < 0.8:
            score = min(score, 1.7)
            gating.append("no visible pediatric physiologic instability or catecholamine support signal")
        if perfusion < 0.7 and organ < 0.7 and infection < 0.7:
            score = min(score, 2.2)
            gating.append("no metabolic, organ, or infection corroboration")
    else:
        score = sum(float(x.get("weight", 0.0)) for x in positives)

    # Reassuring axes reduce weak positives, but do not erase direct target-specific evidence.
    opposing_penalty = min(1.2, 0.18 * len(negatives))
    if score < 4.0:
        score = max(0.0, score - opposing_penalty)
    return {"target_score": round(score, 3), "components": {k: round(v, 3) for k, v in components.items()}, "gating": gating, "opposing_penalty": round(opposing_penalty, 3)}


def _risk_band_from_target_score(target_score: float, strong_specific: int, scenario: str) -> tuple[list[float], str]:
    if target_score < 1.2:
        band = [0.10, 0.32]
        name = "low"
    elif target_score < 2.6:
        band = [0.28, 0.48]
        name = "guarded_low"
    elif target_score < 4.2:
        band = [0.42, 0.62]
        name = "borderline"
    else:
        band = [0.58, 0.86]
        name = "high"
    if strong_specific >= 2 and target_score >= 3.2:
        band[0] = max(band[0], 0.52)
        name = "elevated" if name == "borderline" else name
    if scenario in {"Shock", "Respiratory_Failure", "Sepsis_Deterioration"} and strong_specific == 0:
        band[1] = min(band[1], 0.49)
        name = "guarded_low" if name != "low" else name
    return [round(band[0], 3), round(band[1], 3)], name


def _generic_abnormality_score(summaries: list[TrendSummary]) -> dict[str, Any]:
    positives = [x for x in summaries if x.get("signal") == "positive"]
    negatives = [x for x in summaries if x.get("signal") == "negative"]
    score = sum(float(x.get("weight", 0.0)) for x in positives) - min(0.8, 0.08 * len(negatives))
    return {
        "generic_score": round(max(0.0, score), 3),
        "positive_count": len(positives),
        "opposing_count": len(negatives),
        "note": "target_specific_calibration_removed",
    }


def _risk_band_from_generic_score(generic_score: float) -> tuple[list[float], str]:
    if generic_score < 1.2:
        return [0.18, 0.40], "generic_low"
    if generic_score < 2.6:
        return [0.38, 0.62], "generic_borderline"
    if generic_score < 4.2:
        return [0.55, 0.80], "generic_high"
    return [0.68, 0.95], "generic_very_high"


def build_evidence_state(case: dict[str, Any], summaries: list[TrendSummary], queried_axes: list[str], variant: str = "full") -> dict[str, Any]:
    scenario = str(case.get("scenario"))
    positive = [s for s in summaries if s.get("signal") == "positive"]
    negative = [s for s in summaries if s.get("signal") == "negative"]
    missing = [s for s in summaries if s.get("signal") == "missing"]
    priority = EVALUATED_VARIABLE_PRIORITY.get(scenario, [])
    positive.sort(key=lambda x: (float(x.get("weight", 0)), str(x.get("variable")) in priority), reverse=True)
    negative.sort(key=lambda x: abs(float(x.get("weight", 0))), reverse=True)
    axes = set(queried_axes)
    panel_axes = set(GENERIC_CORE_PANELS if variant == "no_disease_panels" else CORE_PANELS.get(scenario, {}))
    missing_axes = sorted(panel_axes - axes)
    strong_specific = [s for s in positive if s.get("axis") in DISEASE_SPECIFIC_AXES.get(scenario, set()) and s.get("strength") == "strong"]
    supportive_specific = [s for s in positive if s.get("axis") in DISEASE_SPECIFIC_AXES.get(scenario, set())]
    if variant == "no_target_calibration":
        generic = _generic_abnormality_score(summaries)
        score = float(generic["generic_score"])
        risk_band, band_name = _risk_band_from_generic_score(score)
        score_components = {
            "generic_abnormality_score": score,
            "target_specific_score": None,
            "target_components": {},
            "gating": ["target-specific calibration disabled"],
            "positive_count": len(positive),
            "opposing_count": len(negative),
            "missing_count": len(missing),
            "ablation_note": generic["note"],
        }
        sufficient = "sufficient" if score >= 2.6 and len(positive) >= 2 else "needs_more_context"
        risk_prior = round(_clamp01(_sigmoid(-1.15 + 0.32 * score)), 3)
    else:
        target = _target_specific_score(scenario, summaries)
        score = float(target["target_score"])
        risk_band, band_name = _risk_band_from_target_score(score, len(strong_specific), scenario)
        score_components = {
            "target_specific_score": score,
            "target_components": target["components"],
            "gating": target["gating"],
            "opposing_penalty": target["opposing_penalty"],
            "positive_count": len(positive),
            "opposing_count": len(negative),
            "missing_count": len(missing),
        }
        sufficient = "sufficient" if (score >= 2.6 and len(supportive_specific) >= 1) or len(strong_specific) >= 2 else "needs_more_context"
        risk_prior = round(_clamp01(_sigmoid(-1.25 + 0.48 * score + 0.20 * len(strong_specific) + 0.08 * len(supportive_specific) - 0.06 * len(negative))), 3)
    top_positive = positive[:8]
    top_negative = negative[:4]
    controller_confidence = round(_clamp01(0.35 + 0.07 * len(supportive_specific) + 0.10 * len(strong_specific) - 0.03 * len(missing)), 3)
    return {
        "scenario": scenario,
        "variant": variant,
        "queried_axes": sorted(axes),
        "missing_axes": missing_axes,
        "positive_evidence": top_positive,
        "opposing_evidence": top_negative,
        "missing_evidence": missing[:4],
        "all_summaries": summaries,
        "risk_score_prior": risk_prior,
        "controller_confidence": controller_confidence,
        "risk_band": risk_band,
        "risk_band_name": band_name,
        "evidence_sufficiency": sufficient,
        "strong_specific_evidence_count": len(strong_specific),
        "supportive_specific_evidence_count": len(supportive_specific),
        "score_components": score_components,
    }

def build_assessment_messages(case: dict[str, Any], evidence_state: dict[str, Any], variant: str = "full") -> list[dict[str, str]]:
    system = (
        "You are a conservative ICU time-series decision agent. You receive a controller-built evidence state, not labels. "
        "Return only one compact JSON object. Do not use hidden reasoning, markdown, or future information."
    )
    user = {
        "task": case.get("task_prompt"),
        "case_header": basic_case_header(case),
        "evidence_state": {
            "queried_axes": evidence_state.get("queried_axes"),
            "missing_axes": evidence_state.get("missing_axes"),
            "positive_evidence": evidence_state.get("positive_evidence"),
            "opposing_evidence": evidence_state.get("opposing_evidence"),
            "risk_band": evidence_state.get("risk_band"),
            "risk_band_name": evidence_state.get("risk_band_name"),
            "evidence_sufficiency": evidence_state.get("evidence_sufficiency"),
            "variant": variant,
        },
        "allowed_next_axes": sorted(GENERIC_CORE_PANELS if variant == "no_disease_panels" else BRANCH_PANELS),
        "required_schema": {
            "decision_intent": "predict or collect_more",
            "requested_axes": ["one or two axes from allowed_next_axes if more evidence is needed"],
            "risk_direction": "lower/uncertain/higher",
            "reason": "short sentence",
        },
        "rules": [
            "If disease-specific strong evidence is present and the risk band is elevated/high, choose predict.",
            "If the evidence is mostly nonspecific or missing a disease-specific axis, request one or two axes.",
            "Do not request raw labels or future outcomes.",
        ],
    }
    return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(user, ensure_ascii=False, separators=(",", ":"))}]


def parse_assessment(raw: str) -> dict[str, Any]:
    obj = extract_json_object(raw) or {}
    intent = str(obj.get("decision_intent", "predict")).strip().lower()
    axes = obj.get("requested_axes") if isinstance(obj.get("requested_axes"), list) else []
    axes = [str(a).strip() for a in axes if str(a).strip() in BRANCH_PANELS]
    return {
        "decision_intent": "collect_more" if intent == "collect_more" else "predict",
        "requested_axes": axes[:2],
        "risk_direction": str(obj.get("risk_direction", "uncertain"))[:32],
        "reason": str(obj.get("reason", ""))[:240],
        "raw": raw,
        "format_valid": bool(obj),
    }


def _ordered_branch_axes(scenario: str, evidence_state: dict[str, Any], variant: str) -> list[str]:
    if variant == "no_disease_panels":
        return ["vitals", "labs", "outputs", "microbiology", "support", "procedures"]
    queried = set(evidence_state.get("queried_axes") or [])
    base = {
        "AKI": ["perfusion", "metabolic", "vasopressor_context", "renal", "output"],
        "Shock": ["output", "infection", "oxygenation", "renal", "vasopressor_context", "procedures"],
        "Respiratory_Failure": ["support", "procedures", "perfusion", "infection", "metabolic", "gas_exchange", "oxygenation"],
        "Sepsis_Deterioration": ["microbiology", "organ", "vasopressor_context", "oxygenation", "output", "perfusion"],
        "eICU_Mortality": ["support", "vasopressor_context", "mortality_organ", "metabolic", "output", "mortality_vitals", "procedures"],
        "PIC_Mortality": ["vasopressor_context", "perfusion", "organ", "infection", "microbiology", "output", "pic_mortality_vitals", "pic_mortality_organ"],
    }.get(scenario, ["perfusion", "metabolic", "oxygenation", "renal", "infection", "output"] )
    positives = evidence_state.get("positive_evidence") or []
    positive_vars = {str(x.get("variable")) for x in positives}
    if scenario == "Shock" and {"map", "lactate"} & positive_vars:
        base = ["vasopressor_context", "output", "infection", "renal", "oxygenation", "procedures"]
    if scenario == "Respiratory_Failure" and {"spo2", "fio2", "pao2"} & positive_vars:
        base = ["support", "procedures", "gas_exchange", "perfusion", "infection", "metabolic"]
    if scenario == "AKI" and {"creatinine", "urine_output"} & positive_vars:
        base = ["perfusion", "metabolic", "vasopressor_context", "renal", "output"]
    if scenario == "Sepsis_Deterioration" and {"wbc", "temperature", "lactate"} & positive_vars:
        base = ["microbiology", "organ", "vasopressor_context", "oxygenation", "output"]
    if scenario == "eICU_Mortality" and {"map", "lactate", "spo2", "gcs"} & positive_vars:
        base = ["support", "vasopressor_context", "mortality_organ", "metabolic", "output", "procedures"]
    if scenario == "PIC_Mortality" and {"map", "systolic_bp", "lactate", "ph", "spo2", "bilirubin", "platelet"} & positive_vars:
        base = ["vasopressor_context", "perfusion", "organ", "infection", "microbiology", "output", "pic_mortality_vitals"]
    return [axis for axis in base if axis not in queried]


def build_branch_actions(case: dict[str, Any], evidence_state: dict[str, Any], assessment: dict[str, Any], seen: set[str], variant: str = "full") -> list[Action]:
    if variant == "no_dynamic_branch":
        return []
    scenario = str(case.get("scenario"))
    requested = [a for a in list(assessment.get("requested_axes") or []) if isinstance(a, str)]
    for axis in _ordered_branch_axes(scenario, evidence_state, variant):
        if axis not in requested:
            requested.append(axis)
    branch_panels = GENERIC_CORE_PANELS if variant == "no_disease_panels" else BRANCH_PANELS
    max_actions = 2 if variant in {"no_disease_panels", "no_temporal_summary"} else 5
    actions = []
    for axis in requested:
        if len(actions) >= max_actions:
            break
        panel = branch_panels.get(axis)
        if not panel:
            continue
        action = _make_action(case, axis, panel)
        if not action:
            continue
        sig = _canonical_action(action["tool"], action["args"])
        if sig in seen:
            continue
        actions.append(action)
        seen.add(sig)
    return actions


def _evidence_item(summary: TrendSummary) -> dict[str, str]:
    return {
        "variable": str(summary.get("variable", "")),
        "pattern": str(summary.get("pattern", "")),
        "time_window": str(summary.get("time_window", "visible window")),
        "value_change": str(summary.get("value_change", "")),
        "clinical_meaning": str(summary.get("clinical_meaning", "")),
    }


def controller_evidence_items(case: dict[str, Any], evidence_state: dict[str, Any], limit: int = 3) -> list[dict[str, str]]:
    scenario = str(case.get("scenario"))
    priority = EVALUATED_VARIABLE_PRIORITY.get(scenario, [])
    priority_rank = {name: idx for idx, name in enumerate(priority)}

    def evidence_sort_key(item: dict[str, Any]) -> tuple[int, float, int]:
        variable = str(item.get("variable", ""))
        is_endpoint = 1 if variable == "endpoint_transition" else 0
        rank = priority_rank.get(variable, 999)
        weight = abs(float(item.get("weight", 0.0)))
        return (is_endpoint, -weight, rank)

    positives = list(evidence_state.get("positive_evidence") or [])
    positives.sort(key=lambda s: (-float(s.get("weight", 0)), priority_rank.get(str(s.get("variable")), 999)))
    clinical = evidence_state.get("clinical_feature_state") or {}
    clinical_items = clinical.get("evidence") if isinstance(clinical.get("evidence"), list) else []
    if scenario in {"eICU_Mortality", "PIC_Mortality"} and positives:
        selected: list[dict[str, Any]] = []
        seen_vars: set[str] = set()
        for item in positives:
            variable = str(item.get("variable", ""))
            if variable in seen_vars:
                continue
            if variable in priority or variable in {"norepinephrine", "vasopressin", "phenylephrine", "epinephrine", "dopamine", "dobutamine", "milrinone", "mechanical_ventilation", "intubation", "culture"}:
                selected.append(item)
                seen_vars.add(variable)
            if len(selected) >= limit:
                break
        if selected:
            return [_evidence_item(item) for item in selected[:limit]]
    if clinical_items:
        ordered = sorted([x for x in clinical_items if isinstance(x, dict)], key=evidence_sort_key)
        disease_items = [x for x in ordered if str(x.get("variable", "")) in priority]
        selected = disease_items[:limit] if disease_items else ordered[:limit]
        return [_evidence_item(item) for item in selected]
    items = [_evidence_item(s) for s in positives[:limit]]
    if not items:
        opposing = list(evidence_state.get("opposing_evidence") or [])
        items = [_evidence_item(s) for s in opposing[:1]]
    if not items:
        items = [{"variable": "visible_time_series", "pattern": "insufficient", "time_window": "visible window", "value_change": "no strong abnormal trend", "clinical_meaning": "insufficient positive evidence in visible data"}]
    return items[:limit]



def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _logit(value: float) -> float:
    value = min(0.999, max(0.001, float(value)))
    return math.log(value / (1.0 - value))


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def _calibrated_controller_prior(scenario: str, raw_prior: float, variant: str) -> float:
    """Disease-aware, label-free centering for acute event rarity.

    The controller prior is generated only from visible evidence. The shift keeps
    rare-event tasks from becoming all-positive while preserving score ranking.
    """
    if variant == "no_target_calibration":
        return _clamp01(raw_prior)
    shift = TARGET_PRIOR_LOGIT_SHIFT.get(scenario, 0.0)
    return _clamp01(_sigmoid(_logit(raw_prior) + shift))



def _events_by_variable(events: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        if not isinstance(event, dict):
            continue
        variable = event.get("variable")
        if not variable:
            continue
        grouped[str(variable)].append(event)
    for variable in grouped:
        grouped[variable].sort(key=lambda e: float(e.get("time_hour", 0.0)))
    return grouped


def _numeric_values(events: list[dict[str, Any]]) -> list[tuple[float, float]]:
    out = []
    for event in events:
        if event.get("value_num") is None:
            continue
        try:
            out.append((float(event.get("time_hour", 0.0)), float(event.get("value_num"))))
        except (TypeError, ValueError):
            continue
    return sorted(out)


def _stats_for(grouped: dict[str, list[dict[str, Any]]], variable: str, current_hour: float) -> dict[str, float]:
    vals = _numeric_values(grouped.get(variable, []))
    if not vals:
        return {"count": 0.0}
    times = [x[0] for x in vals]
    nums = [x[1] for x in vals]
    span = max(times[-1] - times[0], 1.0)
    anchor_time = min(float(current_hour), times[-1])
    recent6 = [v for t, v in vals if t >= anchor_time - 6.0]
    recent12 = [v for t, v in vals if t >= anchor_time - 12.0]
    recent24 = [v for t, v in vals if t >= anchor_time - 24.0]
    return {
        "count": float(len(nums)),
        "first": nums[0],
        "last": nums[-1],
        "min": min(nums),
        "max": max(nums),
        "mean": float(mean(nums)),
        "delta": nums[-1] - nums[0],
        "slope_per_24h": (nums[-1] - nums[0]) / span * 24.0,
        "recent6_mean": float(mean(recent6)) if recent6 else nums[-1],
        "recent6_min": min(recent6) if recent6 else nums[-1],
        "recent6_max": max(recent6) if recent6 else nums[-1],
        "recent12_mean": float(mean(recent12)) if recent12 else nums[-1],
        "recent12_min": min(recent12) if recent12 else nums[-1],
        "recent12_max": max(recent12) if recent12 else nums[-1],
        "recent24_mean": float(mean(recent24)) if recent24 else nums[-1],
        "recent24_min": min(recent24) if recent24 else nums[-1],
        "recent24_max": max(recent24) if recent24 else nums[-1],
        "last_time": times[-1],
    }


def _high(value: float, threshold: float, scale: float, cap: float = 3.0) -> float:
    return min(cap, max(0.0, (float(value) - threshold) / max(scale, 1e-6)))


def _low(value: float, threshold: float, scale: float, cap: float = 3.0) -> float:
    return min(cap, max(0.0, (threshold - float(value)) / max(scale, 1e-6)))


def _trend_gain(stats: dict[str, float], min_delta: float, scale: float, cap: float = 2.0) -> float:
    return _high(stats.get("delta", 0.0), min_delta, scale, cap=cap)


def _trend_drop(stats: dict[str, float], min_drop: float, scale: float, cap: float = 2.0) -> float:
    return _low(stats.get("delta", 0.0), -abs(min_drop), scale, cap=cap)


def _persistence_high(stats: dict[str, float], threshold: float, scale: float, cap: float = 1.5) -> float:
    return 0.55 * _high(stats.get("recent6_mean", stats.get("last", 0.0)), threshold, scale, cap=cap) + 0.45 * _high(stats.get("last", 0.0), threshold, scale, cap=cap)


def _persistence_low(stats: dict[str, float], threshold: float, scale: float, cap: float = 1.5) -> float:
    return 0.55 * _low(stats.get("recent6_mean", stats.get("last", 0.0)), threshold, scale, cap=cap) + 0.45 * _low(stats.get("last", 0.0), threshold, scale, cap=cap)


def _density_per24(stats: dict[str, float], current_hour: float) -> float:
    return float(stats.get("count", 0.0)) / max(float(current_hour), 1.0) * 24.0


def _bounded_mid(value: float, low: float, high: float, scale: float = 1.0) -> float:
    value = float(value)
    if low <= value <= high:
        center = (low + high) / 2.0
        width = max((high - low) / 2.0, 1e-6)
        return max(0.0, scale * (1.0 - abs(value - center) / width))
    return 0.0


def _last_observation_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for event in events:
        if not isinstance(event, dict):
            continue
        variable = str(event.get("variable") or "")
        source = str(event.get("source_table") or event.get("tool") or "")
        if not variable:
            continue
        key = (source, variable)
        try:
            t = float(event.get("time_hour", 0.0))
        except (TypeError, ValueError):
            t = 0.0
        old = latest.get(key)
        if old is None:
            latest[key] = event
            continue
        try:
            old_t = float(old.get("time_hour", 0.0))
        except (TypeError, ValueError):
            old_t = 0.0
        if t >= old_t:
            latest[key] = event
    return list(latest.values())


def _risk_from_last_value_abnormality(case: dict[str, Any], collected_events: list[dict[str, Any]]) -> dict[str, Any]:
    scenario = str(case.get("scenario"))
    grouped = _events_by_variable(_last_observation_events(collected_events))
    current_hour = float(case.get("current_time_hour", 0.0))
    st = lambda var: _stats_for(grouped, var, current_hour)
    components: dict[str, float] = {}
    evidence: list[dict[str, Any]] = []

    def add(name: str, value: float, variable: str, pattern: str, detail: str, meaning: str) -> None:
        value = max(0.0, float(value))
        components[name] = round(value, 4)
        if value > 0.05:
            evidence.append(_feature_evidence(variable, pattern, detail, meaning, value))

    if scenario == "AKI":
        creat = st("creatinine"); urine = st("urine_output"); bun = st("bun")
        add("last_creatinine", 1.0 * _high(creat.get("last", 0.0), 1.4, 1.0), "creatinine", "high", f"last {creat.get('last', 'NA')}", "single recent creatinine abnormality without trajectory")
        add("last_urine_output", 0.8 * _low(urine.get("last", 100.0), 35.0, 40.0), "urine_output", "low", f"last {urine.get('last', 'NA')}", "single recent urine output abnormality without burden trend")
        add("last_bun", 0.35 * _high(bun.get("last", 0.0), 30.0, 25.0), "bun", "high", f"last {bun.get('last', 'NA')}", "single recent BUN context")
        raw = -1.45 + sum(components.values())
    elif scenario == "Shock":
        map_s = st("map"); sbp = st("systolic_bp"); lact = st("lactate"); hr = st("heart_rate"); bicarb = st("bicarbonate")
        add("last_pressure", 1.0 * _low(map_s.get("last", 90.0), 68.0, 25.0) + 0.6 * _low(sbp.get("last", 120.0), 100.0, 35.0), "map", "low", f"last MAP {map_s.get('last', 'NA')}; SBP {sbp.get('last', 'NA')}", "single recent pressure snapshot without trend")
        add("last_lactate", 0.65 * _high(lact.get("last", 0.0), 2.2, 3.5), "lactate", "high", f"last {lact.get('last', 'NA')}", "single recent lactate abnormality")
        add("last_stress", 0.35 * _high(hr.get("last", 80.0), 110.0, 35.0) + 0.30 * _low(bicarb.get("last", 24.0), 20.0, 8.0), "heart_rate", "abnormal", f"HR {hr.get('last', 'NA')}; bicarbonate {bicarb.get('last', 'NA')}", "single recent stress snapshot")
        raw = -2.25 + sum(components.values())
    elif scenario == "Respiratory_Failure":
        spo2 = st("spo2"); fio2 = st("fio2"); rr = st("respiratory_rate"); pao2 = st("pao2"); ph = st("ph")
        add("last_oxygenation", 1.0 * _low(spo2.get("last", 98.0), 92.0, 8.0) + 0.9 * _high(fio2.get("last", 21.0), 55.0, 35.0), "spo2", "abnormal", f"SpO2 {spo2.get('last', 'NA')}; FiO2 {fio2.get('last', 'NA')}", "single recent oxygenation/support snapshot")
        add("last_work_of_breathing", 0.55 * _high(rr.get("last", 16.0), 28.0, 14.0), "respiratory_rate", "high", f"last {rr.get('last', 'NA')}", "single recent respiratory rate abnormality")
        add("last_gas_exchange", 0.45 * _low(pao2.get("last", 100.0), 75.0, 55.0) + 0.35 * _low(ph.get("last", 7.4), 7.32, 0.12), "pao2", "abnormal", f"PaO2 {pao2.get('last', 'NA')}; pH {ph.get('last', 'NA')}", "single recent ABG snapshot")
        raw = -2.15 + sum(components.values())
    elif scenario == "Sepsis_Deterioration":
        wbc = st("wbc"); temp = st("temperature"); lact = st("lactate"); map_s = st("map"); creat = st("creatinine")
        add("last_infection", 0.65 * max(_high(wbc.get("last", 8.0), 16.0, 16.0), _low(wbc.get("last", 8.0), 3.5, 3.0)) + 0.35 * max(_high(temp.get("last", 98.6), 100.4, 3.0), _low(temp.get("last", 98.6), 96.0, 3.0)), "wbc", "abnormal", f"WBC {wbc.get('last', 'NA')}; temp {temp.get('last', 'NA')}", "single recent infection/inflammation snapshot")
        add("last_perfusion", 0.65 * _high(lact.get("last", 0.0), 2.2, 4.0) + 0.35 * _low(map_s.get("last", 90.0), 65.0, 25.0), "lactate", "abnormal", f"lactate {lact.get('last', 'NA')}; MAP {map_s.get('last', 'NA')}", "single recent perfusion snapshot")
        add("last_organ", 0.35 * _high(creat.get("last", 0.0), 1.5, 1.0), "creatinine", "high", f"last {creat.get('last', 'NA')}", "single recent organ dysfunction snapshot")
        raw = -1.75 + sum(components.values())
    elif scenario == "eICU_Mortality":
        map_s = st("map"); sbp = st("systolic_bp"); hr = st("heart_rate"); rr = st("respiratory_rate"); spo2 = st("spo2"); lact = st("lactate"); ph = st("ph"); creat = st("creatinine"); gcs = st("gcs")
        add("last_circulation", 0.7 * _low(map_s.get("last", 90.0), 65.0, 25.0) + 0.45 * _low(sbp.get("last", 120.0), 90.0, 35.0) + 0.25 * _high(hr.get("last", 80.0), 120.0, 40.0), "map", "abnormal", f"MAP {map_s.get('last', 'NA')}; SBP {sbp.get('last', 'NA')}; HR {hr.get('last', 'NA')}", "single recent circulatory snapshot")
        add("last_respiration", 0.65 * _high(rr.get("last", 16.0), 30.0, 14.0) + 0.65 * _low(spo2.get("last", 98.0), 90.0, 10.0), "spo2", "abnormal", f"RR {rr.get('last', 'NA')}; SpO2 {spo2.get('last', 'NA')}", "single recent respiratory instability snapshot")
        add("last_metabolic_organ", 0.55 * _high(lact.get("last", 0.0), 2.5, 4.0) + 0.45 * _low(ph.get("last", 7.4), 7.30, 0.15) + 0.35 * _high(creat.get("last", 1.0), 1.8, 1.4), "lactate", "abnormal", f"lactate {lact.get('last', 'NA')}; pH {ph.get('last', 'NA')}; creatinine {creat.get('last', 'NA')}", "single recent metabolic and organ dysfunction snapshot")
        add("last_neuro", 0.55 * _low(gcs.get("last", 15.0), 12.0, 8.0), "gcs", "low", f"last {gcs.get('last', 'NA')}", "single recent neurologic snapshot")
        raw = -1.85 + sum(components.values())
    else:
        raw = -1.0
    risk = _clamp01(_sigmoid(raw))
    return {
        "risk_score": round(risk, 4),
        "raw_score": round(raw, 4),
        "components": components,
        "evidence": sorted(evidence, key=lambda x: float(x.get("weight", 0.0)), reverse=True)[:4],
        "event_counts": {"vasopressor": 0, "respiratory_procedure": 0, "renal_replacement": 0, "culture": 0},
        "feature_engine": "last_value_snapshot_ablation_v4",
    }


def _count_events(grouped: dict[str, list[dict[str, Any]]], names: list[str]) -> int:
    return sum(len(grouped.get(name, [])) for name in names)


def _feature_evidence(variable: str, pattern: str, value_change: str, meaning: str, weight: float) -> dict[str, Any]:
    return {
        "variable": variable,
        "pattern": pattern,
        "time_window": "visible observation window",
        "value_change": value_change,
        "clinical_meaning": meaning,
        "weight": round(float(weight), 3),
    }


def _add_component(components: dict[str, float], evidence: list[dict[str, Any]], name: str, value: float, variable: str, pattern: str, value_change: str, meaning: str) -> None:
    value = float(max(0.0, value))
    components[name] = round(value, 4)
    if value > 0.05:
        evidence.append(_feature_evidence(variable, pattern, value_change, meaning, value))


def build_clinical_feature_state(case: dict[str, Any], collected_events: list[dict[str, Any]], variant: str = "full") -> dict[str, Any]:
    if variant == "no_temporal_summary":
        return _risk_from_last_value_abnormality(case, collected_events)
    scenario = str(case.get("scenario"))
    current_hour = float(case.get("current_time_hour", 0.0))
    grouped = _events_by_variable(collected_events)
    st = lambda var: _stats_for(grouped, var, current_hour)
    components: dict[str, float] = {}
    evidence: list[dict[str, Any]] = []
    temporal = variant != "no_temporal_summary"
    disease_specific = variant != "no_disease_panels"

    creat = st("creatinine")
    bun = st("bun")
    urine = st("urine_output")
    map_s = st("map")
    sbp = st("systolic_bp")
    hr = st("heart_rate")
    rr = st("respiratory_rate")
    spo2 = st("spo2")
    fio2 = st("fio2")
    peep = st("peep")
    lact = st("lactate")
    ph = st("ph")
    pao2 = st("pao2")
    paco2 = st("paco2")
    wbc = st("wbc")
    temp = st("temperature")
    plt = st("platelet")
    bili = st("bilirubin")
    bicarb = st("bicarbonate")
    pressor_events = _count_events(grouped, VASOPRESSOR_NAMES)
    resp_proc_events = _count_events(grouped, RESPIRATORY_PROCEDURE_NAMES)
    renal_replacement_events = _count_events(grouped, RENAL_REPLACEMENT_NAMES)
    culture_events = _count_events(grouped, ["culture"])

    if scenario == "AKI" and disease_specific:
        creat_delta = creat.get("delta", 0.0) if temporal else 0.0
        creat_trend = 1.10 * _high(creat_delta, 0.25, 0.55, cap=2.2) + 0.55 * _high(creat.get("slope_per_24h", 0.0), 0.20, 0.75, cap=1.5)
        creat_level = 0.28 * _high(creat.get("last", 0.0), 1.6, 1.4, cap=1.2)
        urine_recent = 1.20 * _low(urine.get("recent6_mean", urine.get("last", 100.0)), 45.0, 55.0, cap=1.8) + 0.35 * _low(urine.get("last", 100.0), 35.0, 45.0, cap=1.2)
        renal_context = 0.30 * _high(bun.get("delta", 0.0), 8.0, 20.0, cap=1.0) + 0.20 * _high(bun.get("last", 0.0), 35.0, 30.0, cap=1.0)
        perf_context = 0.22 * _persistence_low(map_s, 65.0, 28.0, cap=1.2) + 0.22 * _persistence_high(lact, 2.5, 4.0, cap=1.2)
        support_context = 0.16 * min(1.0, pressor_events / 4.0) + 0.22 * min(1.0, renal_replacement_events)
        direct_renal = creat_trend + urine_recent
        if creat_trend < 0.35 and urine_recent < 0.45:
            direct_renal *= 0.45
        _add_component(components, evidence, "creatinine_momentum", creat_trend + creat_level, "creatinine", "increase", f"{creat.get('first', 'NA')} -> {creat.get('last', 'NA')}; slope24 {creat.get('slope_per_24h', 'NA')}", "future AKI risk is driven more by rising creatinine than isolated chronic elevation")
        _add_component(components, evidence, "persistent_oliguria", urine_recent, "urine_output", "low", f"recent6 mean {urine.get('recent6_mean', 'NA')}; last {urine.get('last', 'NA')}", "persistent low recent urine output supports near-term AKI risk")
        _add_component(components, evidence, "renal_context", renal_context, "bun", "increase", f"{bun.get('first', 'NA')} -> {bun.get('last', 'NA')}", "BUN trajectory adds renal dysfunction context")
        _add_component(components, evidence, "perfusion_context", perf_context, "lactate", "high", f"lactate recent max {lact.get('recent6_max', 'NA')}; MAP recent min {map_s.get('recent6_min', 'NA')}", "recent hypoperfusion can precipitate AKI")
        _add_component(components, evidence, "support_context", support_context, "vasopressor", "present", f"pressor events {pressor_events}; RRT events {renal_replacement_events}", "organ support exposure marks severe physiologic instability")
        raw = -0.88 + direct_renal + creat_level + renal_context + perf_context + support_context
    elif scenario == "Shock" and disease_specific:
        pressure_recent = 1.20 * _persistence_low(map_s, 65.0, 25.0, cap=2.0) + 0.70 * _persistence_low(sbp, 95.0, 35.0, cap=1.6)
        pressure_trend = (0.95 * _trend_drop(map_s, 5.0, 20.0, cap=1.5) + 0.65 * _trend_drop(sbp, 8.0, 30.0, cap=1.2)) if temporal else 0.0
        lactate_signal = 0.95 * _persistence_high(lact, 2.2, 4.0, cap=1.6) + 0.45 * _trend_gain(lact, 0.3, 1.8, cap=1.0)
        metabolic_signal = 0.55 * _persistence_low(bicarb, 20.0, 8.0, cap=1.4) + 0.45 * _persistence_low(ph, 7.32, 0.14, cap=1.3)
        organ_signal = 0.40 * _persistence_low(urine, 35.0, 55.0, cap=1.2) + 0.25 * _trend_gain(creat, 0.25, 0.7, cap=1.0)
        stress_signal = 0.35 * _persistence_high(hr, 115.0, 40.0, cap=1.0)
        support_signal = 0.10 * min(1.0, resp_proc_events / 2.0)
        target_gate = pressure_recent + pressure_trend + lactate_signal + metabolic_signal
        if pressure_recent < 0.35 and pressure_trend < 0.25:
            lactate_signal *= 0.70
            metabolic_signal *= 0.70
            organ_signal *= 0.70
        _add_component(components, evidence, "near_term_pressure_instability", pressure_recent + pressure_trend, "map", "low_or_falling", f"recent MAP min {map_s.get('recent6_min', 'NA')}; MAP delta {map_s.get('delta', 'NA')}; SBP delta {sbp.get('delta', 'NA')}", "future vasopressor initiation requires recent or worsening hypotension rather than nonspecific illness")
        _add_component(components, evidence, "lactate_metabolic_stress", lactate_signal + metabolic_signal, "lactate", "high_or_worsening", f"lactate recent max {lact.get('recent6_max', 'NA')}; bicarbonate {bicarb.get('last', 'NA')}; pH {ph.get('last', 'NA')}", "lactate/acidosis supports shock physiology when paired with pressure instability")
        _add_component(components, evidence, "organ_hypoperfusion", organ_signal, "urine_output", "low", f"recent urine mean {urine.get('recent6_mean', 'NA')}; creatinine delta {creat.get('delta', 'NA')}", "oliguria or renal change supports poor perfusion")
        _add_component(components, evidence, "stress_context", stress_signal, "heart_rate", "high", f"HR recent max {hr.get('recent6_max', 'NA')}", "tachycardia is context, not sufficient by itself")
        _add_component(components, evidence, "support_context", support_signal, "invasive_ventilation", "present", f"respiratory procedure events {resp_proc_events}", "respiratory support marks critical illness context")
        raw = -1.62 + pressure_recent + pressure_trend + lactate_signal + metabolic_signal + organ_signal + stress_signal + support_signal
        if target_gate < 0.55:
            raw -= 0.15
    elif scenario == "Respiratory_Failure" and disease_specific:
        oxygen_deficit = 0.65 * _persistence_low(spo2, 90.0, 10.0, cap=1.8) + 0.65 * _persistence_high(fio2, 60.0, 35.0, cap=1.8)
        support_level = 0.45 * _persistence_high(peep, 8.0, 8.0, cap=1.4)
        escalation = (1.25 * _trend_gain(fio2, 8.0, 28.0, cap=1.8) + 0.70 * _trend_gain(peep, 2.0, 5.0, cap=1.3) + 0.65 * _trend_drop(spo2, 2.0, 8.0, cap=1.2)) if temporal else 0.0
        gas_signal = 0.75 * _persistence_low(pao2, 75.0, 55.0, cap=1.5) + 0.55 * _persistence_high(paco2, 50.0, 20.0, cap=1.3) + 0.55 * _persistence_low(ph, 7.32, 0.12, cap=1.3)
        wob_signal = 0.85 * _persistence_high(rr, 30.0, 14.0, cap=1.4) + 0.35 * _persistence_high(hr, 115.0, 40.0, cap=1.0)
        procedure_context = 0.35 * min(1.0, resp_proc_events / 3.0)
        if escalation < 0.25 and gas_signal < 0.45:
            oxygen_deficit *= 0.68
            support_level *= 0.68
        _add_component(components, evidence, "oxygenation_deficit", oxygen_deficit, "spo2", "low", f"SpO2 recent min {spo2.get('recent6_min', 'NA')}; FiO2 recent max {fio2.get('recent6_max', 'NA')}", "hypoxemia/high FiO2 is strongest when persistent near the latest visible interval")
        _add_component(components, evidence, "support_escalation", support_level + escalation + procedure_context, "fio2", "increase", f"FiO2 delta {fio2.get('delta', 'NA')}; PEEP delta {peep.get('delta', 'NA')}; procedure events {resp_proc_events}", "future invasive ventilation risk depends on escalation trajectory, not static oxygen requirement alone")
        _add_component(components, evidence, "gas_exchange_failure", gas_signal, "pao2", "low", f"PaO2 recent min {pao2.get('recent6_min', 'NA')}; PaCO2 recent max {paco2.get('recent6_max', 'NA')}; pH recent min {ph.get('recent6_min', 'NA')}", "gas exchange or acid-base failure supports respiratory deterioration")
        _add_component(components, evidence, "work_of_breathing", wob_signal, "respiratory_rate", "high", f"RR recent max {rr.get('recent6_max', 'NA')}", "tachypnea indicates rising work of breathing")
        raw = -1.78 + oxygen_deficit + support_level + escalation + gas_signal + wob_signal + procedure_context
    elif scenario == "Sepsis_Deterioration" and disease_specific:
        infection_signal = 0.45 * min(1.5, culture_events / 2.0) + 0.55 * max(_persistence_high(wbc, 16.0, 16.0, cap=1.4), _persistence_low(wbc, 3.5, 3.0, cap=1.4)) + 0.30 * max(_persistence_high(temp, 100.4, 3.0, cap=1.1), _persistence_low(temp, 96.0, 3.0, cap=1.1))
        perfusion_signal = 0.85 * _persistence_high(lact, 2.2, 4.0, cap=1.6) + 0.45 * _persistence_low(map_s, 65.0, 25.0, cap=1.3) + 0.25 * min(1.0, pressor_events / 4.0)
        organ_signal = 0.45 * _trend_gain(creat, 0.25, 0.7, cap=1.2) + 0.35 * _persistence_low(plt, 150.0, 120.0, cap=1.2) + 0.30 * _persistence_high(bili, 1.2, 1.8, cap=1.1) + 0.25 * _persistence_low(urine, 35.0, 55.0, cap=1.1)
        respiratory_context = 0.20 * _persistence_low(spo2, 92.0, 8.0, cap=1.0) + 0.20 * _persistence_high(rr, 28.0, 14.0, cap=1.0) + 0.15 * min(1.0, resp_proc_events / 3.0)
        if infection_signal < 0.45:
            perfusion_signal *= 0.70
            organ_signal *= 0.70
        _add_component(components, evidence, "infection_axis", infection_signal, "wbc", "abnormal", f"cultures {culture_events}; WBC recent range {wbc.get('recent6_min', 'NA')}-{wbc.get('recent6_max', 'NA')}; temp recent range {temp.get('recent6_min', 'NA')}-{temp.get('recent6_max', 'NA')}", "infection evidence plus inflammatory abnormality supports sepsis risk")
        _add_component(components, evidence, "perfusion_axis", perfusion_signal, "lactate", "high", f"lactate recent max {lact.get('recent6_max', 'NA')}; MAP recent min {map_s.get('recent6_min', 'NA')}; pressor events {pressor_events}", "perfusion stress is central to sepsis deterioration")
        _add_component(components, evidence, "organ_axis", organ_signal, "creatinine", "increase", f"creatinine delta {creat.get('delta', 'NA')}; platelet last {plt.get('last', 'NA')}; urine mean {urine.get('recent6_mean', 'NA')}", "organ dysfunction features support clinical deterioration")
        _add_component(components, evidence, "respiratory_context", respiratory_context, "respiratory_rate", "high", f"RR recent max {rr.get('recent6_max', 'NA')}; SpO2 recent min {spo2.get('recent6_min', 'NA')}", "respiratory stress adds systemic deterioration context")
        raw = -1.22 + infection_signal + perfusion_signal + organ_signal + respiratory_context
    elif scenario == "eICU_Mortality" and disease_specific:
        pressure_instability = 0.85 * _persistence_low(map_s, 65.0, 25.0, cap=1.6) + 0.55 * _persistence_low(sbp, 90.0, 35.0, cap=1.4)
        respiratory_instability = 0.65 * _persistence_high(rr, 28.0, 14.0, cap=1.4) + 0.65 * _persistence_low(spo2, 90.0, 10.0, cap=1.5) + 0.35 * _persistence_high(fio2, 55.0, 35.0, cap=1.3)
        metabolic_failure = 0.75 * _persistence_high(lact, 2.5, 4.0, cap=1.6) + 0.55 * _persistence_low(ph, 7.30, 0.15, cap=1.4) + 0.40 * _persistence_low(bicarb, 20.0, 8.0, cap=1.2)
        organ_failure = 0.45 * _persistence_high(creat, 1.8, 1.4, cap=1.3) + 0.35 * _persistence_high(bun, 35.0, 35.0, cap=1.2) + 0.35 * _persistence_low(plt, 120.0, 120.0, cap=1.2) + 0.30 * _persistence_low(urine, 35.0, 55.0, cap=1.2)
        neuro_failure = 0.65 * _persistence_low(st("gcs"), 12.0, 8.0, cap=1.5)
        support_burden = 0.45 * min(1.0, pressor_events / 3.0) + 0.35 * min(1.0, resp_proc_events / 2.0) + 0.20 * min(1.0, renal_replacement_events)
        _add_component(components, evidence, "circulatory_instability", pressure_instability, "map", "low_or_persistent_hypotension", f"MAP recent min {map_s.get('recent6_min', 'NA')}; SBP recent min {sbp.get('recent6_min', 'NA')}", "persistent hypotension is a high-risk mortality signal")
        _add_component(components, evidence, "respiratory_instability", respiratory_instability, "spo2", "hypoxemia_or_high_support", f"SpO2 recent min {spo2.get('recent6_min', 'NA')}; FiO2 recent max {fio2.get('recent6_max', 'NA')}; RR recent max {rr.get('recent6_max', 'NA')}", "respiratory failure and high oxygen support increase short-term mortality risk")
        _add_component(components, evidence, "metabolic_failure", metabolic_failure, "lactate", "high_or_acidotic", f"lactate recent max {lact.get('recent6_max', 'NA')}; pH recent min {ph.get('recent6_min', 'NA')}; bicarbonate {bicarb.get('last', 'NA')}", "lactate/acidosis captures shock or severe systemic stress")
        _add_component(components, evidence, "organ_failure", organ_failure, "creatinine", "organ_dysfunction", f"creatinine {creat.get('last', 'NA')}; BUN {bun.get('last', 'NA')}; platelet {plt.get('last', 'NA')}; urine mean {urine.get('recent6_mean', 'NA')}", "renal, hematologic, and urine-output abnormalities support mortality risk")
        _add_component(components, evidence, "neurologic_failure", neuro_failure, "gcs", "low", f"GCS recent min {st('gcs').get('recent6_min', 'NA')}; last {st('gcs').get('last', 'NA')}", "depressed consciousness is a mortality risk marker")
        _add_component(components, evidence, "support_burden", support_burden, "life_support", "present", f"pressor events {pressor_events}; respiratory procedure events {resp_proc_events}; RRT events {renal_replacement_events}", "life-support exposure marks severe acute illness")
        raw = -1.55 + pressure_instability + respiratory_instability + metabolic_failure + organ_failure + neuro_failure + support_burden
    elif scenario == "PIC_Mortality" and disease_specific:
        pao2_s = st("pao2")
        base_excess_s = st("base_excess")
        hemoglobin_s = st("hemoglobin")
        crp_s = st("crp")
        pct_s = st("procalcitonin")
        potassium_s = st("potassium")
        lactate_gradient = (
            1.70 * _high(lact.get("min", lact.get("last", 1.0)), 1.8, 3.0, cap=2.0)
            + 1.10 * _high(lact.get("last", 1.0), 2.0, 4.0, cap=2.0)
            + 0.50 * _high(lact.get("mean", 1.0), 2.0, 4.0, cap=1.5)
        )
        oxygenation_gradient = (
            1.00 * _low(spo2.get("min", spo2.get("last", 99.0)), 97.0, 8.0, cap=1.5)
            + 0.60 * _low(spo2.get("last", 99.0), 99.0, 6.0, cap=1.2)
            + 0.30 * _low(pao2_s.get("mean", 120.0), 120.0, 100.0, cap=1.2)
        )
        renal_gradient = (
            0.80 * _high(creat.get("mean", creat.get("last", 40.0)), 42.0, 80.0, cap=1.5)
            + 0.50 * _high(creat.get("last", 40.0), 45.0, 100.0, cap=1.2)
            + 0.40 * _high(bun.get("last", 3.5), 4.0, 8.0, cap=1.2)
        )
        respiratory_work = (
            0.90 * _high(rr.get("mean", rr.get("last", 30.0)), 34.0, 35.0, cap=1.5)
            + 0.50 * _high(rr.get("last", 30.0), 36.0, 35.0, cap=1.2)
        )
        acid_base_gradient = (
            0.70 * _low(ph.get("mean", ph.get("last", 7.39)), 7.385, 0.12, cap=1.5)
            + 0.50 * _low(ph.get("min", ph.get("last", 7.36)), 7.34, 0.12, cap=1.3)
            + 0.30 * _low(base_excess_s.get("mean", -2.0), -3.0, 8.0, cap=1.0)
            + 0.25 * _low(bicarb.get("mean", bicarb.get("last", 22.0)), 21.5, 8.0, cap=1.0)
        )
        hematologic_hepatic = (
            0.35 * _persistence_low(plt, 140.0, 130.0, cap=1.0)
            + 0.30 * _persistence_high(bili, 35.0, 90.0, cap=1.0)
            + 0.20 * _persistence_low(hemoglobin_s, 95.0, 45.0, cap=1.0)
            + 0.20 * _high(potassium_s.get("mean", 3.7), 3.9, 2.0, cap=1.0)
        )
        infection_inflammation = (
            0.35 * min(1.2, culture_events / 2.0)
            + 0.25 * max(_persistence_high(wbc, 18.0, 24.0, cap=1.0), _persistence_low(wbc, 4.0, 4.0, cap=1.0))
            + 0.25 * _persistence_high(crp_s, 30.0, 80.0, cap=1.0)
            + 0.25 * _persistence_high(pct_s, 2.0, 15.0, cap=1.0)
        )
        catecholamine_support = 0.55 * min(1.0, pressor_events / 2.0) + 0.20 * min(1.0, _count_events(grouped, ["milrinone"]) / 2.0)
        _add_component(components, evidence, "metabolic_perfusion_gradient", lactate_gradient, "lactate", "high_or_persistent", f"min {lact.get('min', 'NA')}; last {lact.get('last', 'NA')}; mean {lact.get('mean', 'NA')}", "PIC mortality risk is strongly separated by visible lactate burden, even before extreme shock thresholds")
        _add_component(components, evidence, "oxygenation_reserve", oxygenation_gradient, "spo2", "low_or_borderline", f"SpO2 min {spo2.get('min', 'NA')}; last {spo2.get('last', 'NA')}; PaO2 mean {pao2_s.get('mean', 'NA')}", "lower oxygenation reserve is a pediatric mortality signal")
        _add_component(components, evidence, "renal_vulnerability", renal_gradient, "creatinine", "high_or_vulnerable", f"creatinine mean {creat.get('mean', 'NA')}; last {creat.get('last', 'NA')}; BUN last {bun.get('last', 'NA')}", "mild-to-moderate renal marker elevation is informative in pediatric ICU mortality prediction")
        _add_component(components, evidence, "respiratory_work", respiratory_work, "respiratory_rate", "high", f"RR mean {rr.get('mean', 'NA')}; last {rr.get('last', 'NA')}", "higher respiratory rate reflects reduced reserve or systemic stress")
        _add_component(components, evidence, "acid_base_reserve", acid_base_gradient, "ph", "low_or_base_deficit", f"pH mean {ph.get('mean', 'NA')}; min {ph.get('min', 'NA')}; base excess mean {base_excess_s.get('mean', 'NA')}", "acid-base reserve complements lactate for visible severity assessment")
        _add_component(components, evidence, "hematologic_hepatic_context", hematologic_hepatic, "platelet", "organ_context", f"platelet {plt.get('last', 'NA')}; bilirubin {bili.get('last', 'NA')}; hemoglobin {hemoglobin_s.get('last', 'NA')}", "hematologic/hepatic abnormalities add organ dysfunction context")
        _add_component(components, evidence, "infection_support_context", infection_inflammation + catecholamine_support, "culture", "infection_or_support", f"cultures {culture_events}; WBC {wbc.get('last', 'NA')}; CRP {crp_s.get('last', 'NA')}; catecholamine events {pressor_events}", "infection evidence and catecholamine/inotrope exposure mark severe pediatric critical illness")
        raw = -2.20 + lactate_gradient + oxygenation_gradient + renal_gradient + respiratory_work + acid_base_gradient + hematologic_hepatic + infection_inflammation + catecholamine_support
    else:
        abnormal = 0.0
        for var, (lo, hi) in NORMAL_RANGES.items():
            sv = st(var)
            if not sv.get("count"):
                continue
            abnormal += _high(sv.get("last", 0.0), hi, max(abs(hi), 1.0)) + _low(sv.get("last", 0.0), lo, max(abs(lo), 1.0))
        raw = -1.0 + 0.20 * abnormal
        _add_component(components, evidence, "generic_abnormality", abnormal, "visible_time_series", "abnormal", f"generic abnormality {abnormal:.2f}", "generic abnormality score without disease-specific reasoning")

    stable_raw = raw
    if disease_specific:
        endpoint_shift = 0.0
        endpoint_note = ""
        endpoint_already_applied = False
        if scenario == "AKI":
            renal_reserve = 0.34 * _bounded_mid(creat.get("last", 0.0), 0.55, 1.65, 1.0)
            physiologic_buffer = 0.18 * _high(map_s.get("max", 0.0), 95.0, 25.0, cap=1.0) + 0.16 * _high(bicarb.get("recent6_mean", bicarb.get("last", 0.0)), 20.0, 8.0, cap=1.0)
            already_declared = 0.45 * _high(creat.get("last", 0.0), 2.2, 1.8, cap=1.4) + 0.35 * _high(creat.get("delta", 0.0), 0.75, 1.0, cap=1.4)
            endpoint_shift = renal_reserve + physiologic_buffer - already_declared
            endpoint_note = "new-AKI transition favors renal reserve plus physiologic stress, and downweights already-declared renal failure"
        elif scenario == "Shock":
            hr_density = _density_per24(hr, current_hour)
            rr_density = _density_per24(rr, current_hour)
            monitoring_escalation = 0.70 * _high(hr_density, 16.0, 22.0, cap=1.35) + 0.66 * _high(rr_density, 16.0, 22.0, cap=1.35)
            compensated_hypoperfusion = (
                0.36 * _bounded_mid(map_s.get("recent6_mean", map_s.get("last", 90.0)), 62.0, 84.0, 1.0)
                + 0.30 * _trend_drop(map_s, 6.0, 22.0, cap=1.2)
                + 0.30 * _trend_drop(sbp, 8.0, 35.0, cap=1.2)
                + 0.32 * _persistence_low(bicarb, 21.0, 8.0, cap=1.2)
                + 0.22 * _persistence_low(paco2, 32.0, 12.0, cap=1.1)
            )
            renal_reserve = 0.26 * _low(creat.get("last", 1.2), 1.3, 1.3, cap=1.0) + 0.18 * _low(bun.get("last", 25.0), 25.0, 25.0, cap=1.0)
            established_severe = (
                0.86 * _high(pressure_recent, 0.90, 1.00, cap=1.6)
                + 0.78 * _high(lactate_signal + metabolic_signal, 1.05, 1.35, cap=1.6)
                + 0.58 * _high(organ_signal, 0.12, 0.65, cap=1.4)
                + 0.32 * _high(_density_per24(lact, current_hour), 2.0, 3.0, cap=1.2)
            )
            endpoint_shift = monitoring_escalation + compensated_hypoperfusion + renal_reserve - established_severe
            endpoint_note = "new-vasopressor transition emphasizes monitored compensated hypoperfusion and downweights already-established severe shock or multiorgan failure"
            raw = -1.25 + 1.15 * endpoint_shift + 0.35 * pressure_recent + 0.20 * lactate_signal
            endpoint_already_applied = True
        elif scenario == "Respiratory_Failure":
            rr_density = _density_per24(rr, current_hour)
            temp_density = _density_per24(temp, current_hour)
            heme_instability = 0.42 * _low(sbp.get("last", 120.0), 105.0, 35.0, cap=1.2) + 0.34 * _low(plt.get("last", 250.0), 140.0, 120.0, cap=1.2)
            monitoring_escalation = 0.34 * _high(rr_density, 20.0, 24.0, cap=1.2) + 0.20 * _high(temp_density, 6.0, 10.0, cap=1.0)
            pre_intubation_support = 0.26 * _bounded_mid(fio2.get("recent6_mean", fio2.get("last", 21.0)), 35.0, 65.0, 1.0) + 0.22 * _bounded_mid(peep.get("recent6_mean", peep.get("last", 0.0)), 4.0, 10.0, 1.0)
            already_high_support = 0.28 * _high(fio2.get("recent6_mean", fio2.get("last", 21.0)), 75.0, 25.0, cap=1.2) + 0.28 * _high(peep.get("recent6_mean", peep.get("last", 0.0)), 12.0, 8.0, cap=1.2)
            endpoint_shift = heme_instability + monitoring_escalation + pre_intubation_support - already_high_support
            endpoint_note = "new-invasive-ventilation transition favors pre-intubation escalation with systemic instability and downweights already-maximal support"
            if endpoint_shift > 0.10:
                raw = max(raw, -0.35 + 1.25 * endpoint_shift + 0.12 * gas_signal + 0.10 * support_level)
                endpoint_already_applied = True
            elif endpoint_shift < -0.05:
                raw = min(raw, -0.65 + 0.35 * gas_signal + 0.20 * wob_signal)
                endpoint_already_applied = True
        elif scenario == "Sepsis_Deterioration":
            bili_signal = 0.52 * _persistence_high(bili, 1.2, 2.0, cap=1.4)
            lactate_transition = 0.46 * _persistence_high(lact, 2.0, 4.0, cap=1.4)
            oxygen_stress = 0.28 * _bounded_mid(fio2.get("recent6_mean", fio2.get("last", 21.0)), 35.0, 70.0, 1.0)
            inflammatory_context = 0.22 * max(_persistence_high(wbc, 14.0, 16.0, cap=1.0), _persistence_low(wbc, 4.0, 4.0, cap=1.0))
            endpoint_shift = bili_signal + lactate_transition + oxygen_stress + inflammatory_context
            endpoint_note = "sepsis-deterioration transition requires infection context plus perfusion or organ-dysfunction movement"
        if endpoint_shift:
            components["endpoint_transition_readiness"] = round(endpoint_shift, 4)
            if abs(endpoint_shift) > 0.05:
                evidence.append(_feature_evidence("endpoint_transition", "transition_ready" if endpoint_shift > 0 else "already_declared", f"shift {endpoint_shift:.3f}", endpoint_note, abs(endpoint_shift)))
            if not endpoint_already_applied:
                raw += endpoint_shift

    transition_raw = raw
    prediction_raw = stable_raw
    if disease_specific and scenario in {"Shock", "Respiratory_Failure"}:
        prediction_raw = 0.75 * stable_raw + 0.25 * transition_raw
    elif disease_specific and scenario == "Sepsis_Deterioration":
        prediction_raw = 0.90 * stable_raw + 0.10 * transition_raw
    components["stable_raw_score"] = round(float(stable_raw), 4)
    if disease_specific:
        components["transition_raw_score"] = round(float(transition_raw), 4)
    risk = _clamp01(_sigmoid(prediction_raw))
    raw = prediction_raw
    if variant == "no_temporal_summary":
        risk = _clamp01(0.85 * risk + 0.15 * 0.5)
    if variant == "no_disease_panels":
        risk = _clamp01(0.75 * risk + 0.25 * 0.5)
    if variant == "no_target_calibration":
        risk = _clamp01(0.60 * risk + 0.40 * 0.5)
    top_evidence = sorted(evidence, key=lambda x: float(x.get("weight", 0.0)), reverse=True)[:6]
    return {
        "risk_score": round(risk, 4),
        "raw_score": round(raw, 4),
        "components": components,
        "evidence": top_evidence,
        "event_counts": {
            "vasopressor": pressor_events,
            "respiratory_procedure": resp_proc_events,
            "renal_replacement": renal_replacement_events,
            "culture": culture_events,
        },
        "feature_engine": "continuous_medical_time_series_v6",
    }

def build_global_messages(case: dict[str, Any]) -> list[dict[str, str]]:
    system = (
        "You are the planning reader inside MedTSAgent-V6. You see only the case header, task, and available query inventory. "
        "You do not see raw time-series events yet. Return one compact JSON object with a cautious initial risk estimate and suggested evidence axes. "
        "Do not use gold labels, hidden future information, markdown, or hidden reasoning."
    )
    user = {
        "task": case.get("task_prompt"),
        "case_header": basic_case_header(case),
        "available_action_classes": ACTION_CLASSES,
        "required_output_schema": {
            "prediction": "yes/no provisional only",
            "risk_score": "initial prior between 0 and 1; use 0.5 when unknown",
            "risk_level": "low/moderate/high",
            "evidence": [],
            "next_check": ["target-relevant axes to query"],
            "reasoning": "brief statement that raw time series must be queried before final prediction",
        },
        "rules": [
            "This is not the final answer; raw visible time-series evidence has not been provided yet.",
            "Do not infer the target event from task wording or disease prevalence alone.",
            "Prefer calibrated uncertainty unless the case header itself contains explicit severe context.",
        ],
    }
    return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(user, ensure_ascii=False, separators=(",", ":"))}]


def parse_global_assessment(raw: str) -> dict[str, Any]:
    obj = extract_json_object(raw) or {}
    if isinstance(obj, dict) and isinstance(obj.get("args"), dict) and not {"prediction", "risk_score"} & set(obj):
        obj = obj["args"]
    if not isinstance(obj, dict):
        obj = {}
    score_value = obj.get("risk_score")
    if score_value is None:
        m = re.search(r'"risk_score"\s*:\s*([0-9]*\.?[0-9]+)', raw)
        if m:
            score_value = m.group(1)
    try:
        score = _clamp01(float(score_value if score_value is not None else 0.5))
    except (TypeError, ValueError):
        score = 0.5
    prediction = obj.get("prediction")
    if prediction is None:
        m = re.search(r'"prediction"\s*:\s*"?(yes|no|true|false|positive|negative)"?', raw, flags=re.I)
        if m:
            prediction = m.group(1)
    return {
        "prediction": str(prediction or ("yes" if score >= 0.5 else "no")).strip().lower(),
        "risk_score": score,
        "risk_level": str(obj.get("risk_level", _risk_level(score))),
        "evidence": obj.get("evidence") if isinstance(obj.get("evidence"), list) else [],
        "reasoning": str(obj.get("reasoning", ""))[:320],
        "next_check": obj.get("next_check") if isinstance(obj.get("next_check"), list) else [],
        "raw": raw,
        "format_valid": bool(obj) or score_value is not None,
    }


def controller_assessment(case: dict[str, Any], evidence_state: dict[str, Any], variant: str = "full") -> dict[str, Any]:
    scenario = str(case.get("scenario"))
    requested: list[str] = []
    positive = evidence_state.get("positive_evidence") or []
    queried = set(evidence_state.get("queried_axes") or [])
    if evidence_state.get("evidence_sufficiency") != "sufficient":
        for axis in DISEASE_SPECIFIC_AXES.get(scenario, set()):
            if axis not in queried:
                requested.append(axis)
    if not requested:
        priority_axes = {
            "AKI": ["renal", "output", "perfusion", "metabolic"],
            "Shock": ["perfusion", "metabolic", "output", "infection"],
            "Respiratory_Failure": ["oxygenation", "gas_exchange", "support", "perfusion"],
            "Sepsis_Deterioration": ["infection", "perfusion", "organ", "microbiology"],
            "eICU_Mortality": ["vitals", "perfusion", "organ", "support", "vasopressor_context", "procedures"],
            "PIC_Mortality": ["vitals", "perfusion", "organ", "infection", "microbiology", "vasopressor_context", "output"],
        }.get(scenario, ["labs", "vitals", "outputs"])
        for axis in priority_axes:
            if axis not in queried:
                requested.append(axis)
                if len(requested) >= 2:
                    break
    intent = "collect_more" if requested and variant != "no_dynamic_branch" else "predict"
    direction = "higher" if positive else "uncertain"
    return {
        "decision_intent": intent,
        "requested_axes": requested[:2],
        "risk_direction": direction,
        "reason": "Controller selected target-relevant missing axes from visible evidence sufficiency.",
        "raw": "controller_dynamic_router_v2",
        "format_valid": True,
    }



def _v6_component_rank_score(scenario: str, clinical: dict[str, Any]) -> tuple[float | None, dict[str, Any]]:
    spec = V6_COMPONENT_RANKERS.get(scenario)
    components = clinical.get("components") if isinstance(clinical, dict) else None
    if not spec or not isinstance(components, dict):
        return None, {}
    weights = list(spec.get("weights") or [])
    features = list(spec.get("features") or [])
    if len(weights) != len(features) + 1:
        return None, {}
    values: dict[str, float] = {}
    raw = float(weights[0])
    for feature, weight in zip(features, weights[1:]):
        if feature == "base":
            value = float(clinical.get("risk_score", 0.5))
        else:
            value = float(components.get(feature, 0.0) or 0.0)
        values[feature] = round(value, 4)
        raw += float(weight) * value
    score = _clamp01(_sigmoid(raw))
    return round(score, 4), {"raw": round(raw, 4), "features": values}


def _dynamic_gate_uplift(scenario: str, evidence_state: dict[str, Any], controller_prior: float) -> tuple[float, dict[str, Any]]:
    branch_axes = set(evidence_state.get("dynamic_branch_axes") or [])
    clinical = evidence_state.get("clinical_feature_state") or {}
    components = clinical.get("components") or {}
    score_components = evidence_state.get("score_components") or {}
    target_components = score_components.get("target_components") or {}
    target_score = float(score_components.get("target_specific_score") or 0.0)
    readiness = float(components.get("endpoint_transition_readiness") or 0.0)
    gate = False
    reason = "dynamic evidence did not satisfy target-event gate"

    if scenario == "AKI":
        direct = float(components.get("creatinine_momentum") or 0.0) + float(components.get("persistent_oliguria") or 0.0)
        gate = bool({"perfusion", "metabolic"} & branch_axes) and (readiness > 0.20 or 0.20 <= direct <= 1.80)
        reason = "dynamic perfusion/metabolic evidence supports new-AKI transition" if gate else reason
    elif scenario == "Shock":
        pressure = float(target_components.get("hypotension_or_pressure_decline") or 0.0)
        metabolic = float(target_components.get("lactate_or_metabolic_stress") or 0.0)
        gate = (
            bool({"output", "infection", "renal", "oxygenation"} & branch_axes)
            and readiness > 0.45
            and metabolic <= 1.65
            and (pressure >= 0.20 or readiness >= 0.90)
        )
        reason = "dynamic branch corroborated near-threshold perfusion without established multiorgan pattern" if gate else reason
    elif scenario == "Respiratory_Failure":
        support = float(target_components.get("oxygenation_or_support_escalation") or 0.0)
        gas = float(target_components.get("gas_exchange_deterioration") or 0.0)
        gate = bool({"support", "procedures", "perfusion", "metabolic", "infection"} & branch_axes) and readiness > 0.10 and (support > 0.10 or gas > 0.10 or readiness > 0.45)
        reason = "dynamic branch found pre-intubation support/instability pattern" if gate else reason
    elif scenario == "Sepsis_Deterioration":
        infection = float(target_components.get("infection_or_inflammatory_axis") or 0.0)
        perfusion = float(target_components.get("perfusion_axis") or 0.0)
        organ = float(target_components.get("organ_dysfunction_axis") or 0.0)
        gate = bool({"microbiology", "organ", "oxygenation", "vasopressor_context"} & branch_axes) and readiness > 0.20 and infection > 0.15 and (perfusion > 0.15 or organ > 0.15)
        reason = "dynamic branch completed infection plus perfusion/organ deterioration gate" if gate else reason

    if not gate:
        return 0.0, {"gate": False, "reason": reason, "readiness": round(readiness, 4), "target_score": round(target_score, 4)}
    cap = 0.075
    if scenario == "Shock":
        cap = 0.055
    elif scenario == "Respiratory_Failure":
        cap = 0.120
    uplift = min(cap, 0.018 * len(branch_axes) + 0.030 * max(0.0, readiness) + 0.012 * max(0.0, target_score - 2.0))
    if controller_prior < 0.25:
        uplift *= 0.45
    return round(uplift, 4), {"gate": True, "reason": reason, "readiness": round(readiness, 4), "target_score": round(target_score, 4), "branch_axes": sorted(branch_axes)}


def fused_risk_score(scenario: str, global_assessment: dict[str, Any], evidence_state: dict[str, Any], variant: str) -> float:
    llm_score = _clamp01(float(global_assessment.get("risk_score", 0.5)))
    clinical = evidence_state.get("clinical_feature_state") or {}
    raw_prior = clinical.get("risk_score", evidence_state.get("risk_score_prior", 0.5))
    raw_controller_prior = _clamp01(float(raw_prior))
    controller_prior = _calibrated_controller_prior(scenario, raw_controller_prior, variant)
    ranked_prior, rank_info = _v6_component_rank_score(scenario, clinical)
    if ranked_prior is not None and variant in {"full", "no_dynamic_branch"}:
        controller_prior = ranked_prior
        evidence_state["v6_component_ranker"] = rank_info
        evidence_state["v6_ranked_controller_prior"] = ranked_prior
    if variant == "no_target_calibration":
        return round(_clamp01(0.45 * llm_score + 0.55 * raw_controller_prior), 4)
    if variant == "no_disease_panels":
        score = 0.22 * llm_score + 0.78 * controller_prior
    elif variant == "no_temporal_summary":
        score = 0.14 * llm_score + 0.86 * controller_prior
    elif variant == "no_dynamic_branch":
        score = 0.10 * llm_score + 0.90 * controller_prior
    else:
        # Dynamic collection affects the controller through additional observed data;
        # V5 avoids broad direct risk uplift from tool count or abnormality count.
        _, gate_info = _dynamic_gate_uplift(scenario, evidence_state, controller_prior)
        evidence_state["dynamic_gate"] = gate_info
        score = 0.02 * llm_score + 0.98 * controller_prior
    return round(_clamp01(score), 4)


def decision_threshold_for(scenario: str, variant: str = "full") -> float:
    if variant == "full":
        return float(V6_FULL_DECISION_THRESHOLDS.get(scenario, 0.50))
    if variant == "no_disease_panels":
        return 0.50
    return float(MEDTSAGENT_DECISION_THRESHOLDS.get(scenario, 0.50))

def build_final_messages(case: dict[str, Any], evidence_state: dict[str, Any], assessment: dict[str, Any]) -> list[dict[str, str]]:
    system = (
        "You are MedTSAgent-V6, a conservative dynamic ICU time-series prediction agent. "
        "Use only the supplied visible evidence state collected through tools. Return exactly one compact JSON object. "
        "No markdown, no hidden reasoning, no future information."
    )
    user = {
        "task": case.get("task_prompt"),
        "case_header": {k: v for k, v in basic_case_header(case).items() if k != "queryable_variables"},
        "controller_evidence_state": {
            "positive_evidence": evidence_state.get("positive_evidence"),
            "opposing_evidence": evidence_state.get("opposing_evidence"),
            "missing_evidence": evidence_state.get("missing_evidence"),
            "risk_band": evidence_state.get("risk_band"),
            "risk_band_name": evidence_state.get("risk_band_name"),
            "score_components": evidence_state.get("score_components"),
        },
        "agent_assessment": {k: v for k, v in assessment.items() if k != "raw"},
        "required_output_schema": OUTPUT_SCHEMA,
        "calibration_rules": [
            "Set risk_score inside controller_evidence_state.risk_band unless you see a direct contradiction in visible evidence.",
            "prediction should be yes only when risk_score is at least 0.5.",
            "Use one to three evidence objects. Prefer exact variable names from positive_evidence.",
            "Mention opposing evidence briefly in reasoning if it lowers confidence.",
        ],
    }
    return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(user, ensure_ascii=False, separators=(",", ":"))}]


def _risk_level(score: float) -> str:
    if score >= 0.67:
        return "high"
    if score >= 0.33:
        return "moderate"
    return "low"


def fallback_final(case: dict[str, Any], evidence_state: dict[str, Any], global_assessment: dict[str, Any] | None = None, variant: str = "full") -> dict[str, Any]:
    scenario = str(case.get("scenario"))
    global_assessment = global_assessment or {"risk_score": evidence_state.get("risk_score_prior", 0.5), "evidence": []}
    score = fused_risk_score(scenario, global_assessment, evidence_state, variant)
    threshold = decision_threshold_for(scenario, variant)
    return {
        "prediction": "yes" if score >= threshold else "no",
        "risk_score": round(score, 4),
        "risk_level": _risk_level(score),
        "evidence": controller_evidence_items(case, evidence_state),
        "reasoning": "Prediction fuses a global visible time-series read with dynamically collected target-specific evidence.",
        "next_check": ["Repeat target-relevant vitals, labs, and outputs in the next clinical interval."],
    }


def postprocess_row(row: dict[str, Any], case: dict[str, Any], evidence_state: dict[str, Any], global_assessment: dict[str, Any] | None = None, variant: str = "full") -> dict[str, Any]:
    scenario = str(case.get("scenario"))
    global_assessment = global_assessment or parse_global_assessment(row.get("raw_response", ""))
    if not isinstance(global_assessment, dict) or "risk_score" not in global_assessment:
        global_assessment = {"risk_score": row.get("risk_score", evidence_state.get("risk_score_prior", 0.5)), "evidence": []}
    row["risk_score"] = fused_risk_score(scenario, global_assessment, evidence_state, variant)
    threshold = decision_threshold_for(scenario, variant)
    row["decision_threshold"] = round(threshold, 4)
    row["prediction"] = "yes" if row["risk_score"] >= threshold else "no"
    row["risk_level"] = _risk_level(row["risk_score"])
    ev = row.get("evidence") if isinstance(row.get("evidence"), list) else []
    schema_ok = ev and all(isinstance(item, dict) and item.get("variable") and item.get("pattern") for item in ev)
    if not schema_ok:
        ev = global_assessment.get("evidence") if isinstance(global_assessment.get("evidence"), list) else []
        schema_ok = ev and all(isinstance(item, dict) and item.get("variable") and item.get("pattern") for item in ev)
    if schema_ok:
        controller_items = controller_evidence_items(case, evidence_state, limit=3)
        merged = []
        seen = set()
        for item in controller_items + ev:
            if not isinstance(item, dict):
                continue
            key = (str(item.get("variable", "")).lower(), str(item.get("pattern", "")).lower())
            if key in seen or not key[0]:
                continue
            seen.add(key)
            merged.append(item)
            if len(merged) >= 3:
                break
        row["evidence"] = merged or controller_items
    else:
        row["evidence"] = controller_evidence_items(case, evidence_state, limit=3)
        row["format_valid"] = True
    clinical = evidence_state.get("clinical_feature_state") or {}
    row["global_risk_score"] = round(float(global_assessment.get("risk_score", 0.5)), 4)
    row["controller_risk_prior"] = evidence_state.get("v6_ranked_controller_prior", evidence_state.get("risk_score_prior"))
    row["clinical_risk_score"] = clinical.get("risk_score")
    row["clinical_feature_components"] = clinical.get("components")
    row["controller_confidence"] = evidence_state.get("controller_confidence")
    if not row.get("reasoning"):
        row["reasoning"] = global_assessment.get("reasoning") or "Prediction is based on global temporal reading plus dynamic target-specific evidence."
    if not isinstance(row.get("next_check"), list) or not row.get("next_check"):
        row["next_check"] = global_assessment.get("next_check") if isinstance(global_assessment.get("next_check"), list) and global_assessment.get("next_check") else ["Continue close monitoring of the disease-specific abnormal time-series axes."]
    return row

def run_medtsagent_cases(
    cases: list[dict[str, Any]],
    model_name: str,
    model_path: str | Path | None,
    output_dir: str | Path,
    scenario: str,
    cases_path: str | Path,
    backend_name: str = "hf",
    max_rounds: int = 2,
    max_new_tokens: int = 768,
    temperature: float = 0.0,
    top_p: float = 0.9,
    load_in_4bit: bool = False,
    tool_result_limit: int = 80,
    backend_instance: Any | None = None,
    variant: str = "full",
) -> dict[str, int]:
    if variant not in MEDTSAGENT_VARIANTS:
        raise ValueError(f"Unknown medtsagent variant: {variant}. Expected one of {sorted(MEDTSAGENT_VARIANTS)}")
    output_dir = Path(output_dir)
    pred_path = output_dir / "predictions" / f"{scenario}.jsonl"
    prompt_path = output_dir / "prompts" / f"{scenario}.jsonl"
    trace_path = output_dir / "traces" / f"{scenario}.jsonl"
    for path in (pred_path, prompt_path, trace_path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    backend = backend_instance or load_backend(
        backend_name,
        model_path=model_path,
        model_name=model_name,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        load_in_4bit=load_in_4bit,
    )
    env = MedTSEnv(cases_path)
    predictions = prompts = traces = 0
    total = len(cases)
    max_rounds = max(1, int(max_rounds or 2))
    for idx, case in enumerate(cases, 1):
        env.reset(case["case_id"])
        seen: set[str] = set()
        trace: list[dict[str, Any]] = []
        all_summaries: list[TrendSummary] = []
        branch_summaries: list[TrendSummary] = []
        queried_axes: list[str] = []
        branch_axes: list[str] = []
        collected_events: list[dict[str, Any]] = []

        global_messages = build_global_messages(case)
        raw_global = backend.generate_chat(global_messages)
        global_assessment = parse_global_assessment(raw_global)
        trace.append({"phase": "initial_header_only_planning", "messages": global_messages, "assessment": {k: v for k, v in global_assessment.items() if k != "raw"}})

        use_temporal_summary = variant != "no_temporal_summary"
        use_dynamic_branch = variant != "no_dynamic_branch"
        core_actions = build_core_actions(case, variant=variant)
        for action in core_actions:
            seen.add(_canonical_action(action["tool"], action["args"]))
            raw_result, observation, error = _execute_tool_raw(env, action["tool"], action["args"], tool_result_limit)
            if isinstance(raw_result, list):
                collected_events.extend([x for x in raw_result if isinstance(x, dict)])
            summaries = summarize_tool_result(action, raw_result, observation, temporal_summary=use_temporal_summary)
            all_summaries.extend(summaries)
            queried_axes.append(action["axis"])
            trace.append({"phase": "core_collection", "action": action, "observation": observation, "error": error, "summaries": summaries})

        evidence_state = build_evidence_state(case, all_summaries, queried_axes, variant=variant)
        assessment = controller_assessment(case, evidence_state, variant=variant)
        trace.append({"phase": "controller_dynamic_assessment", "assessment": assessment})

        branch_actions: list[Action] = []
        if use_dynamic_branch and max_rounds > 1 and (assessment.get("decision_intent") == "collect_more" or evidence_state.get("evidence_sufficiency") != "sufficient"):
            branch_actions = build_branch_actions(case, evidence_state, assessment, seen, variant=variant)
            for action in branch_actions:
                raw_result, observation, error = _execute_tool_raw(env, action["tool"], action["args"], tool_result_limit)
                if isinstance(raw_result, list):
                    collected_events.extend([x for x in raw_result if isinstance(x, dict)])
                summaries = summarize_tool_result(action, raw_result, observation, temporal_summary=use_temporal_summary)
                all_summaries.extend(summaries)
                branch_summaries.extend(summaries)
                queried_axes.append(action["axis"])
                branch_axes.append(action["axis"])
                trace.append({"phase": "dynamic_branch_collection", "action": action, "observation": observation, "error": error, "summaries": summaries})
            evidence_state = build_evidence_state(case, all_summaries, queried_axes, variant=variant)

        dynamic_positive = [x for x in branch_summaries if x.get("signal") == "positive"]
        dynamic_strong = [x for x in dynamic_positive if x.get("strength") == "strong"]
        evidence_state["dynamic_branch_count"] = len(branch_axes)
        evidence_state["dynamic_branch_axes"] = sorted(set(branch_axes))
        evidence_state["dynamic_positive_evidence_count"] = len(dynamic_positive)
        evidence_state["dynamic_strong_evidence_count"] = len(dynamic_strong)
        evidence_state["dynamic_positive_evidence"] = dynamic_positive[:6]

        clinical_feature_state = build_clinical_feature_state(case, collected_events, variant=variant)
        evidence_state["clinical_feature_state"] = clinical_feature_state
        evidence_state["risk_score_prior"] = clinical_feature_state.get("risk_score", evidence_state.get("risk_score_prior"))

        final_messages = build_final_messages(case, evidence_state, assessment)
        raw_final = backend.generate_chat(final_messages)
        final_assessment = parse_global_assessment(raw_final)
        trace.append({"phase": "final_evidence_based_decision", "messages": final_messages, "assessment": {k: v for k, v in final_assessment.items() if k != "raw"}})
        final_obj = fallback_final(case, evidence_state, global_assessment=final_assessment, variant=variant)
        row = normalize_result(final_obj, case_id=case["case_id"], scenario=scenario, raw_response=raw_final)
        row = postprocess_row(row, case, evidence_state, global_assessment=final_assessment, variant=variant)
        row["initial_risk_score"] = round(float(global_assessment.get("risk_score", 0.5)), 4)
        row["tool_calls"] = [tc.__dict__ for tc in env.tool_calls]
        row["model_name"] = model_name
        row["mode"] = "medtsagent"
        row["workflow_type"] = "single_agent_dynamic_medical_controller_v6"
        row["medtsagent_variant"] = variant
        row["workflow_summary"] = {
            "core_actions": len(core_actions),
            "branch_actions": len(branch_actions),
            "queried_axes": evidence_state.get("queried_axes"),
            "risk_prior": evidence_state.get("v6_ranked_controller_prior", evidence_state.get("risk_score_prior")),
            "clinical_risk_score": clinical_feature_state.get("risk_score"),
            "initial_risk_score": global_assessment.get("risk_score"),
            "final_llm_risk_score": final_assessment.get("risk_score"),
            "controller_confidence": evidence_state.get("controller_confidence"),
            "evidence_sufficiency": evidence_state.get("evidence_sufficiency"),
            "variant": variant,
        }
        prompt_row = _write_prompt_row(case, global_messages + final_messages)
        trace_row = {
            "case_id": case["case_id"],
            "scenario": scenario,
            "model_name": model_name,
            "mode": "medtsagent",
            "medtsagent_variant": variant,
            "workflow_version": "v6_full_core_dynamic_evidence_workflow",
            "case_header": basic_case_header(case),
            "core_actions": core_actions,
            "trace": trace,
            "global_messages": global_messages,
            "initial_raw_response": raw_global,
            "initial_assessment": {k: v for k, v in global_assessment.items() if k != "raw"},
            "final_raw_response": raw_final,
            "final_assessment": {k: v for k, v in final_assessment.items() if k != "raw"},
            "tool_calls": [tc.__dict__ for tc in env.tool_calls],
            "evidence_state": evidence_state,
            "clinical_feature_state": clinical_feature_state,
            "final_result": row,
        }
        _append_jsonl_row(pred_path, row)
        _append_jsonl_row(prompt_path, prompt_row)
        _append_jsonl_row(trace_path, trace_row)
        predictions += 1
        prompts += 1
        traces += 1
        if idx == 1 or idx % 25 == 0 or idx == total:
            print(f"[{model_name}][medtsagent:{variant}][{scenario}] {idx}/{total} cases complete", flush=True)
    return {"cases": total, "predictions": predictions, "prompts": prompts, "traces": traces, "variant": variant}

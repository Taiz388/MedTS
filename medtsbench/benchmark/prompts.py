from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

OUTPUT_SCHEMA = {
    "prediction": "yes or no",
    "risk_score": "number between 0 and 1",
    "risk_level": "low, moderate, or high",
    "evidence": [
        {
            "variable": "clinical variable name used in the answer",
            "pattern": "observed temporal pattern",
            "time_window": "visible hour range used as evidence",
            "value_change": "observed values or change",
            "clinical_meaning": "why this visible evidence supports the prediction",
        }
    ],
    "reasoning": "brief explanation based only on visible data",
    "next_check": ["reasonable next checks after current time"],
}

ACTION_CLASSES = {
    "get_vitals": {
        "meaning": "Request charted vital-sign observations for specific variable names over a visible time window.",
        "args": {"variable": "string or list of strings", "start_hour": "number", "end_hour": "optional number <= current_time_hour"},
        "returns": "Matching vital-sign time-stamped events; empty list if unavailable.",
    },
    "get_labs": {
        "meaning": "Request laboratory observations for specific variable names over a visible time window.",
        "args": {"variable": "string or list of strings", "start_hour": "number", "end_hour": "optional number <= current_time_hour"},
        "returns": "Matching lab time-stamped events; empty list if unavailable.",
    },
    "get_outputs": {
        "meaning": "Request output observations for specific variable names over a visible time window.",
        "args": {"variable": "string or list of strings", "start_hour": "number", "end_hour": "optional number <= current_time_hour"},
        "returns": "Matching output time-stamped events; empty list if unavailable.",
    },
    "get_meds": {
        "meaning": "Request medication or input events for specific names or categories over a visible time window.",
        "args": {"category_or_name": "string or list of strings", "start_hour": "number", "end_hour": "optional number <= current_time_hour"},
        "returns": "Matching medication/input time-stamped events; empty list if unavailable.",
    },
    "get_procedures": {
        "meaning": "Request procedure events for specific names or categories over a visible time window.",
        "args": {"category_or_name": "string or list of strings", "start_hour": "number", "end_hour": "optional number <= current_time_hour"},
        "returns": "Matching procedure time-stamped events; empty list if unavailable.",
    },
    "get_microbiology": {
        "meaning": "Request microbiology/culture events over a visible time window.",
        "args": {"start_hour": "number", "end_hour": "optional number <= current_time_hour"},
        "returns": "Matching microbiology time-stamped events; empty list if unavailable.",
    },
    "get_respiratory_support": {
        "meaning": "Request respiratory support observations over a visible time window.",
        "args": {"start_hour": "number", "end_hour": "optional number <= current_time_hour"},
        "returns": "FiO2/PEEP/ventilation related events if present; empty list if unavailable.",
    },
    "submit_answer": {
        "meaning": "Submit the final prediction when enough evidence has been gathered.",
        "args": OUTPUT_SCHEMA,
        "returns": "Ends the case interaction.",
    },
}

LEAKAGE_KEYS = {"gold_label", "gold_evidence"}


def _compact_event(event: dict[str, Any]) -> dict[str, Any]:
    out = {
        "t": event.get("time_hour"),
        "var": event.get("variable"),
        "value": event.get("value_num", event.get("value")),
        "unit": event.get("unit"),
        "source": event.get("source_table"),
    }
    return {k: v for k, v in out.items() if v is not None}


def _select_events(events: list[dict[str, Any]], max_events: int | None = None) -> list[dict[str, Any]]:
    compact = [_compact_event(e) for e in events]
    if max_events is None or len(compact) <= max_events:
        return compact
    head_n = max_events // 3
    tail_n = max_events - head_n
    return compact[:head_n] + compact[-tail_n:]


def queryable_variables(case: dict[str, Any]) -> dict[str, list[str]]:
    source_to_group = {
        "chartevents": "get_vitals",
        "vitalperiodic": "get_vitals",
        "vitalaperiodic": "get_vitals",
        "nursecharting": "get_vitals",
        "labevents": "get_labs",
        "lab": "get_labs",
        "outputevents": "get_outputs",
        "intakeoutput": "get_outputs",
        "inputevents": "get_meds",
        "medication": "get_meds",
        "infusiondrug": "get_meds",
        "procedureevents": "get_procedures",
        "treatment": "get_procedures",
        "careplangeneral": "get_procedures",
        "microbiologyevents": "get_microbiology",
        "microbiology": "get_microbiology",
    }
    inventory: dict[str, set[str]] = {group: set() for group in source_to_group.values()}
    for event in case.get("time_series", {}).get("event_view", []):
        group = source_to_group.get(event.get("source_table"))
        variable = event.get("variable")
        if group and variable:
            inventory[group].add(str(variable))
    return {k: sorted(v) for k, v in inventory.items() if v}


def scenario_query_guide(case: dict[str, Any]) -> list[str]:
    scenario = str(case.get("scenario", "")).lower()
    common = [
        "Use exact variable names from queryable_variables; do not invent synonyms.",
        "Prefer the full visible window first for trends: start_hour should usually be observation_window.start_hour and end_hour should usually be current_time_hour.",
        "Avoid querying only a single time point unless intentionally checking a specific recent value.",
        "Do not use a zero-width window such as start_hour equal to end_hour; use the full visible window for trends or a recent interval ending at current_time_hour.",
        "Request only one action class per step, but you may request several variables inside that class.",
    ]
    guides = {
        "aki": ["Useful broad categories often include urine_output, creatinine, bun, map, blood pressure, lactate, and vasopressor/medication exposure."],
        "shock": ["Useful broad categories often include map, systolic_bp, heart_rate, lactate, urine_output, temperature, wbc, and vasopressor/medication exposure."],
        "respiratory_failure": ["Useful broad categories often include spo2, respiratory_rate, fio2, peep, pao2, paco2, ph, and ventilation procedures."],
        "sepsis_deterioration": ["Useful broad categories often include temperature, heart_rate, map, respiratory_rate, wbc, lactate, culture, urine_output, and medication exposure."],
        "eicu_mortality": ["Useful broad categories often include age/severity context, heart_rate, map, systolic_bp, respiratory_rate, spo2, temperature, gcs, lactate, ph, bicarbonate, creatinine, bun, wbc, platelet, urine_output, vasopressor exposure, and ventilation/support events."],
        "pic_mortality": ["Useful broad categories often include pediatric age/ICU context, heart_rate, map, systolic_bp, respiratory_rate, spo2, temperature, lactate, ph, bicarbonate, base_excess, creatinine, bun, bilirubin, wbc, platelet, hemoglobin, urine_output, culture, and catecholamine exposure."],
    }
    return common + guides.get(scenario, [])


def basic_case_header(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "case_id": case.get("case_id"),
        "scenario": case.get("scenario"),
        "task_type": case.get("task_type"),
        "current_time_hour": case.get("current_time_hour"),
        "observation_window": case.get("observation_window"),
        "prediction_window": case.get("prediction_window"),
        "patient_profile": case.get("patient_profile"),
        "clinical_context": case.get("clinical_context"),
        "queryable_variables": queryable_variables(case),
        "query_guide": scenario_query_guide(case),
    }


def visible_case_payload(case: dict[str, Any], max_events: int | None = None, include_events: bool = True) -> dict[str, Any]:
    visible = deepcopy(case)
    for key in LEAKAGE_KEYS:
        visible.pop(key, None)
    if "metadata" in visible:
        visible["metadata"] = {
            k: v for k, v in visible["metadata"].items()
            if k not in {"positive_case", "source_line_index"}
        }
    events = visible.get("time_series", {}).get("event_view", [])
    if include_events:
        visible["time_series"] = {"event_view": _select_events(events, max_events=max_events)}
        if max_events is not None and len(events) > max_events:
            visible["time_series"]["event_view_note"] = f"Truncated to {max_events} visible events: early context plus most recent events."
    else:
        visible.pop("time_series", None)
    return visible


def build_llm_messages(case: dict[str, Any], max_events: int | None = None) -> list[dict[str, str]]:
    payload = visible_case_payload(case, max_events=max_events, include_events=True)
    system = (
        "You are an ICU clinical time-series prediction model. "
        "Use only the data provided in the case. Do not use future information. "
        "Do not output hidden reasoning, <think> blocks, markdown, or code fences. "
        "Return only one compact, minified, one-line valid JSON object that matches the required schema. "
        "Use at most three evidence items. Each evidence item must be an object, never a string."
    )
    user = {
        "task": case.get("task_prompt"),
        "case": payload,
        "required_output_schema": OUTPUT_SCHEMA,
        "output_constraints": [
            "Return exactly one JSON object and no other text.",
            "The evidence field must be a list of 1 to 3 objects with the required keys, not a list of strings.",
            "Keep reasoning to one short sentence under 25 words.",
            "Minify the JSON into one line; do not pretty-print or add whitespace-heavy formatting."
        ],
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False, separators=(",", ":"))},
    ]


def build_agent_initial_messages(case: dict[str, Any]) -> list[dict[str, str]]:
    system = (
        "You are an ICU clinical time-series agent. "
        "At each step, output exactly one compact JSON object and no other text. "
        "Use this action format: {\"tool\":\"get_labs\",\"args\":{...}} or {\"tool\":\"submit_answer\",\"args\":{...}}. "
        "Do not output markdown, hidden reasoning, <think> blocks, or explanations outside JSON. "
        "Choose exactly one action class per step. For query actions, use exact variable names from queryable_variables and fill the visible time window yourself. "
        "Do not request end_hour greater than current_time_hour. Do not use start_hour equal to end_hour for time-series queries. "
        "When ready, use submit_answer with the required final schema."
    )
    user = {
        "task": case.get("task_prompt"),
        "case_header": basic_case_header(case),
        "candidate_action_classes": ACTION_CLASSES,
        "interaction_rules": [
            "You initially receive only the case header and task.",
            "Use query actions to request additional information from one broad data class at a time.",
            "Use exact variables listed in case_header.queryable_variables whenever a tool requires a variable/category.",
            "Tool-call JSON should use the key 'tool'. The key 'action_class' is also accepted but 'tool' is preferred.",
            "If requested information is unavailable, the environment returns an empty list; if a single-hour query is empty, retry with a wider visible window before deciding.",
            "Use only returned observations and the case header for the final answer.",
            "The final submit_answer args must be valid compact JSON with prediction, risk_score, risk_level, evidence, reasoning, and next_check.",
        ],
        "required_final_answer_schema": OUTPUT_SCHEMA,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False, separators=(",", ":"))},
    ]


def build_forced_final_message() -> dict[str, str]:
    return {
        "role": "user",
        "content": "Step limit reached. Submit the final answer now as exactly one compact JSON object: {\"tool\":\"submit_answer\",\"args\":{\"prediction\":\"yes/no\",\"risk_score\":0.0,\"risk_level\":\"low/moderate/high\",\"evidence\":[{\"variable\":\"...\",\"pattern\":\"...\",\"time_window\":\"...\",\"value_change\":\"...\",\"clinical_meaning\":\"...\"}],\"reasoning\":\"one short sentence\",\"next_check\":[\"...\"]}}.",
    }

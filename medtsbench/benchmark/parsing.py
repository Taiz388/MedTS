from __future__ import annotations

import json
import re
from typing import Any


def extract_json_object(text: str) -> dict[str, Any] | None:
    text = (text or "").strip()
    if not text:
        return None
    candidates = []
    if text.startswith("{") and text.endswith("}"):
        candidates.append(text)
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
    candidates.extend(fenced)
    start_positions = [m.start() for m in re.finditer(r"\{", text)]
    for start in start_positions:
        depth = 0
        in_str = False
        escape = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start:idx + 1])
                    break
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None



def extract_partial_result(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    text = text or ""
    patterns = {
        "prediction": r'"prediction"\s*:\s*"?([A-Za-z0-9_. -]+)"?',
        "risk_level": r'"risk_level"\s*:\s*"?([A-Za-z0-9_. -]+)"?',
        "risk_score": r'"risk_score"\s*:\s*"?([0-9]*\.?[0-9]+)"?',
        "reasoning": r'"reasoning"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)"',
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, text, flags=re.I | re.S)
        if match:
            out[key] = match.group(1)
    return out


def normalize_prediction(value: Any) -> str:
    s = str(value).strip().lower()
    if s in {"yes", "y", "true", "1", "positive", "high", "event"}:
        return "yes"
    if s in {"no", "n", "false", "0", "negative", "low", "none"}:
        return "no"
    return "yes" if any(token in s for token in ["yes", "positive", "will", "likely"]) else "no"


def normalize_risk_score(value: Any, prediction: str) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        score = 0.75 if prediction == "yes" else 0.25
    if score > 1.0 and score <= 100.0:
        score /= 100.0
    return max(0.0, min(1.0, score))


def normalize_risk_level(value: Any, score: float) -> str:
    s = str(value).strip().lower()
    if s in {"low", "moderate", "high"}:
        return s
    if score >= 0.67:
        return "high"
    if score >= 0.33:
        return "moderate"
    return "low"


def normalize_evidence(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        return [value]
    return [value]


def normalize_result(raw_obj: dict[str, Any] | None, case_id: str, scenario: str, raw_response: str = "") -> dict[str, Any]:
    format_valid = raw_obj is not None
    obj = raw_obj if isinstance(raw_obj, dict) else extract_partial_result(raw_response)
    if not ({"prediction", "risk_score", "risk_level"} & set(obj)):
        obj = {**obj, **extract_partial_result(raw_response)}
    prediction = normalize_prediction(obj.get("prediction"))
    score = normalize_risk_score(obj.get("risk_score"), prediction)
    evidence = normalize_evidence(obj.get("evidence")) if format_valid else []
    evidence_schema_valid = isinstance(obj.get("evidence"), list) and all(isinstance(item, dict) for item in obj.get("evidence", []))
    return {
        "case_id": case_id,
        "scenario": scenario,
        "prediction": prediction,
        "risk_score": score,
        "risk_level": normalize_risk_level(obj.get("risk_level"), score),
        "evidence": evidence,
        "reasoning": str(obj.get("reasoning", "")),
        "next_check": obj.get("next_check") if isinstance(obj.get("next_check"), list) else [],
        "tool_calls": obj.get("tool_calls") if isinstance(obj.get("tool_calls"), list) else [],
        "raw_response": raw_response,
        "format_valid": bool(format_valid and evidence_schema_valid),
    }


def _extract_partial_action(text: str) -> dict[str, Any] | None:
    """Recover a tool action from models that prepend long reasoning and truncate JSON.

    This is intentionally conservative: it only recovers the explicit tool name and
    literal argument fragments already present in the model output.
    """
    text = text or ""
    tool_match = re.search(r'"(?:tool|action|action_class|action_type)"\s*:\s*"([^"]+)"', text, flags=re.I)
    if not tool_match:
        return None
    tool = tool_match.group(1).strip()
    args: dict[str, Any] = {}
    tail = text[tool_match.end():]
    for key in ("variable", "category_or_name"):
        list_match = re.search(rf'"{key}"\s*:\s*\[([^\]]*)', tail, flags=re.I | re.S)
        if list_match:
            values = re.findall(r'"([A-Za-z0-9_. /+-]+)"', list_match.group(1))
            if values:
                args[key] = values
                continue
        str_match = re.search(rf'"{key}"\s*:\s*"([A-Za-z0-9_. /+-]+)"', tail, flags=re.I)
        if str_match:
            args[key] = str_match.group(1).strip()
    for key in ("start_hour", "end_hour"):
        match = re.search(rf'"{key}"\s*:\s*(-?\d+(?:\.\d+)?)', tail, flags=re.I)
        if match:
            args[key] = float(match.group(1))
    if tool == "submit_answer":
        partial = extract_partial_result(text)
        if partial:
            return {"tool": tool, "args": partial}
    return {"tool": tool, "args": args}


def parse_action(text: str) -> dict[str, Any] | None:
    obj = extract_json_object(text)
    if not isinstance(obj, dict):
        return _extract_partial_action(text)
    tool = obj.get("tool") or obj.get("action") or obj.get("action_class") or obj.get("action_type")
    args = obj.get("args") or obj.get("arguments") or {}
    if not isinstance(args, dict):
        args = {"value": args}
    if not tool:
        if {"prediction", "risk_score"} & set(obj):
            return {"tool": "submit_answer", "args": obj}
        return _extract_partial_action(text)
    return {"tool": str(tool).strip(), "args": args}

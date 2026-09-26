from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from medtsbench.io_utils import read_jsonl


@dataclass
class ToolCall:
    step: int
    tool: str
    args: dict[str, Any]
    result_count: int
    error: str | None = None


@dataclass
class MedTSEnv:
    cases_path: str | Path
    cases: dict[str, dict] = field(init=False)
    current_case: dict | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    done: bool = False

    def __post_init__(self) -> None:
        self.cases = {case["case_id"]: case for case in read_jsonl(self.cases_path)}

    def reset(self, case_id: str) -> dict:
        if case_id not in self.cases:
            raise KeyError(f"Unknown case_id: {case_id}")
        self.current_case = self.cases[case_id]
        self.tool_calls = []
        self.done = False
        c = self.current_case
        return {
            "case_id": c["case_id"],
            "scenario": c["scenario"],
            "current_time_hour": c["current_time_hour"],
            "patient_profile": c["patient_profile"],
            "clinical_context": c["clinical_context"],
            "task_prompt": c["task_prompt"],
            "available_tools": c["available_tools"],
        }

    def _require_case(self) -> dict:
        if self.current_case is None:
            raise RuntimeError("Call reset(case_id) before tool use.")
        return self.current_case

    def _source_matches(self, event_source: str | None, requested_source: str | None) -> bool:
        if requested_source is None:
            return True
        event_source = str(event_source or "").lower()
        requested_source = str(requested_source or "").lower()
        aliases = {
            "chartevents": {"chartevents", "vitalperiodic", "vitalaperiodic", "nursecharting"},
            "labevents": {"labevents", "lab"},
            "outputevents": {"outputevents", "intakeoutput"},
            "inputevents": {"inputevents", "medication", "infusiondrug"},
            "procedureevents": {"procedureevents", "treatment", "careplangeneral"},
            "microbiologyevents": {"microbiologyevents", "microbiology"},
        }
        return event_source in aliases.get(requested_source, {requested_source})

    def _filter_events(self, variables: list[str] | None, start_hour: float, end_hour: float, source: str | None = None) -> list[dict]:
        c = self._require_case()
        events = []
        variables_norm = {str(v).lower() for v in variables} if variables else set()
        for e in c["time_series"]["event_view"]:
            if e["time_hour"] < start_hour or e["time_hour"] > end_hour:
                continue
            if variables and str(e["variable"]).lower() not in variables_norm:
                continue
            if source and not self._source_matches(e.get("source_table"), source):
                continue
            events.append(e)
        if not events and variables and start_hour == end_hour:
            latest: dict[str, dict] = {}
            for e in c["time_series"]["event_view"]:
                if e["time_hour"] > end_hour:
                    continue
                if str(e["variable"]).lower() not in variables_norm:
                    continue
                if source and not self._source_matches(e.get("source_table"), source):
                    continue
                key = str(e["variable"])
                if key not in latest or e["time_hour"] > latest[key]["time_hour"]:
                    item = dict(e)
                    item["retrieval_note"] = "nearest_prior_for_zero_width_query"
                    item["requested_time_hour"] = end_hour
                    latest[key] = item
            events = [latest[k] for k in sorted(latest, key=lambda name: latest[name]["time_hour"])]
        return events

    def _log(self, tool: str, args: dict, result_count: int, error: str | None = None) -> None:
        self.tool_calls.append(ToolCall(len(self.tool_calls) + 1, tool, args, result_count, error))

    def _future_query(self, tool: str, args: dict, end_hour: float) -> bool:
        if end_hour <= self._require_case()["current_time_hour"]:
            return False
        self._log(tool, args, 0, "future_query")
        return True

    def get_vitals(self, variable: str | list[str], start_hour: float = 0, end_hour: float | None = None) -> list[dict]:
        variables = [variable] if isinstance(variable, str) else variable
        end = self._require_case()["current_time_hour"] if end_hour is None else end_hour
        args = {"variable": variable, "start_hour": start_hour, "end_hour": end}
        if self._future_query("get_vitals", args, end):
            return []
        result = self._filter_events(variables, start_hour, end, source="chartevents")
        self._log("get_vitals", args, len(result))
        return result

    def get_labs(self, variable: str | list[str], start_hour: float = 0, end_hour: float | None = None) -> list[dict]:
        variables = [variable] if isinstance(variable, str) else variable
        end = self._require_case()["current_time_hour"] if end_hour is None else end_hour
        args = {"variable": variable, "start_hour": start_hour, "end_hour": end}
        if self._future_query("get_labs", args, end):
            return []
        result = self._filter_events(variables, start_hour, end, source="labevents")
        self._log("get_labs", args, len(result))
        return result

    def get_outputs(self, variable: str | list[str], start_hour: float = 0, end_hour: float | None = None) -> list[dict]:
        variables = [variable] if isinstance(variable, str) else variable
        end = self._require_case()["current_time_hour"] if end_hour is None else end_hour
        args = {"variable": variable, "start_hour": start_hour, "end_hour": end}
        if self._future_query("get_outputs", args, end):
            return []
        result = self._filter_events(variables, start_hour, end, source="outputevents")
        self._log("get_outputs", args, len(result))
        return result

    def get_meds(self, category_or_name: str | list[str], start_hour: float = 0, end_hour: float | None = None) -> list[dict]:
        variables = [category_or_name] if isinstance(category_or_name, str) else category_or_name
        end = self._require_case()["current_time_hour"] if end_hour is None else end_hour
        args = {"category_or_name": category_or_name, "start_hour": start_hour, "end_hour": end}
        if self._future_query("get_meds", args, end):
            return []
        result = self._filter_events(variables, start_hour, end, source="inputevents")
        self._log("get_meds", args, len(result))
        return result

    def get_procedures(self, category_or_name: str | list[str], start_hour: float = 0, end_hour: float | None = None) -> list[dict]:
        variables = [category_or_name] if isinstance(category_or_name, str) else category_or_name
        end = self._require_case()["current_time_hour"] if end_hour is None else end_hour
        args = {"category_or_name": category_or_name, "start_hour": start_hour, "end_hour": end}
        if self._future_query("get_procedures", args, end):
            return []
        result = self._filter_events(variables, start_hour, end, source="procedureevents")
        self._log("get_procedures", args, len(result))
        return result

    def get_respiratory_support(self, start_hour: float = 0, end_hour: float | None = None) -> list[dict]:
        variables = ["fio2", "peep", "ventilator", "mechanical_ventilation", "invasive_ventilation", "noninvasive_ventilation", "intubation"]
        end = self._require_case()["current_time_hour"] if end_hour is None else end_hour
        args = {"start_hour": start_hour, "end_hour": end}
        if self._future_query("get_respiratory_support", args, end):
            return []
        result = self._filter_events(variables, start_hour, end)
        self._log("get_respiratory_support", args, len(result))
        return result

    def get_microbiology(self, start_hour: float = 0, end_hour: float | None = None) -> list[dict]:
        end = self._require_case()["current_time_hour"] if end_hour is None else end_hour
        args = {"start_hour": start_hour, "end_hour": end}
        if self._future_query("get_microbiology", args, end):
            return []
        result = self._filter_events(["culture"], start_hour, end, source="microbiologyevents")
        self._log("get_microbiology", args, len(result))
        return result

    def calculate_score(self, score_name: str, time_hour: float | None = None) -> dict:
        c = self._require_case()
        score_time = c["current_time_hour"] if time_hour is None else time_hour
        if score_time > c["current_time_hour"]:
            self._log("calculate_score", {"score_name": score_name, "time_hour": score_time}, 0, "future_query")
            return {"error": "Cannot calculate score after current_time_hour."}
        # Lightweight placeholder: full SOFA proxy belongs in derived feature pipeline.
        result = {"score_name": score_name, "time_hour": score_time, "value": None, "note": "score proxy not materialized in JSONL v0.1"}
        self._log("calculate_score", {"score_name": score_name, "time_hour": score_time}, 1)
        return result

    def submit_answer(self, answer: dict) -> dict:
        c = self._require_case()
        self.done = True
        return {
            "case_id": c["case_id"],
            "answer": answer,
            "tool_calls": [tc.__dict__ for tc in self.tool_calls],
        }

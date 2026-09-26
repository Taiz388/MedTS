from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from medtsbench.benchmark.data import write_jsonl
from medtsbench.benchmark.hf_backend import load_backend
from medtsbench.benchmark.parsing import extract_json_object, normalize_result, parse_action
from medtsbench.benchmark.prompts import build_agent_initial_messages, build_forced_final_message, build_llm_messages
from medtsbench.env.environment import MedTSEnv


def _compact_tool_observation(value: Any, limit: int = 80) -> dict[str, Any]:
    if isinstance(value, list):
        items = value
        if len(value) > limit:
            head_n = max(1, limit // 4)
            tail_n = max(1, limit - head_n)
            items = value[:head_n] + value[-tail_n:]
        observation: dict[str, Any] = {"type": "events", "count": len(value), "items": items}
        if len(value) > limit:
            observation["truncated"] = len(value) - limit
            observation["truncation_policy"] = "early context plus most recent events"
        return observation
    if isinstance(value, dict):
        return value
    return {"value": value}


def _execute_tool(env: MedTSEnv, tool: str, args: dict[str, Any], tool_result_limit: int) -> tuple[dict[str, Any], str | None]:
    allowed = {
        "get_vitals",
        "get_labs",
        "get_outputs",
        "get_meds",
        "get_procedures",
        "get_microbiology",
        "get_respiratory_support",
    }
    if tool not in allowed:
        return {"error": f"Unknown or non-executable tool: {tool}"}, "unknown_tool"
    try:
        fn = getattr(env, tool)
        calls_before = len(env.tool_calls)
        result = fn(**args)
        observation = _compact_tool_observation(result, limit=tool_result_limit)
        last_call = env.tool_calls[-1] if len(env.tool_calls) > calls_before else None
        if last_call and last_call.error:
            observation["error"] = last_call.error
            if last_call.error == "future_query":
                observation["message"] = "The requested window extends beyond current_time_hour, so no future data were returned."
            return observation, last_call.error
        try:
            start = float(args.get("start_hour")) if args.get("start_hour") is not None else None
            end = float(args.get("end_hour")) if args.get("end_hour") is not None else None
        except (TypeError, ValueError):
            start = end = None
        if observation.get("count") == 0 and start is not None and end is not None and start == end:
            observation["hint"] = "This zero-width query returned no rows. Retry with a wider visible time window, usually from observation_window.start_hour to current_time_hour."
        return observation, None
    except TypeError as exc:
        return {"error": f"Bad tool arguments for {tool}: {exc}"}, "bad_args"
    except Exception as exc:  # keep benchmark runs alive even if one action is malformed
        return {"error": f"Tool execution failed for {tool}: {type(exc).__name__}: {exc}"}, "tool_error"


def _write_prompt_row(case: dict[str, Any], messages: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "case_id": case["case_id"],
        "scenario": case["scenario"],
        "messages": messages,
    }


def _append_jsonl_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def run_llm_cases(
    cases: list[dict[str, Any]],
    model_name: str,
    model_path: str | Path | None,
    output_dir: str | Path,
    scenario: str,
    backend_name: str = "hf",
    max_events: int | None = None,
    max_new_tokens: int = 768,
    temperature: float = 0.0,
    top_p: float = 0.9,
    load_in_4bit: bool = False,
    batch_size: int = 1,
    backend_instance: Any | None = None,
) -> dict[str, int]:
    output_dir = Path(output_dir)
    pred_path = output_dir / "predictions" / f"{scenario}.jsonl"
    prompt_path = output_dir / "prompts" / f"{scenario}.jsonl"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    pred_path.write_text("", encoding="utf-8")
    prompt_path.write_text("", encoding="utf-8")
    backend = backend_instance or load_backend(
        backend_name,
        model_path=model_path,
        model_name=model_name,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        load_in_4bit=load_in_4bit,
    )
    predictions = 0
    prompts = 0
    total = len(cases)
    batch_size = max(1, int(batch_size or 1))
    for start in range(0, total, batch_size):
        batch_cases = cases[start:start + batch_size]
        batch_messages = [build_llm_messages(case, max_events=max_events) for case in batch_cases]
        if hasattr(backend, "generate_chats"):
            raw_outputs = backend.generate_chats(batch_messages)
        else:
            raw_outputs = [backend.generate_chat(messages) for messages in batch_messages]
        for case, messages, raw in zip(batch_cases, batch_messages, raw_outputs):
            obj = extract_json_object(raw)
            row = normalize_result(obj, case_id=case["case_id"], scenario=scenario, raw_response=raw)
            row["model_name"] = model_name
            row["mode"] = "llm"
            _append_jsonl_row(pred_path, row)
            _append_jsonl_row(prompt_path, _write_prompt_row(case, messages))
            predictions += 1
            prompts += 1
        done = start + len(batch_cases)
        if done == len(batch_cases) or done % 25 == 0 or done == total:
            print(f"[{model_name}][llm][{scenario}] {done}/{total} cases complete", flush=True)
    return {"cases": total, "predictions": predictions, "prompts": prompts}


def run_agent_cases(
    cases: list[dict[str, Any]],
    model_name: str,
    model_path: str | Path | None,
    output_dir: str | Path,
    scenario: str,
    cases_path: str | Path,
    backend_name: str = "hf",
    max_steps: int = 6,
    max_new_tokens: int = 768,
    temperature: float = 0.0,
    top_p: float = 0.9,
    load_in_4bit: bool = False,
    tool_result_limit: int = 80,
    backend_instance: Any | None = None,
) -> dict[str, int]:
    output_dir = Path(output_dir)
    pred_path = output_dir / "predictions" / f"{scenario}.jsonl"
    prompt_path = output_dir / "prompts" / f"{scenario}.jsonl"
    trace_path = output_dir / "traces" / f"{scenario}.jsonl"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    pred_path.write_text("", encoding="utf-8")
    prompt_path.write_text("", encoding="utf-8")
    trace_path.write_text("", encoding="utf-8")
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
    for idx, case in enumerate(cases, 1):
        env.reset(case["case_id"])
        messages = build_agent_initial_messages(case)
        prompt_row = _write_prompt_row(case, messages)
        trace = []
        final_obj = None
        raw_final = ""
        for step in range(1, max_steps + 1):
            raw = backend.generate_chat(messages)
            action = parse_action(raw)
            item: dict[str, Any] = {"step": step, "assistant_response": raw, "parsed_action": action}
            if action is None:
                observation = {"error": "Assistant did not return a valid JSON tool action."}
                item["observation"] = observation
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user", "content": json.dumps({"observation": observation, "instruction": "Return exactly one compact JSON tool call or submit_answer. Use no markdown or extra text."}, ensure_ascii=False, separators=(",", ":"))})
                trace.append(item)
                continue
            tool = action["tool"]
            args = action.get("args", {})
            if tool == "submit_answer":
                final_obj = args
                raw_final = raw
                item["submitted"] = True
                trace.append(item)
                break
            observation, error = _execute_tool(env, tool, args, tool_result_limit=tool_result_limit)
            item["observation"] = observation
            item["error"] = error
            trace.append(item)
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": json.dumps({"observation": observation, "instruction": "Continue with exactly one compact JSON tool call or submit_answer. Use no markdown or extra text."}, ensure_ascii=False, separators=(",", ":"))})
        if final_obj is None:
            messages.append(build_forced_final_message())
            raw = backend.generate_chat(messages)
            action = parse_action(raw)
            final_obj = action.get("args", {}) if action else extract_json_object(raw)
            raw_final = raw
            trace.append({"step": max_steps + 1, "assistant_response": raw, "parsed_action": action, "forced_final": True})
        row = normalize_result(final_obj, case_id=case["case_id"], scenario=scenario, raw_response=raw_final)
        row["tool_calls"] = [tc.__dict__ for tc in env.tool_calls]
        row["model_name"] = model_name
        row["mode"] = "agent"
        trace_row = {
            "case_id": case["case_id"],
            "scenario": scenario,
            "model_name": model_name,
            "mode": "agent",
            "initial_messages": messages[:2],
            "trace": trace,
            "tool_calls": [tc.__dict__ for tc in env.tool_calls],
            "final_result": row,
        }
        _append_jsonl_row(pred_path, row)
        _append_jsonl_row(prompt_path, prompt_row)
        _append_jsonl_row(trace_path, trace_row)
        predictions += 1
        prompts += 1
        traces += 1
        if idx == 1 or idx % 25 == 0 or idx == total:
            print(f"[{model_name}][agent][{scenario}] {idx}/{total} cases complete", flush=True)
    return {"cases": total, "predictions": predictions, "prompts": prompts, "traces": traces}

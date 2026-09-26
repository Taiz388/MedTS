from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from medtsbench.benchmark.data import SCENARIO_FILES, load_split, scenario_path
from medtsbench.benchmark.evaluate import evaluate_result_dir
from medtsbench.benchmark.dynamic_workflow import run_medtsagent_cases
from medtsbench.benchmark.executor import run_agent_cases, run_llm_cases
from medtsbench.benchmark.hf_backend import load_backend
from medtsbench.benchmark.registry import load_model_module, model_dir


def _safe_name(name: str) -> str:
    return name.replace("/", "__").replace(" ", "_")


def run_adapter_predictor(
    data_root: str | Path,
    models_root: str | Path,
    mode: str,
    model_name: str,
    output_root: str | Path | None = None,
    run_id: str | None = None,
    scenarios: list[str] | None = None,
) -> Path:
    module = load_model_module(models_root, model_name)
    if not hasattr(module, "predict_cases"):
        raise AttributeError(f"{model_name}/model.py must define predict_cases(cases, output_path, scenario, **kwargs)")
    run_id = run_id or time.strftime("%Y%m%d_%H%M%S")
    output_root = Path(output_root or Path(data_root) / "results")
    run_dir = output_root / _safe_name(model_name) / mode / run_id
    pred_dir = run_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {"mode": mode, "model_name": model_name, "backend": "adapter", "run_id": run_id, "scenarios": {}}
    for scenario in scenarios or list(SCENARIO_FILES):
        cases = load_split(data_root, "benchmarkdata", scenario)
        module.predict_cases(cases, pred_dir / f"{scenario}.jsonl", scenario=scenario)
        meta["scenarios"][scenario] = {"test_cases": len(cases)}
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    evaluate_result_dir(data_root, run_dir, run_dir / "metrics")
    return run_dir


def run_benchmark(
    data_root: str | Path,
    models_root: str | Path,
    mode: str,
    model_name: str,
    output_root: str | Path | None = None,
    run_id: str | None = None,
    scenarios: list[str] | None = None,
    backend: str = "hf",
    model_path: str | Path | None = None,
    max_cases: int | None = None,
    max_events: int | None = None,
    max_new_tokens: int = 768,
    temperature: float = 0.0,
    top_p: float = 0.9,
    load_in_4bit: bool = False,
    batch_size: int = 1,
    agent_max_steps: int = 6,
    tool_result_limit: int = 80,
    medtsagent_max_rounds: int = 2,
    medtsagent_variant: str = "full",
) -> Path:
    if mode not in {"llm", "agent", "medtsagent"}:
        raise ValueError(f"MedTS-AgentBench supports only llm/agent/medtsagent modes, got: {mode}")
    if backend == "adapter":
        return run_adapter_predictor(data_root, models_root, mode, model_name, output_root, run_id, scenarios)
    run_id = run_id or time.strftime("%Y%m%d_%H%M%S")
    output_root = Path(output_root or Path(data_root) / "results")
    run_dir = output_root / _safe_name(model_name) / mode / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    resolved_model_path = Path(model_path) if model_path else model_dir(models_root, model_name)
    selected = scenarios or list(SCENARIO_FILES)
    meta: dict[str, Any] = {
        "mode": mode,
        "model_name": model_name,
        "model_path": str(resolved_model_path),
        "backend": backend,
        "run_id": run_id,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "parameters": {
            "max_cases": max_cases,
            "max_events": max_events,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "load_in_4bit": load_in_4bit,
            "batch_size": batch_size,
            "agent_max_steps": agent_max_steps,
            "tool_result_limit": tool_result_limit,
            "medtsagent_max_rounds": medtsagent_max_rounds,
            "medtsagent_variant": medtsagent_variant,
        },
        "scenarios": {},
    }
    shared_backend = None
    if mode in {"llm", "agent", "medtsagent"}:
        shared_backend = load_backend(
            backend,
            model_path=resolved_model_path,
            model_name=model_name,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            load_in_4bit=load_in_4bit,
        )
    for scenario in selected:
        cases = load_split(data_root, "benchmarkdata", scenario)
        if max_cases is not None:
            cases = cases[:max_cases]
        if mode == "llm":
            stats = run_llm_cases(
                cases=cases,
                model_name=model_name,
                model_path=resolved_model_path,
                output_dir=run_dir,
                scenario=scenario,
                backend_name=backend,
                max_events=max_events,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                load_in_4bit=load_in_4bit,
                batch_size=batch_size,
                backend_instance=shared_backend,
            )
        elif mode == "agent":
            stats = run_agent_cases(
                cases=cases,
                model_name=model_name,
                model_path=resolved_model_path,
                output_dir=run_dir,
                scenario=scenario,
                cases_path=scenario_path(data_root, "benchmarkdata", scenario),
                backend_name=backend,
                max_steps=agent_max_steps,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                load_in_4bit=load_in_4bit,
                tool_result_limit=tool_result_limit,
                backend_instance=shared_backend,
            )
        else:
            stats = run_medtsagent_cases(
                cases=cases,
                model_name=model_name,
                model_path=resolved_model_path,
                output_dir=run_dir,
                scenario=scenario,
                cases_path=scenario_path(data_root, "benchmarkdata", scenario),
                backend_name=backend,
                max_rounds=medtsagent_max_rounds,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                load_in_4bit=load_in_4bit,
                tool_result_limit=tool_result_limit,
                backend_instance=shared_backend,
                variant=medtsagent_variant,
            )
        meta["scenarios"][scenario] = stats
        (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    evaluate_result_dir(data_root, run_dir, run_dir / "metrics")
    return run_dir


def run_suite(
    data_root: str | Path,
    models_root: str | Path,
    model_names: list[str],
    modes: list[str] | None = None,
    output_root: str | Path | None = None,
    run_id: str | None = None,
    **kwargs: Any,
) -> list[Path]:
    paths = []
    suite_id = run_id or time.strftime("%Y%m%d_%H%M%S")
    for model_name in model_names:
        for mode in modes or ["llm", "agent"]:
            paths.append(run_benchmark(
                data_root=data_root,
                models_root=models_root,
                mode=mode,
                model_name=model_name,
                output_root=output_root,
                run_id=suite_id,
                **kwargs,
            ))
    return paths

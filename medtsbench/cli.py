from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path

from medtsbench.benchmark.data import scenario_names


def load_cfg(args):
    from medtsbench.config import ConfigBundle

    cfg = ConfigBundle.load(args.config_dir)
    cfg.paths.ensure_dirs()
    return cfg


def cmd_profile(args) -> None:
    from medtsbench.build.profile import profile_raw_tables

    cfg = load_cfg(args)
    out = cfg.paths.reports_dir / "raw_data_profile.md"
    profile_raw_tables(cfg.paths, out)
    print(out)


def cmd_mappings(args) -> None:
    from medtsbench.build.mappings import search_item_mappings

    cfg = load_cfg(args)
    out = cfg.paths.reports_dir / "candidate_item_mappings.md"
    search_item_mappings(cfg.paths, out)
    print(out)


def cmd_cohort(args) -> None:
    from medtsbench.build.cohort import build_base_cohort

    cfg = load_cfg(args)
    print(build_base_cohort(cfg))


def cmd_extract_events(args) -> None:
    from medtsbench.build.extract_events import extract_all_structured_events

    cfg = load_cfg(args)
    outputs = extract_all_structured_events(cfg)
    for p in outputs:
        print(p)


def cmd_combine_events(args) -> None:
    from medtsbench.build.extract_events import combine_events

    cfg = load_cfg(args)
    print(combine_events(cfg))


def cmd_candidates(args) -> None:
    from medtsbench.build.candidates import build_candidates

    cfg = load_cfg(args)
    print(build_candidates(cfg))


def cmd_labels(args) -> None:
    from medtsbench.labels.build_labels import build_all_labels

    cfg = load_cfg(args)
    outputs = build_all_labels(cfg)
    for p in outputs:
        print(p)
    print(cfg.paths.processed_dir / "labels.parquet")


def cmd_evidence(args) -> None:
    from medtsbench.build.evidence import build_evidence

    cfg = load_cfg(args)
    print(build_evidence(cfg))


def cmd_validate(args) -> None:
    from medtsbench.build.validate import validate_no_leakage

    cfg = load_cfg(args)
    report = validate_no_leakage(cfg)
    print(json.dumps(report, indent=2))


def cmd_export(args) -> None:
    from medtsbench.build.export_jsonl import export_jsonl

    cfg = load_cfg(args)
    counts = export_jsonl(cfg, max_cases=args.max_cases, benchmark_cases=args.benchmark_cases)
    print(json.dumps(counts, indent=2, ensure_ascii=False))


def cmd_all(args) -> None:
    from medtsbench.build.candidates import build_candidates
    from medtsbench.build.cohort import build_base_cohort
    from medtsbench.build.evidence import build_evidence
    from medtsbench.build.export_jsonl import export_jsonl
    from medtsbench.build.extract_events import extract_all_structured_events
    from medtsbench.build.mappings import search_item_mappings
    from medtsbench.build.profile import profile_raw_tables
    from medtsbench.build.validate import validate_no_leakage
    from medtsbench.labels.build_labels import build_all_labels

    cfg = load_cfg(args)
    print("[1/8] profiling raw tables")
    profile_raw_tables(cfg.paths, cfg.paths.reports_dir / "raw_data_profile.md")
    print("[2/8] candidate item mappings")
    search_item_mappings(cfg.paths, cfg.paths.reports_dir / "candidate_item_mappings.md")
    print("[3/8] base cohort")
    build_base_cohort(cfg)
    print("[4/8] structured event extraction")
    extract_all_structured_events(cfg)
    print("[5/8] patient-timepoint candidates")
    build_candidates(cfg)
    print("[6/8] labels")
    build_all_labels(cfg)
    print("[7/8] evidence and validation")
    build_evidence(cfg)
    report = validate_no_leakage(cfg)
    print(json.dumps(report, indent=2))
    print("[8/8] jsonl export")
    counts = export_jsonl(cfg, max_cases=args.max_cases, benchmark_cases=args.benchmark_cases)
    print(json.dumps(counts, indent=2, ensure_ascii=False))



def _run_tool_script(script_name: str, script_args: list[str]) -> None:
    root = Path(__file__).resolve().parents[1]
    script = root / "tools" / script_name
    old_argv = sys.argv[:]
    try:
        sys.argv = [str(script), *script_args]
        runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.argv = old_argv


def cmd_build_eicu(args) -> None:
    _run_tool_script("build_eicu_mortality_dataset.py", [
        "--eicu-root", args.eicu_root,
        "--output-root", args.output_root,
        "--target-cases", str(args.target_cases),
        "--benchmark-cases", str(args.benchmark_cases),
        "--pool-positive", str(args.pool_positive),
        "--pool-negative", str(args.pool_negative),
    ])


def cmd_build_pic(args) -> None:
    _run_tool_script("build_pic_mortality_dataset.py", [
        "--pic-root", args.pic_root,
        "--output-root", args.output_root,
        "--target-cases", str(args.target_cases),
        "--benchmark-cases", str(args.benchmark_cases),
    ])

def cmd_benchmark(args) -> None:
    if args.benchmark_cmd == "list-models":
        from medtsbench.benchmark.registry import list_models

        print(json.dumps(list_models(args.models_root), indent=2, ensure_ascii=False))
        return
    if args.benchmark_cmd == "run":
        from medtsbench.benchmark.runner import run_benchmark

        run_dir = run_benchmark(
            data_root=args.data_root,
            models_root=args.models_root,
            mode=args.mode,
            model_name=args.model,
            output_root=args.output_root,
            run_id=args.run_id,
            scenarios=args.scenarios,
            backend=args.backend,
            model_path=args.model_path,
            max_cases=args.max_cases,
            max_events=args.max_events,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            load_in_4bit=args.load_in_4bit,
            batch_size=args.batch_size,
            agent_max_steps=args.agent_max_steps,
            tool_result_limit=args.tool_result_limit,
            medtsagent_max_rounds=args.medtsagent_max_rounds,
            medtsagent_variant=args.medtsagent_variant,
        )
        print(run_dir)
        return
    if args.benchmark_cmd == "run-suite":
        from medtsbench.benchmark.runner import run_suite

        paths = run_suite(
            data_root=args.data_root,
            models_root=args.models_root,
            model_names=args.models,
            modes=args.modes,
            output_root=args.output_root,
            run_id=args.run_id,
            scenarios=args.scenarios,
            backend=args.backend,
            max_cases=args.max_cases,
            max_events=args.max_events,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            load_in_4bit=args.load_in_4bit,
            batch_size=args.batch_size,
            agent_max_steps=args.agent_max_steps,
            tool_result_limit=args.tool_result_limit,
            medtsagent_max_rounds=args.medtsagent_max_rounds,
            medtsagent_variant=args.medtsagent_variant,
        )
        print(json.dumps([str(p) for p in paths], indent=2, ensure_ascii=False))
        return
    if args.benchmark_cmd == "evaluate":
        from medtsbench.benchmark.evaluate import evaluate_result_dir

        summary = evaluate_result_dir(args.data_root, args.result_dir, args.output_dir)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    raise ValueError(args.benchmark_cmd)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MedTSBench and MedTSAgent command line interface")
    p.add_argument("--config-dir", default=str(Path(__file__).resolve().parents[1] / "configs"))
    sub = p.add_subparsers(required=True)

    commands = {
        "profile": cmd_profile,
        "mappings": cmd_mappings,
        "cohort": cmd_cohort,
        "extract-events": cmd_extract_events,
        "combine-events": cmd_combine_events,
        "candidates": cmd_candidates,
        "labels": cmd_labels,
        "evidence": cmd_evidence,
        "validate": cmd_validate,
        "export": cmd_export,
        "all": cmd_all,
    }
    for name, fn in commands.items():
        sp = sub.add_parser(name)
        sp.set_defaults(func=fn)
        if name in {"export", "all"}:
            sp.add_argument("--max-cases", type=int, default=None, help="Debug limit for exported cases.")
            sp.add_argument("--benchmark-cases", type=int, default=600, help="Benchmark split size per MIMIC-IV scenario.")


    eicu_sp = sub.add_parser("build-eicu", help="Build eICU_Mortality from raw eICU v2.0 CSV files.")
    eicu_sp.add_argument("--eicu-root", default="/root/autodl-tmp/eicu-collaborative-research-database-2.0")
    eicu_sp.add_argument("--output-root", default="/root/autodl-tmp/MedTSdata/eICU")
    eicu_sp.add_argument("--target-cases", type=int, default=3600)
    eicu_sp.add_argument("--benchmark-cases", type=int, default=300)
    eicu_sp.add_argument("--pool-positive", type=int, default=2200)
    eicu_sp.add_argument("--pool-negative", type=int, default=5200)
    eicu_sp.set_defaults(func=cmd_build_eicu)

    pic_sp = sub.add_parser("build-pic", help="Build PIC_Mortality from raw PIC v1.1.0 CSV files.")
    pic_sp.add_argument("--pic-root", default="/root/autodl-tmp/paediatric-intensive-care-database-1.1.0/V1.1.0")
    pic_sp.add_argument("--output-root", default="/root/autodl-tmp/MedTSdata/PIC")
    pic_sp.add_argument("--target-cases", type=int, default=3642)
    pic_sp.add_argument("--benchmark-cases", type=int, default=300)
    pic_sp.set_defaults(func=cmd_build_pic)

    bsp = sub.add_parser("benchmark", help="Run or evaluate benchmark models.")
    bsub = bsp.add_subparsers(dest="benchmark_cmd", required=True)

    list_sp = bsub.add_parser("list-models")
    list_sp.add_argument("--models-root", default="/root/autodl-tmp/models")
    list_sp.set_defaults(func=cmd_benchmark)

    def add_run_options(sp):
        sp.add_argument("--data-root", default="/root/autodl-tmp/MedTSdata")
        sp.add_argument("--models-root", default="/root/autodl-tmp/models")
        sp.add_argument("--output-root", default=None)
        sp.add_argument("--run-id", default=None)
        sp.add_argument("--scenarios", nargs="*", choices=scenario_names(), default=None)
        sp.add_argument("--backend", choices=["hf", "vllm", "mock", "adapter"], default="hf")
        sp.add_argument("--max-cases", type=int, default=None, help="Debug limit per scenario.")
        sp.add_argument("--max-events", type=int, default=None, help="Optional visible event cap for static LLM prompts.")
        sp.add_argument("--max-new-tokens", type=int, default=768)
        sp.add_argument("--temperature", type=float, default=0.0)
        sp.add_argument("--top-p", type=float, default=0.9)
        sp.add_argument("--load-in-4bit", action="store_true")
        sp.add_argument("--batch-size", type=int, default=1, help="LLM mode batch size for batched backends.")
        sp.add_argument("--agent-max-steps", type=int, default=6)
        sp.add_argument("--tool-result-limit", type=int, default=80)
        sp.add_argument("--medtsagent-max-rounds", type=int, default=2, help="Dynamic MedTSAgent evidence-collection rounds; original agent mode ignores this.")
        sp.add_argument("--medtsagent-variant", choices=["full", "no_dynamic_branch", "no_temporal_summary", "no_disease_panels", "no_target_calibration"], default="full", help="MedTSAgent full workflow or ablation variant; ignored by llm/original agent modes.")

    run_sp = bsub.add_parser("run")
    run_sp.add_argument("--mode", required=True, choices=["llm", "agent", "medtsagent"])
    run_sp.add_argument("--model", required=True)
    run_sp.add_argument("--model-path", default=None, help="Optional explicit local model path; defaults to models-root/model.")
    add_run_options(run_sp)
    run_sp.set_defaults(func=cmd_benchmark)

    suite_sp = bsub.add_parser("run-suite", help="Run multiple models and modes.")
    suite_sp.add_argument("--models", nargs="+", required=True)
    suite_sp.add_argument("--modes", nargs="+", choices=["llm", "agent", "medtsagent"], default=["llm", "agent"])
    add_run_options(suite_sp)
    suite_sp.set_defaults(func=cmd_benchmark)

    eval_sp = bsub.add_parser("evaluate")
    eval_sp.add_argument("--data-root", default="/root/autodl-tmp/MedTSdata")
    eval_sp.add_argument("--result-dir", required=True)
    eval_sp.add_argument("--output-dir", default=None)
    eval_sp.set_defaults(func=cmd_benchmark)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()








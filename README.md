# MedTSBench and MedTSAgent

MedTSBench is a medical time-series benchmark for evaluating LLMs and agents on ICU deterioration prediction. It builds patient-timepoint JSONL cases from three credentialed raw databases, splits each task into `cases`, `benchmarkdata`, and `skillbankdata`, and evaluates direct LLM, tool-using Agent, and the proposed training-free `medtsagent` workflow.

## Benchmark Construction

Raw data are not included. Apply for access and download the original databases first:

| Source | Tasks | Link |
|---|---|---|
| MIMIC-IV v3.1 | `AKI`, `Shock`, `Respiratory_Failure`, `Sepsis_Deterioration` | https://physionet.org/content/mimiciv/3.1/ |
| eICU Collaborative Research Database v2.0 | `eICU_Mortality` | https://physionet.org/content/eicu-crd/2.0/ |
| Paediatric Intensive Care database v1.1.0 | `PIC_Mortality` | https://physionet.org/content/picdb/1.1.0/ |

Configure MIMIC-IV paths in `configs/paths.yaml`, then build all benchmark data:

```bash
conda env create -f environment.yml
conda activate medtsagent
pip install -e .
bash scripts/build_medtsbench.sh
```

Individual builders are also available:

```bash
medts all --benchmark-cases 600
medts build-eicu --eicu-root /path/to/eicu-collaborative-research-database-2.0 --output-root /path/to/MedTSdata/eICU
medts build-pic --pic-root /path/to/paediatric-intensive-care-database-1.1.0/V1.1.0 --output-root /path/to/MedTSdata/PIC
```

## Environment

Use `environment.yml` for the full reproducible environment. Minimal runtime dependencies are in `requirements.txt`; optional local model inference dependencies are in `requirements-inference.txt`.

```bash
pip install -r requirements.txt -e .
pip install -r requirements-inference.txt  # optional for local HF/vLLM inference
```

## Data Layout

Each builder writes the same split structure:

```text
<DATA_ROOT>/
  cases/<scenario_dir>/<Scenario>-cases.jsonl
  benchmarkdata/<scenario_dir>/<Scenario>-cases.jsonl
  skillbankdata/<scenario_dir>/<Scenario>-cases.jsonl
  results/
```

`benchmarkdata` is the held-out evaluation split. `skillbankdata` is reserved for case memory, skill construction, or non-test development. Do not expose `gold_label` or `gold_evidence` to models during prediction.

## Run Benchmarks

List local models:

```bash
medts benchmark list-models --models-root /root/autodl-tmp/models
```

Run direct LLM, original Agent, or MedTSAgent:

```bash
medts benchmark run \
  --mode llm \
  --model Qwen3-8B \
  --backend vllm \
  --data-root /root/autodl-tmp/MedTSdata \
  --models-root /root/autodl-tmp/models \
  --run-id qwen3_8b_llm

medts benchmark run \
  --mode agent \
  --model Qwen3-8B \
  --backend vllm \
  --data-root /root/autodl-tmp/MedTSdata \
  --models-root /root/autodl-tmp/models \
  --run-id qwen3_8b_agent

medts benchmark run \
  --mode medtsagent \
  --model Qwen3-8B \
  --backend vllm \
  --data-root /root/autodl-tmp/MedTSdata \
  --models-root /root/autodl-tmp/models \
  --run-id qwen3_8b_medtsagent
```

External validation runs use the corresponding data root and scenario:

```bash
medts benchmark run --mode medtsagent --model Qwen3-8B --backend vllm \
  --data-root /root/autodl-tmp/MedTSdata/eICU --scenarios eICU_Mortality

medts benchmark run --mode medtsagent --model Qwen3-8B --backend vllm \
  --data-root /root/autodl-tmp/MedTSdata/PIC --scenarios PIC_Mortality
```

## Evaluate Metrics

Generation and evaluation are decoupled. Recompute metrics from any result directory:

```bash
medts benchmark evaluate \
  --data-root /root/autodl-tmp/MedTSdata \
  --result-dir /root/autodl-tmp/MedTSdata/results/Qwen3-8B/medtsagent/qwen3_8b_medtsagent
```

Metrics include AUROC, AUPRC, accuracy, balanced accuracy, precision, F1, sensitivity, specificity, Brier score, evidence precision/recall/F1, format validity, tool-use statistics, and future-query attempts. Overall headline metrics are scenario-macro averages.

## MedTSAgent

`medtsagent` is a training-free dynamic workflow. It uses only visible observations before `current_time_hour`, never reads `gold_label`, `gold_evidence`, or prediction-window events, and produces the same prediction JSONL format as other modes.

Workflow summary:

1. Select disease-specific evidence panels.
2. Query visible vitals, labs, outputs, medications, procedures, or microbiology.
3. Convert raw events into temporal summaries and target-specific evidence state.
4. Ask the LLM whether more evidence is needed.
5. Optionally collect one dynamic branch of additional evidence.
6. Produce calibrated prediction JSON.

Ablations are supported through `--medtsagent-variant`:

```bash
bash scripts/run_medtsagent_ablation.sh Qwen3-8B qwen3_8b_ablation
```

Available variants: `full`, `no_dynamic_branch`, `no_temporal_summary`, `no_disease_panels`, `no_target_calibration`.

## JSONL Schema

Each case contains:

- `patient_profile`, `clinical_context`
- `observation_window`, `prediction_window`, `current_time_hour`
- `time_series.event_view`
- `available_tools`, `task_prompt`, `expected_output_schema`
- `gold_label`, `gold_evidence`, `metadata`

Model outputs are normalized to:

```json
{"case_id":"...","prediction":"yes/no","risk_score":0.0,"risk_level":"low/moderate/high","evidence":[],"reasoning":"...","next_check":[],"tool_calls":[]}
```

## Repository Structure

```text
configs/                 # paths, scenarios, variable mappings
medtsbench/build/        # MIMIC-IV benchmark construction
medtsbench/benchmark/    # runners, prompts, MedTSAgent, metrics
medtsbench/env/          # interactive tool environment
medtsbench/labels/       # MIMIC-IV task labels
tools/                   # eICU and PIC builders
scripts/                 # release entrypoint scripts
```

## Data Use

This repository contains code only. Derived data from MIMIC-IV, eICU, and PIC must be handled according to each PhysioNet data use agreement and should not be redistributed outside the permitted access-controlled setting.

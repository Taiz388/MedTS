#!/usr/bin/env bash
set -euo pipefail

# MIMIC-IV paths are read from configs/paths.yaml.
# eICU/PIC roots can be overridden at launch time.
DATA_ROOT=${DATA_ROOT:-/root/autodl-tmp/MedTSdata}
EICU_ROOT=${EICU_ROOT:-/root/autodl-tmp/eicu-collaborative-research-database-2.0}
PIC_ROOT=${PIC_ROOT:-/root/autodl-tmp/paediatric-intensive-care-database-1.1.0/V1.1.0}

medts all --benchmark-cases 600
medts build-eicu --eicu-root "${EICU_ROOT}" --output-root "${DATA_ROOT}/eICU" --benchmark-cases 300
medts build-pic --pic-root "${PIC_ROOT}" --output-root "${DATA_ROOT}/PIC" --benchmark-cases 300

#!/usr/bin/env bash
# Networks and descriptors of one dataset, for all 20 configurations (or one).
#
#   scripts/build_features.sh <dataset> <dataset folder> [configuration|all] [workers]
#
# <dataset> is atepp, maestro, asap, or any dataset with a data/samples/<dataset>.csv (see the README).
#
# Writes data/networks/nw_dict_<dataset>_<config>.pkl and data/input/<dataset>_network_<config>.csv.
# Already built pieces are skipped, so an interrupted run can be started again.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}

dataset=${1:?dataset: atepp, maestro, asap or one with data/samples/<dataset>.csv}
data_dir=${2:?the dataset folder, as downloaded (see the README)}
config=${3:-all}
workers=${4:-4}

echo "== $dataset: networks ($config)"
"$PYTHON" -m src.preprocess.build_networks --dataset "$dataset" --data_dir "$data_dir" --config "$config" \
    --max_workers "$workers"
echo "== $dataset: descriptors ($config)"
"$PYTHON" -m src.preprocess.extract_features --dataset "$dataset" --config "$config" --max_workers "$workers"

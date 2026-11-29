#!/usr/bin/env bash
# The paper's 180 runs end to end: descriptors, the 120 main runs and the 60 ablations, then the
# paper's tables.
#
#   scripts/run_paper.sh [--frozen] [--workers N] [--atepp DIR] [--maestro DIR] [--asap DIR]
#
# --frozen          evaluate with the published hyperparameters instead of tuning (no Optuna studies)
# --workers N       processes for building and extraction (default 4)
# --atepp/--maestro/--asap DIR
#                   build that dataset's features from its folder first; without it, its 20 feature
#                   files must already be in data/input. Datasets that are neither given nor built
#                   are skipped.
#
# Writes results/<campaign>_<time>/ per campaign and report_rerun/ (tables, tests and figure data of
# the rerun).
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}

frozen=""
workers=4
atepp_dir="" maestro_dir="" asap_dir=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --frozen) frozen="--frozen"; shift ;;
        --workers) workers=$2; shift 2 ;;
        --atepp) atepp_dir=$2; shift 2 ;;
        --maestro) maestro_dir=$2; shift 2 ;;
        --asap) asap_dir=$2; shift 2 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

start=$(mktemp "${TMPDIR:-/tmp}/run.XXXXXX")  # result folders newer than this belong to this run
datasets=""
for dataset in atepp maestro asap; do
    dir_variable="${dataset}_dir"
    if [[ -n "${!dir_variable}" ]]; then
        scripts/build_features.sh "$dataset" "${!dir_variable}" all "$workers"
    fi
    n_files=0  # the paper's 20 configurations; feature files of other configurations do not count
    for config in $("$PYTHON" -c 'from src.preprocess.utils import PAPER_CONFIGS; print(*PAPER_CONFIGS)'); do
        [[ -f "data/input/${dataset}_network_${config}.csv" ]] && n_files=$((n_files + 1))
    done
    if [[ "$n_files" -eq 20 ]]; then
        datasets="$datasets $dataset"
    else
        echo "== $dataset: skipped ($n_files of its 20 feature files in data/input)"
    fi
done

for dataset in $datasets; do
    for campaign in "composer_$dataset" "period_$dataset" "ablation_$dataset"; do
        scripts/run_campaign.sh "experiments/$campaign.yaml" $frozen
    done
done

folders=""
for folder in results/*/; do
    folder=${folder%/}
    if [[ "$folder" -nt "$start" && -f "$folder/res/sample_predictions_test.csv" ]]; then
        folders="$folders $folder"
    fi
done
rm -f "$start"
if [[ -z "$folders" ]]; then
    echo "no results written" >&2
    exit 1
fi
echo "== tables, tests and figure data of the rerun: report_rerun/"
"$PYTHON" -m scripts.report --results $folders --out report_rerun

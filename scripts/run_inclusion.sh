#!/usr/bin/env bash
# The inclusion study: 24 runs per dataset with only the selected descriptor families (README,
# "Inclusion study"), tuned and evaluated, then reported against the published full models.
#
#   scripts/run_inclusion.sh [atepp] [maestro] [asap]      (default: all three)
#
# Needs the 20 feature files of each dataset in data/input (scripts/build_features.sh, or the
# authors' files). Studies go to paramtune/inclusions/, results to results/301_Xgb_weighted_*,
# and the report to report_inclusion/.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}

datasets="${*:-atepp maestro asap}"

start=$(mktemp "${TMPDIR:-/tmp}/run.XXXXXX")  # result folders newer than this belong to this run
for dataset in $datasets; do
    scripts/run_campaign.sh "experiments/inclusion_$dataset.yaml"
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
echo "== inclusion runs against the published full models: report_inclusion/"
"$PYTHON" -m scripts.report --results $folders --with_published --out report_inclusion

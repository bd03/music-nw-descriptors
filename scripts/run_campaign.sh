#!/usr/bin/env bash
# Tuning and evaluation of one campaign file.
#
#   scripts/run_campaign.sh experiments/<campaign>.yaml [--frozen]
#
# --frozen: no tuning; the evaluation refits with the published hyperparameters (data/hyperparams.csv).
# Results go to results/<campaign>_<time>/. Studies that already exist are continued, not restarted.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}

campaign=${1:?a campaign file in experiments/}
frozen=${2:-}

if [[ "$frozen" == "--frozen" ]]; then
    echo "== $campaign: evaluation with the published hyperparameters"
    "$PYTHON" -m run.eval_study -f "$campaign" --hyperparams data/hyperparams.csv
else
    echo "== $campaign: tuning"
    "$PYTHON" -m run.run_hypopt -f "$campaign"
    echo "== $campaign: evaluation"
    "$PYTHON" -m run.eval_study -f "$campaign"
fi

#!/bin/bash
# Re-runs the ORIGINAL pipeline unchanged in an isolated copy (the repo's results/ and models/ are never written).
# Usage: bash run_reproduction.sh <REPO_ROOT> <WORK_DIR>      (same commands as used for REPRODUCTION.md)
set -u
REPO=$(readlink -f "$1"); W=$2; HERE=$(dirname "$(readlink -f "$0")")
rm -rf "$W"; mkdir -p "$W/results" "$W/models" "$W/data" "$W/logs"
cp -r "$REPO/scripts_and_models" "$REPO/src" "$W/"; ln -s "$REPO/data/DataCoSupplyChainDataset.csv" "$W/data/"
cd "$W"; export MPLBACKEND=Agg PYTHONHASHSEED=0
for s in scripts_and_models/[0-9]*.py; do                      # all scripts, numeric order, as committed
  b=$(basename "$s" .py); st=$(date +%s)
  timeout 3000 python3 "$s" > "logs/$b.log" 2>&1; rc=$?
  echo -e "$b\t$rc\t$(( $(date +%s)-st ))s" >> logs/status.tsv
done
# 24_sap_workflow_simulation.py POSTs to http://127.0.0.1:8000/predict, so it fails (rc=1) without the API;
# 34 depends on 24's output. Start the API from the same copy, rerun 24, then 29-34 in order, stop the API.
python3 -m uvicorn src.api.decision_api:app --port 8000 > logs/api.log 2>&1 & API=$!; sleep 8
python3 scripts_and_models/24_sap_workflow_simulation.py > logs/24_rerun.log 2>&1; echo "24_rerun rc=$?" >> logs/status.tsv
kill $API
for s in 29_results_visualization 30_paper_results_tables 31_paper_results_summary 32_paper_claims_validation 33_paper_claims_validation_v2 34_paper_final_results; do
  python3 scripts_and_models/$s.py > logs/${s}_rerun2.log 2>&1; echo "${s}_rerun2 rc=$?" >> logs/status.tsv
done
python3 -I "$HERE/compare_results.py" "$REPO/results" "$W/results" > "$HERE/compare_results_output.txt"
python3 -I "$HERE/verify_issues.py" "$REPO" "$W" "$HERE/verify_issues_output.json" > "$W/logs/verify.log" 2>&1

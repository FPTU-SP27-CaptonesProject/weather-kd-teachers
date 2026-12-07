#!/usr/bin/env bash
# Real run of Module 2 (Member 2): handoff-data-v4.yaml -> four YOLO26l teachers + KD caches -> handoff-teachers-v4.yaml.
#
#   ./scripts/run_real.sh --input-lock /workspace/handoffs/handoff-data-v4.yaml [--teacher all|benign|rain|fog|snow]
#                         [--profile rtx-4090] [--resume | --new-run] [--dry-run]
#
# --teacher X trains (or recovers) one teacher and stops; the transaction stays open.  Evaluation, calibration,
# KD caching, upload and the handoff run only once all four teachers are frozen (run again with --teacher all
# --resume).  --resume continues an interrupted teacher from its Ultralytics last.pt; frozen teachers are skipped.
WKD_MODULE=weather-kd-teachers
source "$(dirname "$0")/vast_common.sh"
TEACHER=all
ARGS=()
while [[ $# -gt 0 ]]; do
  if [[ "$1" == "--teacher" ]]; then TEACHER="$2"; shift 2; else ARGS+=("$1"); shift; fi
done
parse_common ${ARGS[@]+"${ARGS[@]}"}
[[ ${#INPUT_LOCKS[@]} -ge 1 ]] || die "--input-lock handoff-data-v4.yaml is required"
CONFIG="${WKD_CONFIG:-configs/teachers-v4.yaml}"
OUT="$WKD_ROOT/out/$(lock_id)"
mapfile -t A < <(common_py_args)
A+=(--output-path "$OUT")
RES=(); [[ $RESUME -eq 1 ]] && RES=(--resume)

if [[ $DRY_RUN -eq 1 ]]; then
  (cd "$REPO_DIR" && PY -m wkd_data.preflight --module teachers --config "$CONFIG" "${A[@]}") || true
  (cd "$REPO_DIR" && PY scripts/train_teachers.py --config "$CONFIG" "${A[@]}" --teacher "$TEACHER" --dry-run)
  exit 0
fi

# every invocation with the same input lock joins the same transaction (one per data revision)
[[ $NEW_RUN -eq 0 ]] && RESUME=1
txn_start "./scripts/run_real.sh $*"
step preflight          PY -m wkd_data.preflight --module teachers --config "$CONFIG" "${A[@]}"
step "train-$TEACHER"   PY scripts/train_teachers.py --config "$CONFIG" "${A[@]}" --teacher "$TEACHER" ${RES[@]+"${RES[@]}"}
FROZEN="$(PY -c 'import json,sys,os; p=sys.argv[1]; print(len(json.load(open(p))["teachers"]) if os.path.exists(p) else 0)' "$OUT/artifact/frozen_teachers.json")"
if [[ "$FROZEN" -lt 4 ]]; then
  log "$FROZEN/4 teachers frozen: train the others (--teacher ...), then: ./scripts/run_real.sh --input-lock ... --teacher all"
  exit 0
fi
step evaluate PY scripts/evaluate_teachers.py     --config "$CONFIG" "${A[@]}"
step cache    PY scripts/cache_teacher_targets.py --config "$CONFIG" "${A[@]}"
step upload   PY scripts/upload_artifacts.py      --config "$CONFIG" "${A[@]}"
step handoff  PY scripts/publish_handoff.py       --config "$CONFIG" "${A[@]}" --out "$OUT/handoff-teachers-v4.yaml"
copy_handoff "$OUT/handoff-teachers-v4.yaml"
txn_success

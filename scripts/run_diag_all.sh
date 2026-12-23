#!/usr/bin/env bash
# Diagnostic T_all (outside protocol v4; hub card E-005): T_all-nat and T_all-bal from the teachers-v6-ft init,
# evaluated like the teachers, then uploaded to output.repo_id/<diag_all.path_in_repo>/.  No caches, no handoff.
#
#   ./scripts/run_diag_all.sh --input-lock configs/input.v6-ft.local.yaml [--profile rtx-4090] [--resume | --new-run] [--dry-run]
#
# Config: WKD_CONFIG (default configs/teachers-v6-ft.yaml) + configs/diag-all-v6.yaml.  Output: $WKD_ROOT/out/<lock>-diag-all.
WKD_MODULE=weather-kd-teachers
source "$(dirname "$0")/vast_common.sh"
parse_common "$@"
CONFIG="${WKD_CONFIG:-configs/teachers-v6-ft.yaml}"
DIAG="configs/diag-all-v6.yaml"
[[ -f "$REPO_DIR/$CONFIG" && -f "$REPO_DIR/$DIAG" ]] || die "config not found: $CONFIG / $DIAG"
[[ ${#INPUT_LOCKS[@]} -ge 1 ]] || die "--input-lock is required"
OUT="$WKD_ROOT/out/$(lock_id)-diag-all"
mapfile -t A < <(common_py_args)
A+=(--overlay "$DIAG" --output-path "$OUT")
log "config $CONFIG + $DIAG -> $OUT"
if [[ $DRY_RUN -eq 1 ]]; then
  for m in nat bal; do (cd "$REPO_DIR" && PY scripts/train_diag_all.py --config "$CONFIG" "${A[@]}" --mode $m --dry-run); done
  exit 0
fi
[[ $NEW_RUN -eq 0 ]] && RESUME=1
RES=(); [[ $RESUME -eq 1 ]] && RES=(--resume)
txn_start "./scripts/run_diag_all.sh $*"
step preflight  PY -m wkd_data.preflight --module teachers --config "$CONFIG" "${A[@]}"
step train-nat  PY scripts/train_diag_all.py --config "$CONFIG" "${A[@]}" --mode nat ${RES[@]+"${RES[@]}"}
step train-bal  PY scripts/train_diag_all.py --config "$CONFIG" "${A[@]}" --mode bal ${RES[@]+"${RES[@]}"}
step upload     PY scripts/upload_diag_all.py --config "$CONFIG" "${A[@]}"
txn_success

#!/usr/bin/env bash
# Pre-flight for weather-kd-teachers: python/git/CUDA, HF_TOKEN (never printed), every pinned revision of the effective
# config, READ access to every input (release.json sha256 at the pinned Hub revision) and free disk.
# Starts nothing and downloads only metadata.  Exit code 1 if any line is [FAIL].
#
#   ./scripts/preflight.sh --input-lock /workspace/handoffs/handoff-data-v4.yaml [--profile rtx-4090] [--check-write REPO]
WKD_MODULE=weather-kd-teachers
source "$(dirname "$0")/vast_common.sh"
parse_common "$@"
mapfile -t PYARGS < <(common_py_args)
cd "$REPO_DIR"
PY -m wkd_data.preflight --module teachers --config "${WKD_CONFIG:-configs/teachers-v4.yaml}" "${PYARGS[@]}" ${EXTRA[@]+"${EXTRA[@]}"}

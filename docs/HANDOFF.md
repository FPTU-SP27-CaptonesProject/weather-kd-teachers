# Handoff contract of weather-kd-teachers (Module 2 — four YOLO26l teachers)

Artifacts move between members **only** through handoff manifests: small YAML files that pin a Hub repository at
an immutable commit, list checksums, and say `validated: true`. Local paths and shared folders are never used.
Schema: `wkd_data.handoff` (`wkd-handoff-v1`), identical in every repository.

## 1. Inputs

| Input | Artifact | Permission | How it enters the run |
|---|---|---|---|
| data release | `handoff-data-v4.yaml` from Member 1 | READ on the processed dataset repo | `--input-lock` |
| YOLO26l init | `yolo26l.pt` (Ultralytics asset) + sha256 | public | `set: teachers.pretrained_weights_sha256` |

A handoff is accepted only if its protocol is `weather-kd-protocol-v4`, its class map `bdd10-v1`, its Hub revision and producer commit are 40-hex commits (no `main`, branch or tag), its checksums are sha256 values, `validated` is true, and all handoffs passed together agree on the upstream revisions they were built from.

Check the inputs before renting a large GPU:

```bash
python -m wkd_data.handoff validate --input $WKD_HANDOFF_DIR/handoff-data-v4.yaml --remote
./scripts/preflight.sh --input-lock $WKD_HANDOFF_DIR/handoff-data-v4.yaml
```

`--remote` downloads `release.json` at the pinned revision and compares its sha256 (this also proves your token
can READ the input).

## 2. Output

* Artifact: `<HF_ORG>/weather-kd-teachers` (model) : `teachers-v4/`.
* Handoff: `handoff-teachers-v4.yaml`, written to `$WKD_HANDOFF_DIR/`, to the run folder, and uploaded next to the
  artifact.
* Receiver: weather-kd-distill (Member 4); weather-kd-experiments (Member 5) receives the same file.
* Checksums: the four checkpoints, `frozen_teachers.json`, `calibration.json`, the cross-weather matrix and every KD cache file (`T_*.npz`, `reliability.npz`, `index.json`).
* Published only after: all four checkpoints frozen with their sha256, identical recipe, and every `student_train` / `student_val` image id cached by all four teachers (`check_cache_coverage`).

Example:

```yaml
handoff_schema: wkd-handoff-v1
kind: teachers
protocol: weather-kd-protocol-v4
producer: weather-kd-teachers
producer_git_commit: <40-hex commit of this repository (clean checkout)>
class_map: bdd10-v1
artifact:
  repo_id: <repo>
  repo_type: model
  revision: <40-hex Hub commit of the upload>
  path: <path in repo>
  release_json_sha256: <sha256>
files_sha256:
  release.json: <sha256>
  ...
inputs:
  data: {kind: data, repo_id: ..., revision: <40-hex>, release_json_sha256: <sha256>, handoff_sha256: <sha256>}
created_at: <UTC timestamp>
validated: true
extra:
  teachers: {T_benign: <sha256>, T_rain: <sha256>, T_fog: <sha256>, T_snow: <sha256>}
  cache_manifests: [student_train, student_val]
```

## 3. Publish

`./scripts/run_real.sh` publishes the handoff as its last step. To publish (again) by hand from a clean checkout:

```bash
python scripts/publish_handoff.py --config <config> --input-lock ... --output-path $WKD_ROOT/out/<lock-id> 
python -m wkd_data.handoff validate --input $WKD_HANDOFF_DIR/handoff-teachers-v4.yaml --kind teachers --remote
```

Send the file (or its Hub URL) to the receiver. Never edit a published handoff: publish a new one.

# weather-kd-teachers — Module 2: four YOLO26l teachers and KD targets (protocol v4)

**Owner:** Member 2. Clone **only this repository**. You need one file from upstream:
`handoff-data-v4.yaml` from Member 1. Vast.ai details: [docs/VASTAI.md](docs/VASTAI.md).
Handoff contract: [docs/HANDOFF.md](docs/HANDOFF.md).

```text
Module 1 data-v4 ──handoff-data-v4.yaml──> [Module 2 teachers] ──handoff-teachers-v4.yaml──> Module 4 distill
                 └────────────────────────> Module 3 WeatherNet (runs in parallel, independent of you)
```

## 0. data-v6 (protocol v6)

`configs/teachers-v6.yaml` trains the same four YOLO26l teachers (same recipe as v4, equal-step budget) on
`releases/data-v6` (`data.profile: v6`): 2 classes (`Car`, `LargeVehicle`), real adverse-weather pools from
BDD100K + SODA10M + STF + MUSES, box-aware synthetic fog filling `teacher_fog_train`. Differences from v4:

- the release is checked with `DataRelease.check_profile(data.profile)`; class names and count come from the release;
- `teachers.budget.mode: equal_steps`: every teacher gets the same number of optimiser steps (default
  `train.epochs` epochs of the smallest teacher: 80 x ceil(2,790/16) = 14,000), so T_benign (16,000 images) runs
  14 epochs and T_rain 80. Warm-up and `close_mosaic` keep the smallest teacher's share; early stopping is off.
  The plan is written to `artifact/teacher_budget.csv` and each teacher's `budget` in `frozen_teachers.json`;
  `check_consistency` fails if the steps differ by more than one epoch. `equal_epochs` keeps the v4 behaviour;
- `teachers.augmentation` lists every Ultralytics 8.4.228 detection augmentation key (colour jitter, translate,
  scale, horizontal flip, mosaic on; rotation, vertical flip, mixup, cutmix, copy-paste off); the config is
  refused if a key is missing or a core one (hsv_s, hsv_v, translate, scale, fliplr, mosaic) is switched off;
- `teachers.balance.action: warn` (v6 pools are real-weather sized: T_benign 16,000 vs T_rain 2,790 train images);
- evaluation groups by `weather_protocol`; test manifests `test_{benign,rain,snow,fog}` (main table),
  `test_acdc_{fog,night,rain,snow}`, `test_bdd_undefined`, `test_compound_weather_real` (reported separately).

```
WKD_CONFIG=configs/teachers-v6.yaml ./scripts/run_real.sh --input-lock configs/input.local.yaml --dry-run
WKD_CONFIG=configs/teachers-v6.yaml ./scripts/run_real.sh --input-lock configs/input.local.yaml --teacher all
```
`configs/input.local.yaml` points `handoffs.data` at `handoff-data-v6.yaml` (Hub `releases/data-v6/`); the handoff
sets `data.revision` (tag `data-v6.1` = `bc455ef5`, real-fog train/val re-balanced; tag `data-v6` = `a10941cf` is the
superseded first release). The run writes `handoff-teachers-v6.yaml`.
Smoke tests still run on the v4 fixture (`configs/teachers-smoke.yaml`).

### teachers-v6-ft: start from the frozen teachers-v6 T_benign

`configs/teachers-v6-ft.yaml` re-trains the four teachers from the teachers-v6 `T_benign` checkpoint instead of
COCO: `T_benign` = T_benign trained on (control: more steps, same data), `T_rain` / `T_fog` / `T_snow` = T_benign
finetuned on that weather pool only. Same data, budget (14,000 steps), augmentation and evaluator as teachers-v6;
`lr0 0.001`, `warmup_epochs 1`. Output `teachers-v6-ft/` (never overwrites `teachers-v6/`), handoff
`handoff-teachers-v6-ft.yaml`, local output folder `out/<lock id>-v6-ft`.

- `teachers.init_from: {repo_id, revision, path, sha256}` (Hub, `revision` = commit sha) or `{path, sha256}` (local):
  downloaded with `HF_TOKEN`, refused unless its sha256 matches. Recorded as `init_checkpoint` in
  `frozen_teachers.json` and `release.json` (also an input artifact), and per teacher as `init_from` / `init_sha256`;
  `check_consistency` fails if the teachers start from different checkpoints. `teachers.arch` stays `yolo26l.pt`
  (architecture and COCO provenance of the chain).
- Fill the placeholders in `configs/input.local.yaml`:
  ```yaml
  set:
    teachers.init_from.repo_id: "<HF_ORG>/weather-kd-teachers"
    teachers.init_from.revision: "<teachers-v6 commit sha>"   # handoff-teachers-v6.yaml artifact.revision
    teachers.init_from.sha256: "<T_benign sha256>"            # teachers-v6 frozen_teachers.json
  ```
```
WKD_CONFIG=configs/teachers-v6-ft.yaml ./scripts/run_real.sh --input-lock configs/input.local.yaml --dry-run
WKD_CONFIG=configs/teachers-v6-ft.yaml ./scripts/run_real.sh --input-lock configs/input.local.yaml --teacher all
```

## 1. Purpose and scope

Trains, evaluates and freezes exactly **four single-condition teachers**, `T_benign`, `T_rain`, `T_fog` and
`T_snow`. All four are YOLO26l, trained from the same pinned COCO-pretrained `yolo26l.pt` with identical
arch, `imgsz`, class map and hyper-parameters. There is no universal teacher. The module then caches
reusable KD targets for the fixed student manifests.

| Teacher | Training data (teacher branch of data-v4 only, never rain+fog or snow+fog) |
|---|---|
| `T_benign` | `benign_teacher_source`, stratified over clear / partly cloudy / overcast |
| `T_rain` | `rain_teacher_source` (real rainy) |
| `T_fog` | `raw_fog_teacher_source` (real foggy) first, then depth fog of `clear_fog_teacher_source` up to the quota |
| `T_snow` | `snow_teacher_source` (real snowy) |

Stages:

1. **Export.** The `teacher_{benign,rain,fog,snow}_{train,val}` manifests become an Ultralytics dataset.
   `teacher_balance.csv` records the ratios; Module 1 already gave every teacher the quota `N = min(available)`.
2. **Train + freeze.** Each checkpoint is selected on its own val manifest, then frozen (sha256 in
   `frozen_teachers.json`). Once all four are frozen, the module checks that family, arch, resolution,
   classes, preprocessing and recipe are identical.
3. **Evaluate.** Every teacher on every protocol → `teacher_cross_weather.csv`: `bdd_test` per weather,
   `bdd_real_fog_test`, `synthetic_{rain,snow}_fog_test`, `acdc_fog_test` if built. Refused before freezing.
4. **Calibrate + cache.** Confidence → P(TP@0.5) per teacher, fitted on `student_val` only. KD targets
   (`wkd-cache-v3`) for **every** `student_train` / `student_val` row from all four teachers: boxes, full class
   vector, scores, calibrated quality, per-detection entropy and `box_quality`, plus six per-image
   reliability features. Caching runs only after the four teachers are frozen **and** evaluated.

Inference protocol `yolo26-end2end-topk-v1` (shared with the students, `wkd_data.detect_protocol`): one-to-one
head, no NMS, top-k anchors by max class score (≥ `conf_min`, ≤ `max_det`), shared letterbox.

**Out of scope:** WeatherNet, students, any change to data-v4 manifests.
**Licence:** Ultralytics is AGPL-3.0, so this repository is AGPL-3.0.

## 2. Inputs and permissions

| Input | Exact value | Permission |
|---|---|---|
| Data handoff | `handoff-data-v4.yaml` from Member 1 (processed repo + immutable revision + `release.json` sha256) | file |
| data-v4 release | `doancuavahk/weather-kd-bdd100k-acdc-processed` @ the revision in the handoff, `releases/data-v4` | HF READ |
| Teacher init | `yolo26l.pt`, sha256 = value in `protocol-v4.yaml` → `teachers.pretrained_weights_sha256` | public download |

Write both into `configs/input.local.yaml` (copy of [configs/input.example.yaml](configs/input.example.yaml),
git-ignored): the handoff path and the `yolo26l.pt` sha256, plus your output repo. Never edit the data
handoff; never point at another member's local folder.

## 3. Outputs and receivers

| Output | Where | Receiver |
|---|---|---|
| `checkpoints/T_{benign,rain,fog,snow}.pt`, `frozen_teachers.json`, `teacher_balance.csv`, `teacher_cross_weather.csv`, `calibration.json`, `teacher_targets/<data-v4@sha12>/<manifest>/{T_*.npz, reliability.npz, index.json}`, `release.json` | `output.repo_id` (model repo, WRITE) : `teachers-v4/` @ upload commit | — |
| `handoff-teachers-v4.yaml` (sha256 of each checkpoint and cache file, data revision it was built from) | `/workspace/handoffs/`, run folder, and next to the artifact on the Hub | **Member 4** (distill), later Member 5 |

## 4. Vast.ai prerequisites

* Your own Linux GPU instance (PyTorch CUDA template), SSH, persistent volume at `/workspace` —
  see [docs/VASTAI.md](docs/VASTAI.md). One GPU trains the teachers one after another.
* `HF_TOKEN` in the shell: READ on the processed data repo, WRITE on your output model repo.
* `WKD_GITHUB_ORG` exported: the bootstrap installs `weather-kd-data@v4.0.0` from it.

Environment (same matrix in every module README):

| Component | Version | Pinned in |
|---|---|---|
| Image | Vast.ai PyTorch (CUDA) template; record its digest in the root README | root README |
| Python | 3.10 – 3.12 | `bootstrap_vast.sh` |
| PyTorch / torchvision | ≥ 2.2, < 3 / ≥ 0.17 (template CUDA build) | `pyproject.toml` |
| Ultralytics | 8.4.228 (Modules 2, 4, 5) — checked at run time | `pyproject.toml` |
| huggingface_hub | ≥ 0.24, < 2 | `pyproject.toml` |
| transformers (depth) | ≥ 4.45, < 5 (Module 1 only) | `[depth]` extra |
| `wkd_data` | `weather-kd-data` tag `v4.0.0` | `requirements-org.txt` |

## 5. Quick start (empty instance)

```bash
export WKD_GITHUB_ORG=...                 # GitHub org of the team
export HF_TOKEN=...                       # this shell only, never in a file
mkdir -p /workspace/weather-kd-teachers && cd /workspace/weather-kd-teachers
git clone https://github.com/$WKD_GITHUB_ORG/weather-kd-teachers.git && cd weather-kd-teachers
git checkout v4.0.0                       # or the commit your team pinned
cp .env.example .env
./scripts/bootstrap_vast.sh               # venv, weather-kd-data@v4.0.0, ultralytics==8.4.228, import test
mkdir -p /workspace/handoffs && cp <received>/handoff-data-v4.yaml /workspace/handoffs/
cp configs/input.example.yaml configs/input.local.yaml && nano configs/input.local.yaml
```

## 6. Smoke test (before any real run)

```bash
./scripts/run_smoke.sh
```

Runs `pytest`, then `scripts/smoke_test.py`: builds the data-v4 toy fixture, trains the four teachers from
`yolo26n.yaml` (random init, allowed only in smoke) for 1 epoch at 160 px, and runs every stage. Its output is
flagged `is_smoke` and can never be uploaded or handed off. CPU is enough; no token needed.

## 7. Real run, checkpoint / resume, upload

```bash
./scripts/preflight.sh --input-lock configs/input.local.yaml          # handoff (protocol, revision, class map, read access), CUDA, pins
./scripts/run_real.sh  --input-lock configs/input.local.yaml --dry-run
./scripts/run_real.sh  --input-lock configs/input.local.yaml --teacher all [--profile rtx-4090]
```

Transaction (`/workspace/weather-kd-teachers/runs/<run-id>/run.json`, output in `out/<lock-id>/`):
`preflight` → `train-<teacher>` → `evaluate` → `cache` → `upload` → `handoff` → `SUCCESS`.
Every invocation with the same input lock joins the same transaction; a different data revision gets a new
output folder, so artifacts of two revisions are never mixed.

* **One teacher at a time / recovery:** `--teacher benign|rain|fog|snow` trains (or retrains a missing) single
  teacher and stops; frozen teachers are skipped. Evaluation, caching, upload and the handoff start only when
  all four are frozen: then run `--teacher all` again.
* **Resume:** after an interruption run the same command with `--resume`. The interrupted teacher continues
  from its Ultralytics `work/runs/<teacher>/weights/last.pt`; finished steps are skipped. Teacher predictions
  are memoised per teacher × manifest and re-used only if their sample ids match the manifest exactly, so a
  partial or corrupt cache file is rebuilt and nothing else is.
* `./scripts/status.sh` prints the open run, the last step, the frozen teachers and the resume command.
* `--profile rtx-4090` applies [configs/gpu-profiles/rtx-4090.yaml](configs/gpu-profiles/rtx-4090.yaml)
  (batch, workers, AMP). Its values are **not benchmarked**; record measured numbers there after the first run.

## 8. Verify and hand off

Before `handoff` is written, `publish_handoff.py` checks: four frozen checkpoints whose sha256 still match
`frozen_teachers.json`, all built from the data revision of the handoff; `teacher_cross_weather.csv` present;
cache coverage = every `student_train` / `student_val` image id × 4 teachers (+ reliability). Then:

```bash
python -m wkd_data.handoff validate --input /workspace/handoffs/handoff-teachers-v4.yaml --kind teachers --remote
```

Send `handoff-teachers-v4.yaml` to Member 4. Report teacher specialisation from `teacher_cross_weather.csv`
before anyone claims student gains: `T_benign` best on benign, `T_rain` on rain, `T_fog` on real/ACDC fog,
`T_snow` on snow.

## 9. Troubleshooting and safe cleanup

| Symptom | Fix |
|---|---|
| `input lock rejected: ...` | the data handoff is not validated, not protocol v4, or its revision is mutable: ask Member 1 for the published file |
| `ultralytics version mismatch` | `./scripts/bootstrap_vast.sh --recreate-env` (installs exactly 8.4.228) |
| `pretrained weights sha256 is not pinned` / `mismatch` | put the `protocol-v4.yaml` value of `yolo26l.pt` in `input.local.yaml` |
| `not a YOLO26 end-to-end detector` | v1 (YOLO11) checkpoints cannot be reused |
| `checkpoint changed after freezing` | never edit `artifact/checkpoints/`; retrain that teacher with `--teacher <name> --new-run` |
| `x/4 teachers frozen` and exit 0 | expected after `--teacher <one>`: train the rest, then `--teacher all` |

Cleanup: only after `SUCCESS` and the remote validation above, delete `out/<lock-id>/work/runs/` (Ultralytics
intermediate weights) and `out/<lock-id>/work/preds/`. Keep `artifact/` until Member 4 confirms the handoff.

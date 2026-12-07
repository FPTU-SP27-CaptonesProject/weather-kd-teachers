# Running weather-kd-teachers on Vast.ai (Module 2 — four YOLO26l teachers)

You (Member 2) run **only this repository** on **your own** instance and volume. Inputs arrive as handoff
files; outputs leave as a handoff file. No folder is shared with another member.

## 1. Choose an instance

* A Linux instance from the Vast.ai **PyTorch (CUDA)** template, reachable over **SSH** (Jupyter also works
  for a terminal). Teacher training is the heaviest GPU job of the pipeline (four YOLO26l models at 640 px). One GPU trains one teacher at a time.
* The scripts are tuned through `configs/gpu-profiles/<name>.yaml` (`--profile`, default `rtx-4090`). Its values
  are starting values, **not benchmarks**: training time, cost, maximum batch and minimum disk are not stated
  anywhere until they have been measured on a real run.
* Disk: Checkpoints, Ultralytics run folders, exported images/labels and the KD caches of `student_train` / `student_val`. Measure after the first teacher and set `disk.reserve_gb` in the profile.
* Docker-in-Docker is not available on Vast.ai: never `docker build` inside the instance. A custom template
  must be built beforehand and its image digest pinned in the root README.

## 2. Persistent volume

Attach a volume of your own and keep everything on it:

```text
/workspace/weather-kd-teachers/
├── weather-kd-teachers/        # git clone of this repository
├── .venv/           # created by bootstrap_vast.sh
├── hf-cache/        # HF_HOME (re-creatable)
├── torch-cache/     # TORCH_HOME (re-creatable)
├── runs/            # one folder per real-run transaction (run.json, logs, SUCCESS)
└── out/<lock-id>/   # outputs, one folder per set of input locks
/workspace/handoffs/ # handoff files you received and published
```

A **stopped** instance keeps its data and **is still billed for storage**; destroy it (after the handoff) to stop
the storage charge. Never hard-code the instance IP/port; take them from the Vast.ai console each time.

## 3. SSH and secrets

1. Add your SSH public key in the Vast.ai account, then connect with the command shown on the instance card.
2. In the shell (never in a file that is committed, never in an on-start script):
   `export HF_TOKEN=...` (READ on the inputs, WRITE only on this module's output repo); `export GITHUB_TOKEN=...`
   only if the code repositories are private and cloned over HTTPS.
3. `cp .env.example .env` and adjust the **paths** only.

## 4. Environment

| Component | Version used by the code | Where it is pinned |
|---|---|---|
| OS / image | Linux Vast.ai **PyTorch (CUDA)** template; record the image digest you used in the root README | root README |
| Python | 3.10 – 3.12 | `bootstrap_vast.sh` refuses others |
| PyTorch / torchvision | ≥ 2.2, < 3 / ≥ 0.17, CUDA build from the template (`--system-site-packages`) | `pyproject.toml` |
| Ultralytics | **8.4.228** exactly (Modules 2, 4, 5) | `pyproject.toml`, checked at run time |
| huggingface_hub | ≥ 0.24, < 2 | `weather-kd-data/pyproject.toml` |
| transformers (Module 1 depth only) | ≥ 4.45, < 5 | `weather-kd-data[depth]` |
| `wkd_data` toolkit | `weather-kd-data` tag **v4.0.0** | `requirements-org.txt` |

`./scripts/bootstrap_vast.sh` creates `.venv` with `--system-site-packages` (re-using the template's CUDA
PyTorch), installs this repository and runs an import test. It never overwrites `.venv`, `runs/` or `out/`;
`--recreate-env` rebuilds `.venv` only.

## 5. Stop / resume

Each teacher is frozen (checkpoint + sha256 in `frozen_teachers.json`) as soon as it finishes; frozen teachers are skipped. An interrupted teacher continues from its Ultralytics `last.pt` with `--resume`. To recover only one teacher: `./scripts/run_real.sh --input-lock ... --teacher fog --resume`. Raw predictions are memoised per teacher x manifest and re-used only if they cover exactly the manifest's image ids.

`./scripts/status.sh` prints every run, its input-lock hashes, its last step and the exact resume command.

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `PREFLIGHT FAILED` | fix every `[FAIL]` line; nothing was started |
| `unfinished run ... exists` | add `--resume` (same inputs) or `--new-run` (start over) |
| `started with different input locks` | the handoff changed: `--new-run`, never mix artifacts |
| `input lock rejected` | the handoff is mutable, of another protocol, not validated or inconsistent: ask its producer |
| `ultralytics version mismatch` | the environment must have `ultralytics==8.4.228` (re-run `bootstrap_vast.sh --recreate-env`). |
| `pretrained weights sha256 is not pinned` | put the sha256 of `yolo26l.pt` (= protocol-v4) in `configs/input.local.yaml`. |
| `teacher consistency check failed` | a teacher was trained with another batch/profile; retrain it with the same profile. |
| `checkpoint changed after freezing` | never edit `artifact/checkpoints/`; retrain that teacher. |

## 7. Cleanup (safe order)

After `SUCCESS` and a remote validation of `handoff-teachers-v4.yaml`, `$WKD_ROOT/out/<id>/work/` (Ultralytics runs, exported dataset, raw predictions) can be deleted. Keep `artifact/` until Member 4 confirmed the handoff.

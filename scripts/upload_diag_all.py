"""Bundle the diagnostic T_all-<mode> runs and upload them next to (never into) the protocol teachers.

    python scripts/upload_diag_all.py --config configs/teachers-v6-ft.yaml --overlay configs/diag-all-v6.yaml \\
        --overlay configs/gpu-profiles/rtx-4090.yaml --input-lock configs/input.v6-ft.local.yaml [--dry-run]

<output.path>/diag-all/bundle/ gets checkpoints/T_all-<mode>.pt, summary_T_all-<mode>.json and one
teacher_cross_weather.csv (rows of every mode, same columns as the protocol matrix), uploaded to
``output.repo_id`` under ``diag_all.path_in_repo``.  No tag, no handoff.
"""
import csv
import json
import shutil
import sys

from wkd_data.hub import upload_folder
from wkd_data.utils import sha256_file
from wkd_teachers.cli import parse
from wkd_teachers.diag_all import MODES
from wkd_teachers.pipeline import TeacherContext


def main() -> int:
    cfg = parse(__doc__)
    ctx = TeacherContext(cfg)
    root = ctx.out / "diag-all"
    bundle = root / "bundle"
    (bundle / "checkpoints").mkdir(parents=True, exist_ok=True)
    rows, fields, done = [], None, {}
    for mode in MODES:
        name = f"T_all-{mode}"
        d = root / name
        csv_path, ckpt, summ = d / f"{name}_cross_weather.csv", d / f"{name}.pt", d / "summary.json"
        if not (csv_path.exists() and ckpt.exists() and summ.exists()):
            raise SystemExit(f"{name}: missing checkpoint / summary / cross-weather csv in {d}")
        s = json.loads(summ.read_text(encoding="utf-8"))
        if sha256_file(ckpt) != s["sha256"]:
            raise SystemExit(f"{name}: checkpoint changed after training")
        shutil.copy2(ckpt, bundle / "checkpoints" / ckpt.name)
        shutil.copy2(summ, bundle / f"summary_{name}.json")
        with open(csv_path, newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            fields = fields or r.fieldnames
            rows += list(r)
        done[name] = s["sha256"]
    with open(bundle / "teacher_cross_weather.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    path = (cfg.get("diag_all") or {}).get("path_in_repo", "diag-v6-all")
    res = upload_folder(bundle, cfg["output"]["repo_id"], path, repo_type="model",
                        commit_message=f"diagnostic T_all {'/'.join(MODES)} (data {ctx.release.manifest_version})",
                        dry_run=cfg["dry_run"])
    (root / "upload_receipt.json").write_text(json.dumps({**res, "checkpoints": done}, indent=2), encoding="utf-8")
    print(f"diag T_all uploaded: {res['repo_id']}@{res['revision']} path={res['path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

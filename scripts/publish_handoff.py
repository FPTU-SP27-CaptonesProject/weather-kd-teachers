"""Publish handoff-teachers-v4.yaml for the UPLOADED teachers artifact (Member 2 -> Member 4).

    python scripts/publish_handoff.py --config configs/teachers-v4.yaml --input-lock /workspace/handoffs/handoff-data-v4.yaml

Re-checks before publishing: the four frozen checkpoints (sha256), identical recipe across teachers, and cache
coverage of every student_train / student_val image id x the four teachers.  Needs the upload receipt of
upload_artifacts.py and a clean git checkout.  The handoff records the sha256 of every checkpoint and cache file.
"""
import sys
from pathlib import Path

from wkd_data.handoff import handoff_name, HandoffError, publish_handoff
from wkd_data.utils import read_json
from wkd_teachers.cli import parse
from wkd_teachers.pipeline import TeacherContext, check_cache_coverage, verify_frozen


def _extra(ap):
    ap.add_argument("--out", help="local path of the handoff (default <output.path>/handoff-teachers-v4.yaml)")
    ap.add_argument("--no-upload", action="store_true")


def main() -> int:
    cfg = parse(__doc__, _extra)
    ctx = TeacherContext(cfg)
    frozen = verify_frozen(ctx)
    mv = ctx.release.manifest_version
    check_cache_coverage(ctx.artifact / "teacher_targets" / mv, {m: ctx.manifest(m) for m in cfg["cache"]["manifests"]},
                         num_classes=ctx.release.num_classes)
    receipt = ctx.out / "upload_receipt.json"
    if not receipt.exists():
        print(f"no upload receipt at {receipt}: run upload_artifacts.py first")
        return 2
    out = Path(cfg["_args"].get("out") or ctx.out / handoff_name("teachers", cfg["data"].get("profile", "v4")))
    try:
        h = publish_handoff(
            "teachers", ctx.artifact, read_json(receipt), cfg,
            ["release.json", "frozen_teachers.json", "calibration.json", "teacher_cross_weather.csv", "teacher_balance.csv",
             "checkpoints/*.pt", f"teacher_targets/{mv}/*/*"],
            out, extra={"teachers": {t: s["sha256"] for t, s in frozen["teachers"].items()},
                        "cache_manifests": cfg["cache"]["manifests"], "manifest_version": mv,
                        "smoke": bool(cfg.get("smoke"))},
            upload=not cfg["_args"].get("no_upload"), repo_dir=Path(__file__).resolve().parents[1])
    except HandoffError as e:
        print(f"handoff NOT published: {e}")
        return 2
    print(f"handoff written: {out}  ({h.get('_published_as', 'local only')})")
    print("give this file to the owner of weather-kd-distill (and weather-kd-experiments)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

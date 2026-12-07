"""Write teachers release.json and upload checkpoints, cross-weather matrix, calibration and target caches.

    python scripts/upload_artifacts.py --config configs/teachers-v4.yaml
Prints the commit SHA to pin as models.teachers_revision downstream.
"""
import sys

from wkd_data.hub import upload_folder
from wkd_data.utils import write_json
from wkd_teachers.cli import parse
from wkd_teachers.pipeline import TeacherContext, write_teachers_release


def main() -> int:
    cfg = parse(__doc__)
    ctx = TeacherContext(cfg)
    rel = write_teachers_release(ctx)
    if rel.get("is_smoke"):
        print("smoke artifacts are not uploaded")
        return 0
    res = upload_folder(ctx.artifact, cfg["output"]["repo_id"], cfg["artifact"]["path_in_repo"], repo_type="model",
                        commit_message=f"teachers {cfg['artifact']['version']} (data {ctx.release.manifest_version})",
                        tag=cfg["artifact"].get("tag"), dry_run=cfg["dry_run"])
    write_json(ctx.out / "upload_receipt.json", res)
    print(f"teachers uploaded: {res['repo_id']}@{res['revision']} path={res['path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

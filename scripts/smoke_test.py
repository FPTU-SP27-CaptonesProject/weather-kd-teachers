"""End-to-end smoke test on the offline fixture (tiny YOLO from scratch, 1 epoch, CPU OK).

    python scripts/smoke_test.py --config configs/teachers-smoke.yaml
"""
import sys
from pathlib import Path

from wkd_data.constants import TEACHERS
from wkd_data.caches import load_detection_cache, load_reliability
from wkd_data.fixtures import build_fixture_release
from wkd_teachers.cli import parse
from wkd_teachers.pipeline import (TeacherContext, cache_targets, check_cache_coverage, check_consistency,
                                   evaluate_teachers, export_and_train, write_teachers_release)


def main() -> int:
    cfg = parse(__doc__)
    mirror = Path(cfg["data"]["local_dir"])
    build_fixture_release(mirror)
    ctx = TeacherContext(cfg)
    export_and_train(ctx)
    check_consistency(ctx)
    csv_path = evaluate_teachers(ctx)
    root = cache_targets(ctx)
    rel = write_teachers_release(ctx)
    check_cache_coverage(root, {m: ctx.manifest(m) for m in cfg["cache"]["manifests"]},
                         num_classes=ctx.release.num_classes)
    for man in cfg["cache"]["manifests"]:
        rows = ctx.manifest(man)
        for t in ctx.teacher_names:
            c = load_detection_cache(root / man / f"{t}.npz")
            assert [str(s) for s in c.sample_ids] == [r["sample_id"] for r in rows], "cache != manifest"
            assert c.probs.shape[1] == 10
        rel_f = load_reliability(root / man / "reliability.npz")
        assert rel_f["features"].shape[:2] == (len(rows), len(TEACHERS))
    assert sorted(p.name for p in (ctx.artifact / "checkpoints").glob("*.pt")) == ["T_benign.pt", "T_fog.pt", "T_rain.pt", "T_snow.pt"]
    print(f"SMOKE OK: teachers={ctx.teacher_names} matrix={csv_path} targets={root} release={rel['artifact_type']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

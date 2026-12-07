"""Calibrate teacher confidences on validation data and cache KD targets for the fixed student manifests.

    python scripts/cache_teacher_targets.py --config configs/teachers-v4.yaml
"""
import sys

from wkd_teachers.cli import parse
from wkd_teachers.pipeline import TeacherContext, cache_targets


def main() -> int:
    cfg = parse(__doc__)
    print(cache_targets(TeacherContext(cfg)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

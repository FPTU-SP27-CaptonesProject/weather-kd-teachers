"""Check pins, write the teacher balance report, train T_benign / T_rain / T_fog / T_snow (YOLO26l, identical recipe), freeze.

    python scripts/train_teachers.py --config configs/teachers-v4.yaml [--teacher all|benign|rain|fog|snow] [--resume]

Teachers already frozen are skipped.  --resume continues an interrupted teacher from its Ultralytics last.pt.
The cross-teacher consistency check runs only once all four teachers are frozen.
"""
import json
import sys

from wkd_teachers.cli import parse
from wkd_data.constants import TEACHERS
from wkd_teachers.pipeline import TeacherContext, check_consistency, export_and_train


def _extra(ap):
    ap.add_argument("--teacher", nargs="+", default=None, help="all | benign rain fog snow (default all)")
    ap.add_argument("--resume", action="store_true", help="resume an interrupted teacher from its last.pt")


def main() -> int:
    cfg = parse(__doc__, _extra)
    a = cfg["_args"]
    if a.get("teacher"):
        cfg["teachers"]["only"] = a["teacher"]
    if a.get("resume"):
        cfg["teachers"]["resume"] = True
    ctx = TeacherContext(cfg)
    summary = export_and_train(ctx)
    if not cfg["dry_run"] and sorted(summary) == sorted(TEACHERS):
        print(json.dumps(check_consistency(ctx)))
        print(json.dumps({t: s["sha256"][:12] for t, s in summary.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

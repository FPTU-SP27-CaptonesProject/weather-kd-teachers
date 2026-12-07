"""Cross-weather evaluation of the frozen teachers (val protocols + locked real / synthetic-mix test protocols, optional ACDC fog).

    python scripts/evaluate_teachers.py --config configs/teachers-v4.yaml
"""
import sys

from wkd_teachers.cli import parse
from wkd_teachers.pipeline import TeacherContext, evaluate_teachers


def main() -> int:
    cfg = parse(__doc__)
    print(evaluate_teachers(TeacherContext(cfg)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

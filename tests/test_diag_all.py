"""Diagnostic T_all (wkd_teachers.diag_all): step budget, warm-up in steps, balanced list."""
import collections
from pathlib import Path

import pytest

from wkd_data.config import deep_merge, load_yaml
from wkd_teachers.diag_all import balanced_list, diag_plan
from wkd_teachers.pipeline import validate_teacher_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
# data-v6.1 teacher train sets (hub card E-003 budget table)
V61 = {"teacher_benign_train": 16000, "teacher_rain_train": 2790, "teacher_fog_train": 4037, "teacher_snow_train": 3897}
KW = dict(batch=16, steps=14000, warmup_steps=1000, close_share=10 / 80)


def test_nat_is_the_natural_union_with_the_teacher_step_budget():
    p = diag_plan(V61, "nat", **KW)
    assert p["images_per_epoch"] == 26724 and p["batches_per_epoch"] == 1671
    assert p["epochs"] == 8 and p["steps"] == 13368            # round(14000 / 1671) epochs, as budget_plan
    assert set(p["passes_per_image"].values()) == {8.0}         # every image equally often
    assert p["share_of_draws"]["teacher_benign_train"] == pytest.approx(16000 / 26724, abs=1e-4)


def test_bal_gives_every_set_a_quarter_of_the_steps():
    p = diag_plan(V61, "bal", bal_epochs=3, **KW)
    assert p["per_set_per_epoch"] == 18667 and p["images_per_epoch"] == 74668
    assert p["batches_per_epoch"] == 4667 and p["steps"] == 14001
    assert set(p["share_of_draws"].values()) == {0.25}
    assert p["passes_per_image"]["teacher_rain_train"] == pytest.approx(20.07, abs=0.01)


@pytest.mark.parametrize("mode", ["nat", "bal"])
def test_warm_up_is_the_same_number_of_steps_in_both_modes(mode):
    p = diag_plan(V61, mode, bal_epochs=3, **KW)
    assert p["overrides"]["warmup_epochs"] * p["batches_per_epoch"] == pytest.approx(1000, abs=1)
    assert p["overrides"]["patience"] == 0
    assert p["overrides"]["close_mosaic"] >= 1


def test_plan_rejects_bad_input():
    with pytest.raises(ValueError):
        diag_plan(V61, "all", **KW)
    with pytest.raises(ValueError):
        diag_plan({**V61, "teacher_rain_train": 0}, "nat", **KW)


def test_balanced_list_is_stratified_and_deterministic():
    paths = {"a": [f"a{i}" for i in range(10)], "b": [f"b{i}" for i in range(3)], "c": [f"c{i}" for i in range(25)]}
    lst = balanced_list(paths, 12, seed=2027)
    assert lst == balanced_list(paths, 12, seed=2027)
    assert lst != balanced_list(paths, 12, seed=1)
    by_set = collections.Counter(p[0] for p in lst)
    assert by_set == {"a": 12, "b": 12, "c": 12}
    counts = collections.Counter(lst)
    assert {counts[p] for p in paths["a"]} == {1, 2}            # floor(12/10) or one more, never 0 or 3
    assert {counts[p] for p in paths["b"]} == {4}
    assert all(counts[p] <= 1 for p in paths["c"]) and len([p for p in paths["c"] if p in counts]) == 12


def test_diag_overlay_keeps_the_protocol_teacher_config_valid():
    cfg = deep_merge(load_yaml(CONFIGS / "teachers-v6-ft.yaml"), load_yaml(CONFIGS / "diag-all-v6.yaml"))
    validate_teacher_config(cfg)                                  # diag_all lives outside `teachers`
    assert cfg["diag_all"]["steps"] == cfg["teachers"]["budget"]["steps"] == 14000
    assert cfg["diag_all"]["path_in_repo"] not in {cfg["artifact"]["path_in_repo"], "teachers-v6"}

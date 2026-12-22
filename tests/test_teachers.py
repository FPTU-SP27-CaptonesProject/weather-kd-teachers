import copy
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from wkd_data.caches import load_detection_cache, save_detection_cache, save_reliability
from wkd_data.config import load_yaml
from wkd_data.constants import TEACHERS
from wkd_data.utils import sha256_file, write_json
from wkd_teachers.calibration import (
    RELIABILITY_FEATURES,
    apply_platt,
    calibrate_teacher,
    fit_platt,
    match_tp,
    reliability_features,
)
from wkd_teachers.pipeline import (
    ConfigError,
    check_cache_coverage,
    check_pretrained_weights,
    validate_teacher_config,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _det(boxes, labels, scores, nc=10):
    probs = np.zeros((len(labels), nc), np.float32)
    for i, (c, s) in enumerate(zip(labels, scores)):
        probs[i, c] = s
    return {"boxes": np.asarray(boxes, np.float32).reshape(-1, 4), "labels": np.asarray(labels, np.int64),
            "scores": np.asarray(scores, np.float32), "probs": probs, "quality": np.asarray(scores, np.float32),
            "box_quality": np.full(len(labels), 0.8, np.float32)}


# ------------------------------------------------------------------ calibration
def test_match_tp_is_class_aware():
    d = _det([[0, 0, 10, 10], [0, 0, 10, 10]], [1, 2], [0.9, 0.8])
    assert match_tp(d, [[0, 0, 10, 10]], [2]).tolist() == [False, True]


def test_platt_recovers_calibration():
    rng = np.random.default_rng(0)
    s = rng.uniform(0.01, 0.99, 5000)
    true_p = 1 / (1 + np.exp(-(2.0 * np.log(s / (1 - s)) - 1.0)))
    y = rng.uniform(size=s.size) < true_p
    cal = fit_platt(s, y)
    assert cal["fitted"] and cal["a"] == pytest.approx(2.0, abs=0.2) and cal["b"] == pytest.approx(-1.0, abs=0.2)
    assert np.all((apply_platt(s, cal) > 0) & (apply_platt(s, cal) < 1))


def test_calibrate_teacher_reports_ece():
    rows = [{"boxes": [[0, 0, 10, 10]], "labels": [0]} for _ in range(30)]
    preds = [_det([[0, 0, 10, 10], [50, 50, 60, 60]], [0, 0], [0.9, 0.6]) for _ in range(30)]
    cal = calibrate_teacher(preds, rows)
    assert cal["fitted"] and cal["ece_after"] <= cal["ece_before"] + 1e-6


def test_reliability_features():
    a = _det([[0, 0, 10, 10], [20, 20, 30, 30]], [0, 1], [0.9, 0.8])
    b = _det([[0, 0, 10, 10]], [0], [0.7])
    c = _det([], [], [])
    f = reliability_features([a, b, c])
    assert f.shape == (3, len(RELIABILITY_FEATURES))
    assert f[0, 3] == pytest.approx((0.5 + 0.0) / 2)
    assert f[1, 3] == pytest.approx((1.0 + 0.0) / 2)
    assert f[2, 4] == 0 and f[2, 2] == 1.0
    assert f[0, 5] == pytest.approx(0.8) and f[2, 5] == 0


# ------------------------------------------------------------------ YOLO26 adapter
def _yolo26n(nc=10):
    from ultralytics.nn.tasks import DetectionModel

    torch.manual_seed(0)
    return DetectionModel("yolo26n.yaml", nc=nc, verbose=False).eval()


def test_yolo26_cache_has_10_class_scores(tmp_path):
    from wkd_teachers.predict import TeacherPredictor

    pred = TeacherPredictor(None, input_size=160, device="cpu", half=False, conf_min=0.0, max_det=20, model=_yolo26n())
    out = pred.predict_arrays([np.full((90, 160, 3), 120, np.uint8), np.zeros((200, 100, 3), np.uint8)])
    for d, (h, w) in zip(out, [(90, 160), (200, 100)]):
        assert d["probs"].shape == (20, 10) and len(d["boxes"]) == 20
        assert np.all(np.diff(d["scores"]) <= 1e-7)                     # sorted by score, no NMS
        np.testing.assert_allclose(d["scores"], d["probs"].max(1), rtol=1e-6)
        assert np.all((d["box_quality"] >= 0) & (d["box_quality"] <= 1))
        assert d["boxes"][:, [0, 2]].min() >= -1e-3 and d["boxes"][:, [0, 2]].max() <= w + 1e-3
        assert d["boxes"][:, [1, 3]].min() >= -1e-3 and d["boxes"][:, [1, 3]].max() <= h + 1e-3
        d["quality"] = d["scores"]
    save_detection_cache(tmp_path / "T_rain.npz", ["a", "b"], out)
    c = load_detection_cache(tmp_path / "T_rain.npz")
    assert c.probs.shape[1] == 10 and c.get("b")["box_quality"].shape == (20,)
    # plan 4.3: teacher id, image ids, boxes, class scores, confidence, uncertainty and inference protocol
    assert c.teacher_id == "T_rain" and c.inference_protocol == "yolo26-end2end-topk-v1"
    assert list(map(str, c.sample_ids)) == ["a", "b"]
    ent = c.get("b")["entropy"]
    assert ent.shape == (20,) and np.all((ent >= 0) & (ent <= 1 + 1e-3))


def test_non_yolo26_models_are_rejected():
    from ultralytics.nn.tasks import DetectionModel

    from wkd_teachers.predict import TeacherPredictor

    yolo11 = DetectionModel("yolo11n.yaml", nc=10, verbose=False)
    with pytest.raises(RuntimeError, match="YOLO26"):
        TeacherPredictor(None, input_size=160, device="cpu", half=False, model=yolo11)


# ------------------------------------------------------------------ protocol checks
def _cfg():
    return load_yaml(CONFIGS / "teachers-v4.yaml")


def test_exactly_four_teacher_artifacts():
    cfg = _cfg()
    validate_teacher_config(cfg)
    assert cfg["teachers"]["names"] == TEACHERS == ["T_benign", "T_rain", "T_fog", "T_snow"]
    for mutate in (
        lambda c: c["teachers"].__setitem__("names", ["T_all", "T_benign", "T_rain", "T_fog", "T_snow"]),
        lambda c: c["teachers"].__setitem__("names", ["T_rain", "T_fog", "T_snow"]),
        lambda c: c["teachers"].__setitem__("all", {"manifest": "teacher_all"}),
        lambda c: c["teachers"]["manifests"].__setitem__("T_all", "teacher_all"),
        lambda c: c["teachers"].__setitem__("arch", "yolo11l.pt"),
        lambda c: c["cache"].__setitem__("manifests", ["student_train"]),
    ):
        bad = copy.deepcopy(cfg)
        mutate(bad)
        with pytest.raises(ConfigError):
            validate_teacher_config(bad)
    smoke = load_yaml(CONFIGS / "teachers-smoke.yaml")
    validate_teacher_config(smoke)


def _write_cache(root, man, ids, teachers=TEACHERS):
    for t in teachers:
        save_detection_cache(root / man / f"{t}.npz", ids, [_det([[0, 0, 5, 5]], [1], [0.5]) for _ in ids])
    save_reliability(root / man / "reliability.npz", ids, np.zeros((len(ids), len(teachers), 6)), list(teachers),
                     RELIABILITY_FEATURES)
    write_json(root / man / "index.json", {"teachers": list(teachers)})


def test_teacher_cache_covers_student_train_and_student_val(tmp_path):
    rows = {"student_train": [{"sample_id": f"s{i}"} for i in range(5)],
            "student_val": [{"sample_id": f"v{i}"} for i in range(3)]}
    for man, rs in rows.items():
        _write_cache(tmp_path / "ok", man, [r["sample_id"] for r in rs])
    check_cache_coverage(tmp_path / "ok", rows)
    _write_cache(tmp_path / "short", "student_train", ["s0", "s1", "s2", "s3"])
    _write_cache(tmp_path / "short", "student_val", ["v0", "v1", "v2"])
    with pytest.raises(RuntimeError, match="exactly"):
        check_cache_coverage(tmp_path / "short", rows)
    four = ["T_all", *TEACHERS]
    _write_cache(tmp_path / "four", "student_train", [r["sample_id"] for r in rows["student_train"]], four)
    with pytest.raises(RuntimeError):
        check_cache_coverage(tmp_path / "four", {"student_train": rows["student_train"]})


def test_pretrained_weight_sha_matches_protocol(tmp_path):
    w = tmp_path / "yolo26l.pt"
    w.write_bytes(b"pretend weights")
    sha = sha256_file(w)
    assert check_pretrained_weights(str(w), sha)["verified"]
    with pytest.raises(ConfigError, match="sha256"):
        check_pretrained_weights(str(w), "0" * 64)
    with pytest.raises(ConfigError, match="not pinned"):
        check_pretrained_weights(str(w), "<yolo26l.pt-sha256>")
    assert not check_pretrained_weights(str(w), None, smoke=True)["verified"]
    with pytest.raises(ConfigError):
        check_pretrained_weights("yolo26n.yaml", None, smoke=False)
    cfg = _cfg()
    assert cfg["teachers"]["arch"] == "yolo26l.pt" and "pretrained_weights_sha256" in cfg["teachers"]


def test_shared_protocol_decode_matches_ultralytics_end2end():
    from wkd_data.detect_protocol import decode_branch

    from wkd_teachers.predict import raw_branches

    m = _yolo26n()
    for p in m.parameters():
        p.data += 0.01 * torch.randn_like(p)
    head = m.model[-1]
    head.end2end = True
    with torch.no_grad():
        br = raw_branches(m, torch.rand(2, 3, 160, 192))
        ours = decode_branch(br["one2one"], head.stride.tolist(), int(head.reg_max))
        ref = head._inference(br["one2one"]).permute(0, 2, 1)
    torch.testing.assert_close(ours["boxes"], ref[..., :4])
    torch.testing.assert_close(ours["logits"].sigmoid(), ref[..., 4:])


def test_select_teachers_for_single_teacher_recovery():
    from wkd_teachers.pipeline import select_teachers

    assert select_teachers(None) == select_teachers("all") == select_teachers(["all"]) == TEACHERS
    assert select_teachers(["rain"]) == ["T_rain"] and select_teachers(["T_fog", "snow"]) == ["T_fog", "T_snow"]
    with pytest.raises(ValueError):
        select_teachers(["clear"])


# ------------------------------------------------------------------ budget + augmentation (teachers-v6)
V6_SIZES = {"T_benign": 16000, "T_rain": 2790, "T_fog": 3986, "T_snow": 3899}  # data-v6 teacher_*_train


def _v6_teachers():
    return yaml.safe_load((CONFIGS / "teachers-v6.yaml").read_text(encoding="utf-8"))["teachers"]


def test_equal_steps_gives_every_teacher_the_same_optimiser_steps():
    from wkd_teachers.pipeline import budget_plan

    plan = budget_plan(V6_SIZES, _v6_teachers())
    assert plan["T_rain"]["epochs"] == 80 and plan["T_rain"]["reference_teacher"] == "T_rain"
    assert {t: p["target_steps"] for t, p in plan.items()} == dict.fromkeys(V6_SIZES, 80 * 175)
    assert plan["T_benign"]["epochs"] == 14 and plan["T_benign"]["steps"] == 14000
    spread = max(p["steps"] for p in plan.values()) - min(p["steps"] for p in plan.values())
    assert spread <= max(p["batches_per_epoch"] for p in plan.values())
    for p in plan.values():  # warm-up and close_mosaic keep the reference share; no early stop before the budget
        o = p["overrides"]
        assert abs(o["warmup_epochs"] * p["batches_per_epoch"] - 3 * 175) < 1
        assert o["patience"] == 0 and 1 <= o["close_mosaic"] <= o["epochs"]
    assert plan["T_rain"]["overrides"]["close_mosaic"] == 10 and plan["T_benign"]["overrides"]["close_mosaic"] == 2


def test_equal_epochs_keeps_v4_behaviour():
    from wkd_teachers.pipeline import budget_plan

    tcfg = yaml.safe_load((CONFIGS / "teachers-v4.yaml").read_text(encoding="utf-8"))["teachers"]
    plan = budget_plan(V6_SIZES, tcfg)
    assert all(p["overrides"] == {} and p["epochs"] == tcfg["train"]["epochs"] for p in plan.values())
    explicit = budget_plan(V6_SIZES, {**_v6_teachers(), "budget": {"mode": "equal_steps", "steps": 5000}})
    assert explicit["T_benign"]["epochs"] == 5 and explicit["T_rain"]["epochs"] == round(5000 / 175)


def test_v6_augmentation_is_written_out_and_switched_on():
    from wkd_teachers.pipeline import AUGMENTATION_KEYS, check_augmentation

    aug = check_augmentation(_v6_teachers()["augmentation"])
    assert set(aug) == set(AUGMENTATION_KEYS)
    assert aug["mosaic"] > 0 and aug["hsv_v"] > 0 and aug["scale"] > 0 and aug["fliplr"] > 0
    with pytest.raises(ConfigError, match="missing"):
        check_augmentation({k: v for k, v in aug.items() if k != "hsv_v"})
    with pytest.raises(ConfigError, match="switched off"):
        check_augmentation({**aug, "mosaic": 0.0})
    with pytest.raises(ConfigError, match="unknown"):
        check_augmentation({**aug, "blur": 0.1})


def test_v6_config_requires_augmentation_and_known_budget_mode():
    cfg = load_yaml(CONFIGS / "teachers-v6.yaml")
    validate_teacher_config(cfg)
    no_aug = copy.deepcopy(cfg)
    no_aug["teachers"].pop("augmentation")
    with pytest.raises(ConfigError, match="augmentation"):
        validate_teacher_config(no_aug)
    bad = copy.deepcopy(cfg)
    bad["teachers"]["budget"] = {"mode": "equal_compute"}
    with pytest.raises(ConfigError, match="budget.mode"):
        validate_teacher_config(bad)


# ------------------------------------------------------------------ teachers-v6-ft (init from a frozen teacher)
def test_v6_ft_config_starts_every_teacher_from_a_pinned_checkpoint():
    from wkd_teachers.pipeline import budget_plan

    cfg = load_yaml(CONFIGS / "teachers-v6-ft.yaml")
    validate_teacher_config(cfg)  # placeholders pass the shape check; pins are checked before training
    t = cfg["teachers"]
    assert t["init_from"]["path"] == "teachers-v6/checkpoints/T_benign.pt"
    assert cfg["artifact"]["path_in_repo"] == "teachers-v6-ft" and cfg["artifact"]["version"] == "v6-ft"
    assert t["train"]["lr0"] == 0.001 and t["arch"] == "yolo26l.pt"
    plan = budget_plan(V6_SIZES, t)
    assert {p["target_steps"] for p in plan.values()} == {14000}
    assert plan["T_benign"]["epochs"] == 14 and plan["T_rain"]["epochs"] == 80
    for p in plan.values():  # 1 warm-up epoch of the smallest teacher = 175 steps for every teacher
        assert abs(p["overrides"]["warmup_epochs"] * p["batches_per_epoch"] - 175) < 1
    v6 = {k: v for k, v in load_yaml(CONFIGS / "teachers-v6.yaml")["teachers"].items() if k not in ("train", "budget")}
    assert {k: v for k, v in t.items() if k not in ("train", "budget", "init_from")} == v6  # same recipe otherwise
    bad = copy.deepcopy(cfg)
    bad["teachers"]["init_from"] = {"repo_id": "org/x"}
    with pytest.raises(ConfigError, match="init_from"):
        validate_teacher_config(bad)


def test_init_checkpoint_sha_and_revision_are_pinned(tmp_path):
    from wkd_teachers.pipeline import check_init_from, init_label, resolve_init_checkpoint

    ck = tmp_path / "T_benign.pt"
    ck.write_bytes(b"pretend teacher")
    sha = sha256_file(ck)
    assert resolve_init_checkpoint({"arch": "yolo26l.pt"}) is None
    got = resolve_init_checkpoint({"init_from": {"path": str(ck), "sha256": sha}})
    assert got["verified"] and got["local_path"] == str(ck) and got["sha256"] == sha
    assert init_label(got, "yolo26l.pt") == str(ck) and init_label(None, "yolo26l.pt") == "yolo26l.pt"
    with pytest.raises(ConfigError, match="sha256"):
        resolve_init_checkpoint({"init_from": {"path": str(ck), "sha256": "0" * 64}})
    with pytest.raises(ConfigError, match="not pinned"):
        resolve_init_checkpoint({"init_from": {"path": str(ck), "sha256": "<T_benign-sha256>"}})
    hub = {"repo_id": "org/weather-kd-teachers", "path": "teachers-v6/checkpoints/T_benign.pt", "sha256": sha}
    with pytest.raises(ConfigError, match="commit sha"):
        check_init_from({**hub, "revision": "main"})
    rev = "a" * 40
    dry = resolve_init_checkpoint({"init_from": {**hub, "revision": rev}}, download=False)
    assert not dry["verified"] and dry["local_path"] is None and dry["repo_type"] == "model"
    assert init_label(dry, "yolo26l.pt") == f"hf:org/weather-kd-teachers@{rev}/teachers-v6/checkpoints/T_benign.pt"

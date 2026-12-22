"""Teacher stages (protocol v4): checks → balance report → train → freeze → evaluate → calibrate + cache → release.

Exactly four YOLO26l teachers, each trained from the same pinned checkpoint (the COCO-pretrained ``teachers.arch``,
or a frozen teacher given by ``teachers.init_from``) with identical architecture, input size, class map, optimiser,
budget and augmentation policy:

    T_benign <- teacher_benign_train  T_rain <- teacher_rain_train      T_fog <- teacher_fog_train      T_snow <- teacher_snow_train
"""
from __future__ import annotations

import collections
import csv
import logging
import math
import os
import shutil
from pathlib import Path

import numpy as np

from wkd_data.caches import (
    CACHE_FORMAT_VERSION,
    DetectionCache,
    load_detection_cache,
    load_reliability,
    save_detection_cache,
    save_reliability,
)
from wkd_data.config import config_sha256
from wkd_data.detect_protocol import DETECTOR_FAMILY, INFERENCE_PROTOCOL, WeightsError, check_pretrained_weights
from wkd_data.constants import CLASSES, TEACHERS, profile as data_profile
from wkd_data.metrics import evaluate_grouped, flatten_metrics
from wkd_data.reader import DataRelease
from wkd_data.release import build_release, input_artifact, package_versions, write_release
from wkd_data.utils import is_commit_sha, read_json, sha256_file, write_json

from .calibration import RELIABILITY_FEATURES, apply_platt, calibrate_teacher, reliability_features
from .predict import is_yolo26
from .yolo_data import YoloExport

LOG = logging.getLogger("wkd.teachers")
TEACHER_MANIFESTS = {"T_benign": "teacher_benign", "T_rain": "teacher_rain", "T_fog": "teacher_fog", "T_snow": "teacher_snow"}
REQUIRED_CACHE_MANIFESTS = ["student_train", "student_val"]
TEST_PREFIXES = ("bdd_test", "bdd_real_fog_test", "acdc", "synthetic_", "undefined_weather", "test_")  # v4 + v6


ConfigError = WeightsError  # protocol violations in the config or the pinned inputs

# Ultralytics detection augmentation (8.4.228 default.yaml). teachers.augmentation must list every key (v6), so the
# policy is written in the config, not inherited silently from the library defaults.
AUGMENTATION_KEYS = ("hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective", "flipud",
                     "fliplr", "bgr", "mosaic", "mixup", "cutmix", "copy_paste")
AUGMENTATION_MIN_ACTIVE = ("hsv_s", "hsv_v", "translate", "scale", "fliplr", "mosaic")  # must all be > 0 (v6)
BUDGET_MODES = ("equal_epochs", "equal_steps")
BUDGET_SCALED_ARGS = ("epochs", "warmup_epochs", "close_mosaic", "patience")  # per teacher under equal_steps


# ------------------------------------------------------------------ static checks
def validate_teacher_config(cfg: dict) -> None:
    """Protocol v4: exactly four teachers (T_benign/T_rain/T_fog/T_snow), YOLO26 family, caches for student_train + student_val."""
    t = cfg["teachers"]
    names = list(t.get("names", []))
    if names != TEACHERS:
        raise ConfigError(f"teachers.names must be exactly {TEACHERS}, got {names}")
    if "all" in t or "T_all" in str(t.get("manifests", {})) or any("teacher_all" in str(v) for v in t.values()):
        raise ConfigError("protocol v4 has no universal teacher: remove T_all / teacher_all")
    if dict(t.get("manifests", {})) != TEACHER_MANIFESTS:
        raise ConfigError(f"teachers.manifests must be {TEACHER_MANIFESTS}")
    if t.get("family") != DETECTOR_FAMILY or "yolo26" not in str(t.get("arch", "")).lower():
        raise ConfigError(f"teachers must be {DETECTOR_FAMILY} (arch yolo26*), got {t.get('family')} / {t.get('arch')}")
    if not cfg.get("smoke") and str(t["arch"]).lower() != "yolo26l.pt":
        raise ConfigError(f"protocol v4 teacher arch is yolo26l.pt, got {t['arch']}")
    missing = [m for m in REQUIRED_CACHE_MANIFESTS if m not in cfg["cache"]["manifests"]]
    if missing:
        raise ConfigError(f"cache.manifests must include {missing}")
    if cfg.get("predict", {}).get("protocol", INFERENCE_PROTOCOL) != INFERENCE_PROTOCOL:
        raise ConfigError(f"predict.protocol must be {INFERENCE_PROTOCOL}")
    if t.get("init_from"):
        check_init_from(t["init_from"], smoke=bool(cfg.get("smoke")), pinned=False)  # pins checked before training
    mode = (t.get("budget") or {}).get("mode", "equal_epochs")
    if mode not in BUDGET_MODES:
        raise ConfigError(f"teachers.budget.mode must be one of {BUDGET_MODES}, got {mode!r}")
    if cfg.get("data", {}).get("profile", "v4") != "v4" or "augmentation" in t:
        check_augmentation(t.get("augmentation"), smoke=bool(cfg.get("smoke")))


def _is_sha256(x) -> bool:
    x = str(x or "").strip().lower()
    return len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def check_init_from(spec: dict, smoke: bool = False, pinned: bool = True) -> dict:
    """teachers.init_from: a pinned teacher checkpoint every teacher starts from instead of ``teachers.arch``.

    ``{repo_id, revision, path, sha256[, repo_type]}`` (Hugging Face, revision = commit sha) or ``{path, sha256}`` for a
    local file.  The sha256 is mandatory: a checkpoint is never used unpinned.  ``pinned=False`` checks the shape only
    (config files keep ``<placeholders>`` that the input lock fills in).
    """
    if not isinstance(spec, dict) or not spec.get("path") or "sha256" not in spec:
        raise ConfigError(f"teachers.init_from needs at least path and sha256, got {spec!r}")
    if not pinned:
        return spec
    if not _is_sha256(spec.get("sha256")):
        raise ConfigError(f"teachers.init_from.sha256 is not pinned (got {spec.get('sha256')!r})")
    if spec.get("repo_id") and not is_commit_sha(str(spec.get("revision") or "")) and not smoke:
        raise ConfigError(f"teachers.init_from.revision must be a commit sha, got {spec.get('revision')!r}")
    return spec


def resolve_init_checkpoint(tcfg: dict, smoke: bool = False, download: bool = True) -> dict | None:
    """Download (Hub) or locate (local) ``teachers.init_from`` and verify its sha256; None when not configured."""
    spec = tcfg.get("init_from")
    if not spec:
        return None
    spec = check_init_from(dict(spec), smoke)
    ref = {k: spec[k] for k in ("repo_id", "revision", "repo_type", "path") if spec.get(k)}
    if spec.get("repo_id"):
        ref.setdefault("repo_type", "model")
        if not download:
            return {**ref, "sha256": spec["sha256"].lower(), "verified": False, "local_path": None}
        from huggingface_hub import hf_hub_download

        local = Path(hf_hub_download(spec["repo_id"], spec["path"], revision=str(spec["revision"]),
                                     repo_type=ref["repo_type"], token=os.environ.get("HF_TOKEN") or None))
    else:
        local = Path(spec["path"])
        if not local.exists():
            raise FileNotFoundError(f"teachers.init_from checkpoint {local} not found")
    sha = sha256_file(local)
    if sha != spec["sha256"].strip().lower():
        raise ConfigError(f"teachers.init_from {spec['path']} sha256 {sha} != pinned {spec['sha256']}")
    return {**ref, "sha256": sha, "verified": True, "local_path": str(local)}


def init_label(init_ckpt: dict | None, arch: str) -> str:
    """Human-readable init source recorded per teacher: the arch, or hf:<repo>@<rev>/<path> / the local path."""
    if not init_ckpt:
        return arch
    if init_ckpt.get("repo_id"):
        return f"hf:{init_ckpt['repo_id']}@{init_ckpt['revision']}/{init_ckpt['path']}"
    return str(init_ckpt["path"])


def check_augmentation(aug: dict | None, smoke: bool = False) -> dict:
    """teachers.augmentation: every Ultralytics detection augmentation key written out, the core ones switched on."""
    aug = dict(aug or {})
    missing = [k for k in AUGMENTATION_KEYS if k not in aug]
    unknown = [k for k in aug if k not in AUGMENTATION_KEYS]
    off = [k for k in AUGMENTATION_MIN_ACTIVE if float(aug.get(k, 0) or 0) <= 0]
    problems = ([f"missing {missing}"] if missing else []) + ([f"unknown {unknown}"] if unknown else []) + \
               ([f"switched off {off}"] if off and not smoke else [])
    if problems:
        raise ConfigError("teachers.augmentation: " + "; ".join(problems))
    return aug


def budget_plan(sizes: dict[str, int], tcfg: dict) -> dict[str, dict]:
    """Per-teacher training length.

    equal_epochs (v4): every teacher runs ``train.epochs`` epochs, so a bigger train set gets more optimiser steps.
    equal_steps: every teacher gets the same number of optimiser steps S (default: ``train.epochs`` epochs of the
    smallest teacher). epochs_k = round(S / batches_k); warm-up and close_mosaic keep the same share of training as
    for the smallest teacher; early stopping is off (patience 0) so no teacher stops before its budget.
    """
    train, common = dict(tcfg.get("train", {})), dict(tcfg.get("common", {}))
    budget = dict(tcfg.get("budget") or {})
    mode = budget.get("mode", "equal_epochs")
    batch, epochs = int(common.get("batch", train.get("batch", 16))), int(train["epochs"])
    nb = {t: max(1, math.ceil(n / batch)) for t, n in sizes.items()}
    if mode == "equal_epochs":
        return {t: {"mode": mode, "images": sizes[t], "batches_per_epoch": nb[t], "epochs": epochs,
                    "steps": epochs * nb[t], "overrides": {}} for t in sizes}
    ref = min(nb, key=nb.get)
    steps = int(budget.get("steps") or epochs * nb[ref])
    warmup_steps = float(train.get("warmup_epochs", 3.0)) * nb[ref]
    close_share = float(train.get("close_mosaic", common.get("close_mosaic", 0))) / epochs
    plan = {}
    for t, n in sizes.items():
        e = max(1, round(steps / nb[t]))
        close = max(1, round(close_share * e)) if close_share > 0 else 0
        plan[t] = {"mode": mode, "images": n, "batches_per_epoch": nb[t], "epochs": e, "steps": e * nb[t],
                   "target_steps": steps, "reference_teacher": ref,
                   "overrides": {"epochs": e, "warmup_epochs": round(warmup_steps / nb[t], 4),
                                 "close_mosaic": close, "patience": 0}}
    return plan


def check_ultralytics_version(expected: str | None, smoke: bool = False) -> str | None:
    installed = package_versions(["ultralytics"])["ultralytics"]
    if expected and installed != str(expected):
        msg = f"ultralytics {installed} installed, protocol pins {expected}"
        if not smoke:
            raise ConfigError(msg)
        LOG.warning(msg)
    return installed


def check_cache_coverage(root: str | Path, manifests: dict[str, list[dict]], teachers: list[str] = TEACHERS,
                         num_classes: int | None = None) -> None:
    """Every cached manifest must hold exactly its rows (same order) for exactly the protocol teachers."""
    root = Path(root)
    nc = len(CLASSES) if num_classes is None else int(num_classes)
    for man, rows in manifests.items():
        ids = [r["sample_id"] for r in rows]
        idx = read_json(root / man / "index.json")
        if idx.get("teachers") != teachers:
            raise RuntimeError(f"{man}: cache teachers {idx.get('teachers')} != {teachers}")
        files = sorted(p.stem for p in (root / man).glob("T_*.npz"))
        if files != sorted(teachers):
            raise RuntimeError(f"{man}: cache holds {files}, expected exactly {sorted(teachers)}")
        for t in teachers:
            c = load_detection_cache(root / man / f"{t}.npz")
            if [str(s) for s in c.sample_ids] != ids:
                raise RuntimeError(f"{man}/{t}: cache does not cover exactly the manifest rows")
            if c.probs.shape[1] != nc:
                raise RuntimeError(f"{man}/{t}: {c.probs.shape[1]} class scores != {nc}")
        rel = load_reliability(root / man / "reliability.npz")
        if [str(s) for s in rel["sample_ids"]] != ids or rel["teachers"] != teachers:
            raise RuntimeError(f"{man}: reliability cache mismatch")


# ------------------------------------------------------------------ context
class TeacherContext:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.smoke = bool(cfg.get("smoke", False))
        validate_teacher_config(cfg)
        self.release = DataRelease.from_config(cfg)
        tcfg = cfg["teachers"]
        self.input_size = int(tcfg["input_size"])
        self.profile = cfg["data"].get("profile", "v4")          # v4 (data-v4) or v6 (data-v6)
        self.protocol = data_profile(self.profile)["protocol"]
        self.release.check_profile(self.profile, input_size=None if self.smoke else self.input_size,
                                   allow_fixture=self.smoke)
        self.out = Path(cfg["output"]["path"])
        self.artifact = self.out / "artifact"
        self.work = self.out / "work"
        self.limit = cfg.get("max_samples_per_manifest")  # smoke runs only

    teacher_names = property(lambda self: list(TEACHERS))

    def ckpt(self, teacher: str) -> Path:
        return self.artifact / "checkpoints" / f"{teacher}.pt"

    def manifest(self, name: str) -> list[dict]:
        return self.release.manifest(name, limit=self.limit)

    def predictor(self, teacher: str):
        from .predict import TeacherPredictor

        p = self.cfg["predict"]
        return TeacherPredictor(
            str(self.ckpt(teacher)), self.input_size, int(self.release.preprocessing.get("pad_value", 114)),
            device=p.get("device", "auto"), half=p.get("half", True), conf_min=p.get("conf_min", 0.05),
            max_det=p.get("max_det", 100), batch_size=p.get("batch_size", 16),
        )

    def predictions(self, teacher: str, manifest: str, predictor=None) -> DetectionCache:
        """Raw teacher predictions for a manifest, memoised on disk (quality = raw score)."""
        path = self.work / "preds" / teacher / f"{manifest}.npz"
        rows = self.manifest(manifest)
        if path.exists():
            try:
                cache = load_detection_cache(path)
                if [str(s) for s in cache.sample_ids] == [r["sample_id"] for r in rows]:
                    return cache
            except (ValueError, KeyError):
                pass
        predictor = predictor or self.predictor(teacher)
        LOG.info("predict %s on %s (%d images)", teacher, manifest, len(rows))
        dets = predictor.predict_rows(self.release, rows)
        for d in dets:
            d["quality"] = d["scores"]
        save_detection_cache(path, [r["sample_id"] for r in rows], dets)
        return load_detection_cache(path)


# ------------------------------------------------------------------ balance report
def balance_report(ctx: TeacherContext) -> list[dict]:
    """teacher, images, unique sources, boxes, boxes/class, source types, synthetic fraction (plan 4.3)."""
    out = []
    for t in ctx.teacher_names:
        man = f"{TEACHER_MANIFESTS[t]}_train"
        rows = ctx.manifest(man)
        sids = [r["sample_id"] for r in rows]
        if len(set(sids)) != len(sids):
            raise RuntimeError(f"{man} contains duplicated sample ids (duplication is not a balancing method)")
        classes = ctx.release.classes
        per_class = collections.Counter(classes[lab] for r in rows for lab in r["labels"])
        types = collections.Counter("synthetic_" + r.get("fog_variant", "?") if r["is_synthetic"] else "real_" + r["weather"]
                                    for r in rows)
        n = len(rows)
        out.append({
            "teacher": t, "manifest": man, "images": n,
            "unique_sources": len({r["source_image_id"] for r in rows}),
            "boxes": sum(len(r["boxes"]) for r in rows),
            **{f"boxes_{c.replace(' ', '_')}": per_class.get(c, 0) for c in classes},
            "source_types": ";".join(f"{k}={v}" for k, v in sorted(types.items())),
            "synthetic_fraction": round(sum(r["is_synthetic"] for r in rows) / n, 4) if n else 0.0,
        })
    path = ctx.artifact / "teacher_balance.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    bal = ctx.cfg["teachers"].get("balance", {}) or {}
    max_ratio = bal.get("max_image_ratio")
    sizes = [r["images"] for r in out]
    ratio = max(sizes) / max(1, min(sizes))
    if max_ratio and ratio > float(max_ratio):
        msg = f"teacher train sets are unbalanced: max/min images = {ratio:.2f} > {max_ratio} ({sizes})"
        if bal.get("action", "fail") == "fail" and not ctx.smoke:
            raise RuntimeError(msg)
        LOG.warning(msg)
    LOG.info("teacher balance: %s", {r["teacher"]: (r["images"], r["unique_sources"]) for r in out})
    return out


# ------------------------------------------------------------------ training
def training_args(ctx: TeacherContext) -> dict:
    """The single hyper-parameter set shared by all teachers (budget_plan may then set the per-teacher length)."""
    tcfg = ctx.cfg["teachers"]
    return {**dict(tcfg.get("common", {})), **dict(tcfg.get("augmentation") or {}), **dict(tcfg.get("train", {})),
            "imgsz": ctx.input_size,
            "seed": int(ctx.cfg["seed"]), "deterministic": True, "plots": False, "val": True, "exist_ok": True}


def export_and_train(ctx: TeacherContext) -> dict:
    from ultralytics import YOLO

    tcfg = ctx.cfg["teachers"]
    installed = check_ultralytics_version(tcfg.get("ultralytics_version"), ctx.smoke)
    weights = check_pretrained_weights(tcfg["arch"], tcfg.get("pretrained_weights_sha256"), ctx.smoke,
                                       download=not ctx.cfg.get("dry_run"))
    balance_report(ctx)
    exp = YoloExport(ctx.release, ctx.work / "yolo")
    args_common = training_args(ctx)
    frozen_path = ctx.artifact / "frozen_teachers.json"
    summary = read_json(frozen_path)["teachers"] if frozen_path.exists() else {}
    init_ckpt = resolve_init_checkpoint(tcfg, ctx.smoke, download=not ctx.cfg.get("dry_run"))
    init = (init_ckpt or {}).get("local_path") or weights["path"] or tcfg["arch"]
    init_public = {k: v for k, v in init_ckpt.items() if k != "local_path"} if init_ckpt else None
    only = select_teachers(tcfg.get("only"))
    sizes = {t: len(ctx.manifest(f"{TEACHER_MANIFESTS[t]}_train")) for t in ctx.teacher_names}
    plan = budget_plan(sizes, tcfg)
    write_budget(ctx, plan)
    for teacher in ctx.teacher_names:
        if teacher not in only:
            LOG.info("skip %s (teachers.only=%s)", teacher, only)
            continue
        man = TEACHER_MANIFESTS[teacher]
        tr = exp.export_manifest(f"{man}_train", limit=ctx.limit)
        va = exp.export_manifest(f"{man}_val", limit=ctx.limit)
        data_yaml = exp.dataset_yaml(teacher, tr, va)
        if ctx.cfg.get("dry_run"):
            LOG.info("[dry-run] would train %s from %s on %s", teacher, init_label(init_ckpt, init), data_yaml)
            continue
        if ctx.ckpt(teacher).exists() and teacher in summary and not ctx.cfg.get("retrain", False):
            LOG.info("%s already frozen at %s (set retrain: true to redo)", teacher, ctx.ckpt(teacher))
            continue
        args = {**args_common, **plan[teacher]["overrides"], "data": str(data_yaml),
                "project": str((ctx.work / "runs").resolve()), "name": teacher}
        last = ctx.work / "runs" / teacher / "weights" / "last.pt"
        if tcfg.get("resume") and last.exists():
            # Ultralytics restores model, optimizer, EMA, epoch and its saved train args from last.pt
            LOG.info("resuming %s from %s", teacher, last)
            model = YOLO(str(last))
            model.train(resume=True)
        else:
            LOG.info("training %s: init=%s manifest=%s epochs=%s", teacher, init, man, args.get("epochs"))
            model = YOLO(init)
            model.train(**args)
        best = Path(model.trainer.best)
        if not best.exists():
            best = Path(model.trainer.last)
        ctx.ckpt(teacher).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, ctx.ckpt(teacher))
        rows_train = ctx.manifest(f"{man}_train")
        summary[teacher] = {
            "checkpoint": f"checkpoints/{teacher}.pt",
            "sha256": sha256_file(ctx.ckpt(teacher)),
            "init_from": init_label(init_ckpt, tcfg["arch"]),
            "init_sha256": init_ckpt["sha256"] if init_ckpt else weights["sha256"],
            "init_sha256_verified": init_ckpt["verified"] if init_ckpt else weights["verified"],
            "train_manifest": f"{man}_train",
            "val_manifest": f"{man}_val",
            "train_manifest_sha256": ctx.release.manifest_sha256(f"{man}_train"),
            "n_train_images": len(rows_train),
            "n_unique_sources": len({r["source_image_id"] for r in rows_train}),
            "n_real_bdd_fog_images": sum(1 for r in rows_train if r["weather"] == "foggy" and not r["is_synthetic"]),
            "n_synthetic_images": sum(1 for r in rows_train if r["is_synthetic"]),
            "selected_by": f"Ultralytics best fitness on {man}_val",
            "budget": {k: v for k, v in plan[teacher].items() if k != "overrides"},
            "train_args": {k: v for k, v in args.items() if k not in {"project", "data"}},
        }
        freeze(ctx, summary, weights, installed, init_public)  # write after every teacher (resumable)
    return summary


def write_budget(ctx: TeacherContext, plan: dict[str, dict]) -> None:
    """teacher_budget.csv: images, batches/epoch, epochs and optimiser steps per teacher."""
    path = ctx.artifact / "teacher_budget.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["teacher", "mode", "images", "batches_per_epoch", "epochs", "steps", "target_steps", "reference_teacher",
            "warmup_epochs", "close_mosaic", "patience"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for t, p in plan.items():
            w.writerow({"teacher": t, **p, **p["overrides"]})
    LOG.info("teacher budget (%s): %s", next(iter(plan.values()))["mode"],
             {t: (p["epochs"], p["steps"]) for t, p in plan.items()})


def select_teachers(only) -> list[str]:
    """``teachers.only`` / ``--teacher``: all (default) or a subset given as T_rain / rain / [benign, fog]."""
    if only in (None, "all", [], ["all"]):
        return list(TEACHERS)
    items = [only] if isinstance(only, str) else list(only)
    out = []
    for x in items:
        name = x if str(x).startswith("T_") else f"T_{x}"
        if name not in TEACHERS:
            raise ValueError(f"unknown teacher {x!r}; choose from {TEACHERS} or 'all'")
        out.append(name)
    return out


def check_consistency(ctx: TeacherContext) -> dict:
    """Architecture (YOLO26), resolution, class map and training recipe must be identical across teachers."""
    import torch

    seen = {}
    mode = (ctx.cfg["teachers"].get("budget") or {}).get("mode", "equal_epochs")
    recipe_keys = ("epochs", "optimizer", "lr0", "lrf", "momentum", "weight_decay", "batch", "cos_lr",
                   "close_mosaic") + AUGMENTATION_KEYS
    if mode == "equal_steps":  # length differs per teacher by design; the optimiser-step budget is checked instead
        recipe_keys = tuple(k for k in recipe_keys if k not in BUDGET_SCALED_ARGS)
    for t in ctx.teacher_names:
        ck = torch.load(ctx.ckpt(t), map_location="cpu", weights_only=False)
        model = ck.get("ema") or ck["model"]
        yaml_cfg = dict(getattr(model, "yaml", {}) or {})
        names = getattr(model, "names", None)
        names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names or [])
        targs = dict(ck.get("train_args") or {})
        seen[t] = {"backbone": yaml_cfg.get("backbone"), "head": yaml_cfg.get("head"), "scale": yaml_cfg.get("scale"),
                   "nc": yaml_cfg.get("nc"), "names": names, "imgsz": targs.get("imgsz"), "yolo26": is_yolo26(model),
                   "recipe": {k: targs.get(k) for k in recipe_keys}}
    ref = seen[TEACHERS[0]]
    problems = []
    for t, s in seen.items():
        if not s["yolo26"]:
            problems.append(f"{t} is not a YOLO26 end-to-end detector")
        for k in ("backbone", "head", "scale", "nc", "imgsz", "recipe"):
            if s[k] != ref[k]:
                problems.append(f"{t}.{k} differs from {TEACHERS[0]}")
        if s["names"] != ctx.release.classes:
            problems.append(f"{t} class names != release class map")
        if s["imgsz"] != ctx.input_size:
            problems.append(f"{t} trained at {s['imgsz']} != {ctx.input_size}")
    frozen = read_json(ctx.artifact / "frozen_teachers.json")["teachers"]
    inits = {t: (frozen[t].get("init_from"), frozen[t].get("init_sha256")) for t in ctx.teacher_names}
    if len(set(inits.values())) > 1:
        problems.append(f"teachers start from different checkpoints ({inits})")
    if mode == "equal_steps":
        budgets = {t: frozen[t].get("budget") or {} for t in ctx.teacher_names}
        steps = {t: b.get("steps") for t, b in budgets.items()}
        if any(v is None for v in steps.values()):
            problems.append(f"equal_steps: missing step budget in frozen_teachers.json ({steps})")
        elif max(steps.values()) - min(steps.values()) > max(b["batches_per_epoch"] for b in budgets.values()):
            problems.append(f"equal_steps: optimiser steps differ by more than one epoch ({steps})")
    if problems:
        raise RuntimeError("teacher consistency check failed: " + "; ".join(problems))
    return {"ok": True, "family": DETECTOR_FAMILY, "arch_scale": ref["scale"], "nc": ref["nc"], "imgsz": ref["imgsz"],
            "recipe": ref["recipe"]}


def freeze(ctx: TeacherContext, summary: dict, weights: dict | None = None, ultralytics: str | None = None,
           init_checkpoint: dict | None = None) -> None:
    prev = read_json(ctx.artifact / "frozen_teachers.json") if (ctx.artifact / "frozen_teachers.json").exists() else {}
    write_json(ctx.artifact / "frozen_teachers.json", {
        "protocol": ctx.protocol,
        "family": DETECTOR_FAMILY,
        "class_map_version": ctx.release.class_map["version"],
        "input_size": ctx.input_size,
        "preprocessing": ctx.release.preprocessing,
        "arch": ctx.cfg["teachers"]["arch"],
        "pretrained_weights": weights or prev.get("pretrained_weights"),
        "init_checkpoint": init_checkpoint or prev.get("init_checkpoint"),  # teachers.init_from (null = arch)
        "ultralytics_version": ultralytics or prev.get("ultralytics_version"),
        "inference_protocol": INFERENCE_PROTOCOL,
        "data": ctx.release.as_input_artifact(),
        "teachers": summary,
    })


def verify_frozen(ctx: TeacherContext) -> dict:
    path = ctx.artifact / "frozen_teachers.json"
    if not path.exists():
        raise RuntimeError("teachers are not frozen yet: run train_teachers.py first")
    frozen = read_json(path)
    if sorted(frozen["teachers"]) != sorted(TEACHERS):
        raise RuntimeError(f"frozen teachers {sorted(frozen['teachers'])} != exactly {TEACHERS}")
    for t in ctx.teacher_names:
        if sha256_file(ctx.ckpt(t)) != frozen["teachers"][t]["sha256"]:
            raise RuntimeError(f"{t} checkpoint changed after freezing")
    return frozen


# ------------------------------------------------------------------ evaluation
def evaluate_teachers(ctx: TeacherContext) -> Path:
    """Cross-weather matrix on val (selection-safe) and test protocols (reported only)."""
    verify_frozen(ctx)
    ecfg = ctx.cfg["evaluate"]
    names = ctx.release.classes
    rows_out = []
    for t in ctx.teacher_names:
        predictor = None
        for role in ("val", "test"):
            optional = [m for m in ecfg.get("optional_test", []) if ctx.release.has_manifest(m)] if role == "test" else []
            for man in list(ecfg[role]) + optional:
                rows = ctx.manifest(man)
                if not rows:
                    continue
                cache = ctx.predictions(t, man, predictor)
                preds = {sid: cache.get(sid) for sid in map(str, cache.sample_ids)}
                res = evaluate_grouped(rows, preds, len(names), group_key=ecfg.get("group_key", "weather"), class_names=names,
                                       pr_score_threshold=ecfg.get("pr_score_threshold", 0.25))
                for group, m in res.items():
                    rows_out.append({"teacher": t, "role": role, "manifest": man, "group": group,
                                     **flatten_metrics(m)})
    path = ctx.artifact / "teacher_cross_weather.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    LOG.info("wrote %s (%d rows)", path, len(rows_out))
    return path


# ------------------------------------------------------------------ calibration + KD targets
def cache_targets(ctx: TeacherContext) -> Path:
    verify_frozen(ctx)
    ccfg = ctx.cfg["cache"]
    cal_man = ccfg["calibration_manifest"]
    if cal_man.startswith(TEST_PREFIXES):
        raise ValueError("calibration must use a validation manifest, never a test protocol")
    calib = {}
    for t in ctx.teacher_names:
        cache = ctx.predictions(t, cal_man)
        rows = ctx.manifest(cal_man)
        preds = [cache.get(r["sample_id"]) for r in rows]
        calib[t] = calibrate_teacher(preds, rows, iou_thr=ccfg.get("calibration_iou", 0.5))
        LOG.info("%s calibration: %s", t, calib[t])
    write_json(ctx.artifact / "calibration.json", {"manifest": cal_man, "method": "platt_on_logit_score",
                                                    "teachers": calib})
    mv = ctx.release.manifest_version
    root = ctx.artifact / "teacher_targets" / mv
    conf = float(ccfg.get("reliability_conf", 0.25))
    for man in ccfg["manifests"]:
        rows = ctx.manifest(man)
        sids = [r["sample_id"] for r in rows]
        per_teacher = {}
        for t in ctx.teacher_names:
            raw = ctx.predictions(t, man)
            dets = []
            for sid in sids:
                d = raw.get(sid)
                d["quality"] = apply_platt(d["scores"], calib[t]).astype(np.float32)
                dets.append(d)
            save_detection_cache(root / man / f"{t}.npz", sids, dets, teacher_id=t, inference_protocol=INFERENCE_PROTOCOL)
            per_teacher[t] = dets
        feats = np.stack([reliability_features([per_teacher[t][i] for t in ctx.teacher_names], conf)
                          for i in range(len(sids))]) if sids else np.zeros((0, len(TEACHERS), len(RELIABILITY_FEATURES)))
        save_reliability(root / man / "reliability.npz", sids, feats, list(ctx.teacher_names), RELIABILITY_FEATURES)
        write_json(root / man / "index.json", {
            "manifest": man,
            "manifest_sha256": ctx.release.manifest_sha256(man),
            "n_images": len(sids),
            "limited_to": ctx.limit,
            "data": ctx.release.as_input_artifact(),
            "teachers": list(ctx.teacher_names),
            "detector_family": DETECTOR_FAMILY,
            "teacher_arch": ctx.cfg["teachers"]["arch"],
            "inference_protocol": INFERENCE_PROTOCOL,
            "cache_format": CACHE_FORMAT_VERSION,
            "checkpoint_sha256": {t: sha256_file(ctx.ckpt(t)) for t in ctx.teacher_names},
            "box_format": "xyxy_pixels_original_image",
            "predict": ctx.cfg["predict"],
            "reliability_conf": conf,
            "reliability_features": RELIABILITY_FEATURES,
        })
        LOG.info("cached teacher targets for %s (%d images)", man, len(sids))
    check_cache_coverage(root, {m: ctx.manifest(m) for m in ccfg["manifests"]}, num_classes=ctx.release.num_classes)
    return root


# ------------------------------------------------------------------ release
def write_teachers_release(ctx: TeacherContext) -> dict:
    frozen = verify_frozen(ctx)
    consistency = check_consistency(ctx)
    for needed in ("teacher_cross_weather.csv", "calibration.json", "teacher_balance.csv"):
        if not (ctx.artifact / needed).exists():
            raise RuntimeError(f"{needed} missing: run train/evaluate/cache scripts first")
    mv = ctx.release.manifest_version
    check_cache_coverage(ctx.artifact / "teacher_targets" / mv, {m: ctx.manifest(m) for m in ctx.cfg["cache"]["manifests"]},
                         num_classes=ctx.release.num_classes)
    inputs = [ctx.release.as_input_artifact()]
    pw = frozen.get("pretrained_weights") or {}
    if pw.get("sha256"):
        inputs.append({**input_artifact(f"ultralytics:{ctx.cfg['teachers']['arch']}", pw["sha256"], "model"),
                       "pinned": bool(pw.get("verified"))})
    ic = frozen.get("init_checkpoint") or {}
    if ic.get("repo_id"):
        inputs.append({**input_artifact(ic["repo_id"], ic["revision"], ic.get("repo_type", "model"), ic["path"]),
                       "sha256": ic["sha256"]})
    rel = build_release(
        "teachers", ctx.cfg["artifact"]["version"], inputs,
        config_sha256(ctx.cfg), int(ctx.cfg["seed"]), source_dir=Path(__file__).parent,
        extra={
            "protocol": ctx.protocol,
            "artifact_path": ctx.cfg["artifact"]["path_in_repo"],
            "family": DETECTOR_FAMILY,
            "teacher_arch": ctx.cfg["teachers"]["arch"],
            "pretrained_weights": pw,
            "init_checkpoint": frozen.get("init_checkpoint"),
            "ultralytics_version": frozen.get("ultralytics_version"),
            "inference_protocol": INFERENCE_PROTOCOL,
            "cache_format": CACHE_FORMAT_VERSION,
            "teachers": {t: frozen["teachers"][t]["sha256"] for t in ctx.teacher_names},
            "teacher_order": list(ctx.teacher_names),
            "teacher_targets_manifest_version": mv,
            "teacher_targets_manifests": ctx.cfg["cache"]["manifests"],
            "input_size": ctx.input_size,
            "preprocessing_version": ctx.release.preprocessing["version"],
            "consistency": consistency,
            "is_smoke": ctx.smoke,
            "data_revision_pinned": is_commit_sha(ctx.release.revision),
        },
        extra_packages=["ultralytics"],
    )
    write_release(ctx.artifact / "release.json", rel)
    return rel

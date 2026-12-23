"""Diagnostic only (outside protocol v4): T_all-<mode>, one teacher on the union of the four teacher train sets.

Same init (``teachers.init_from`` or ``teachers.arch``), recipe (``training_args``), YOLO export, evaluator and
val + test manifests as the protocol teachers, so its rows line up with artifact/teacher_cross_weather.csv.
Length and sampling come from ``diag_all`` (configs/diag-all-v6.yaml, see wkd_teachers.diag_all):

    --mode nat   natural union        --mode bal   each set 1/4 of the images seen

Best epoch is selected on the union of the four teacher val sets.  Outputs go to <output.path>/diag-all/T_all-<mode>/
(checkpoint, summary.json, <name>_cross_weather.csv); upload with scripts/upload_diag_all.py.  Never a handoff,
never in the student caches.

    python scripts/train_diag_all.py --config configs/teachers-v6-ft.yaml --overlay configs/diag-all-v6.yaml \\
        --overlay configs/gpu-profiles/rtx-4090.yaml --input-lock configs/input.v6-ft.local.yaml --mode nat|bal \\
        [--resume] [--eval-only] [--dry-run]
"""
import csv
import json
import shutil
import sys
from pathlib import Path

from wkd_data.detect_protocol import check_pretrained_weights
from wkd_data.metrics import evaluate_grouped, flatten_metrics
from wkd_data.utils import sha256_file
from wkd_teachers.cli import parse
from wkd_teachers.diag_all import MODES, balanced_list, diag_plan
from wkd_teachers.pipeline import (TEACHER_MANIFESTS, TeacherContext, check_ultralytics_version, init_label,
                                   resolve_init_checkpoint, training_args)
from wkd_teachers.yolo_data import YoloExport


def _extra(ap):
    ap.add_argument("--mode", required=True, choices=MODES, help="nat = natural union, bal = balanced sets")
    ap.add_argument("--resume", action="store_true", help="resume an interrupted run from its last.pt")
    ap.add_argument("--eval-only", action="store_true", help="skip training, evaluate the existing checkpoint")


def plan_for(ctx: TeacherContext, mode: str) -> dict:
    tcfg, dcfg = ctx.cfg["teachers"], ctx.cfg.get("diag_all") or {}
    train, common = dict(tcfg.get("train", {})), dict(tcfg.get("common", {}))
    sizes = {f"{m}_train": len(ctx.manifest(f"{m}_train")) for m in TEACHER_MANIFESTS.values()}
    close_share = float(train.get("close_mosaic", common.get("close_mosaic", 0))) / int(train["epochs"])
    return diag_plan(sizes, mode, batch=int(common.get("batch", 16)), steps=int(dcfg.get("steps", 14000)),
                     warmup_steps=float(dcfg.get("warmup_steps", 1000)), close_share=close_share,
                     bal_epochs=int(dcfg.get("bal_epochs", 3)))


def train(ctx: TeacherContext, mode: str, name: str, diag: Path, resume: bool) -> dict:
    from ultralytics import YOLO
    import yaml

    tcfg = ctx.cfg["teachers"]
    dry = bool(ctx.cfg.get("dry_run"))
    installed = check_ultralytics_version(tcfg.get("ultralytics_version"), ctx.smoke)
    weights = check_pretrained_weights(tcfg["arch"], tcfg.get("pretrained_weights_sha256"), ctx.smoke, download=not dry)
    init_ckpt = resolve_init_checkpoint(tcfg, ctx.smoke, download=not dry)
    init = (init_ckpt or {}).get("local_path") or weights["path"] or tcfg["arch"]
    plan = plan_for(ctx, mode)
    exp = YoloExport(ctx.release, ctx.work / "yolo")
    sets = [f"{m}_train" for m in TEACHER_MANIFESTS.values()]
    lists = {s: exp.export_manifest(s, limit=ctx.limit) for s in sets}
    val_lists = [str(exp.export_manifest(f"{m}_val", limit=ctx.limit).resolve()) for m in TEACHER_MANIFESTS.values()]
    paths = {s: [ln for ln in lists[s].read_text(encoding="utf-8").splitlines() if ln.strip()] for s in sets}
    entries = [p for s in sets for p in paths[s]] if mode == "nat" else \
        balanced_list(paths, plan["per_set_per_epoch"], seed=int(ctx.cfg["seed"]))
    train_list = diag / f"{name}_train.txt"
    train_list.write_text("\n".join(entries) + "\n", encoding="utf-8")
    data_yaml = diag / f"{name}.yaml"
    data_yaml.write_text(yaml.safe_dump({
        "path": str((ctx.work / "yolo").resolve()), "train": str(train_list.resolve()), "val": val_lists,
        "names": {i: c for i, c in enumerate(ctx.release.classes)}}, sort_keys=False), encoding="utf-8")
    args = {**training_args(ctx), **plan["overrides"], "data": str(data_yaml),
            "project": str((diag / "runs").resolve()), "name": name}
    public_plan = {k: v for k, v in plan.items() if k != "overrides"}
    print(json.dumps({"plan": public_plan, "overrides": plan["overrides"], "train_list_entries": len(entries)}))
    if dry:
        print(f"[dry-run] would train {name} from {init_label(init_ckpt, init)} on {data_yaml}")
        return {"sha256": "dry-run", "plan": public_plan}
    last = diag / "runs" / name / "weights" / "last.pt"
    if resume and last.exists():
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        model = YOLO(init)
        model.train(**args)
    n_ds = len(model.trainer.train_loader.dataset)
    if n_ds != len(entries):  # Ultralytics must keep repeated paths as separate samples (bal) and drop none (nat)
        raise RuntimeError(f"{name}: train dataset has {n_ds} samples, list has {len(entries)}")
    best = Path(model.trainer.best)
    if not best.exists():
        best = Path(model.trainer.last)
    shutil.copy2(best, diag / f"{name}.pt")
    rows = [r for s in sets for r in ctx.manifest(s)]
    summary = {
        "teacher": name, "mode": mode, "diagnostic": True, "protocol_artifact": False,
        "checkpoint": f"{name}.pt", "sha256": sha256_file(diag / f"{name}.pt"),
        "init_from": init_label(init_ckpt, tcfg["arch"]),
        "init_sha256": init_ckpt["sha256"] if init_ckpt else weights["sha256"],
        "init_sha256_verified": init_ckpt["verified"] if init_ckpt else weights["verified"],
        "init_checkpoint": {k: v for k, v in init_ckpt.items() if k != "local_path"} if init_ckpt else None,
        "ultralytics_version": installed,
        "train_manifests": sets,
        "train_manifest_sha256": {s: ctx.release.manifest_sha256(s) for s in sets},
        "val_manifests": [f"{m}_val" for m in TEACHER_MANIFESTS.values()],
        "n_train_images": len(rows), "n_unique_sources": len({r["source_image_id"] for r in rows}),
        "n_synthetic_images": sum(1 for r in rows if r["is_synthetic"]),
        "train_list_entries": len(entries), "train_list_sha256": sha256_file(train_list),
        "train_dataset_samples": n_ds,
        "plan": public_plan,
        "selected_by": "Ultralytics best fitness on the union of the four teacher val sets",
        "train_args": {k: v for k, v in args.items() if k not in {"project", "data"}},
    }
    (diag / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def evaluate(ctx: TeacherContext, name: str, diag: Path) -> Path:
    """Same loop, manifests, grouping and metrics as pipeline.evaluate_teachers, for one diagnostic teacher."""
    ctx.ckpt = lambda teacher: diag / f"{name}.pt"  # predictor() reads the checkpoint through ctx.ckpt
    ecfg = ctx.cfg["evaluate"]
    names = ctx.release.classes
    out, predictor = [], None
    for role in ("val", "test"):
        optional = [m for m in ecfg.get("optional_test", []) if ctx.release.has_manifest(m)] if role == "test" else []
        for man in list(ecfg[role]) + optional:
            rows = ctx.manifest(man)
            if not rows:
                continue
            predictor = predictor or ctx.predictor(name)
            cache = ctx.predictions(name, man, predictor)
            preds = {sid: cache.get(sid) for sid in map(str, cache.sample_ids)}
            res = evaluate_grouped(rows, preds, len(names), group_key=ecfg.get("group_key", "weather"),
                                   class_names=names, pr_score_threshold=ecfg.get("pr_score_threshold", 0.25))
            for group, m in res.items():
                out.append({"teacher": name, "role": role, "manifest": man, "group": group, **flatten_metrics(m)})
    path = diag / f"{name}_cross_weather.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    return path


def main() -> int:
    cfg = parse(__doc__, _extra)
    a = cfg["_args"]
    mode = a["mode"]
    name = f"T_all-{mode}"
    ctx = TeacherContext(cfg)
    diag = ctx.out / "diag-all" / name
    diag.mkdir(parents=True, exist_ok=True)
    trained = (diag / f"{name}.pt").exists() and (diag / "summary.json").exists()
    if a.get("resume") and trained and not cfg.get("dry_run"):
        print(f"{name} already trained ({diag / (name + '.pt')}): evaluating only")
    elif not a.get("eval_only"):
        s = train(ctx, mode, name, diag, bool(a.get("resume")))
        print(json.dumps({name: s["sha256"][:12]}))
    if cfg.get("dry_run"):
        return 0
    if not (diag / f"{name}.pt").exists():
        raise SystemExit(f"{diag / (name + '.pt')} missing: train first")
    print(f"{name} cross-weather: {evaluate(ctx, name, diag)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

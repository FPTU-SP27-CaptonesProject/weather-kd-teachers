"""Diagnostic only (outside protocol v4): one teacher T_all trained on the union of the four teacher train sets.

Question: does a single YOLO26l trained on benign + rain + fog + snow match or beat the four single-condition
teachers on their own weather? T_all uses the same pinned yolo26l.pt, the same recipe (training_args), the
same YOLO export and the same evaluator / val + test manifests as teachers-v4, so its rows line up with
artifact/teacher_cross_weather.csv. Best epoch is selected on the union of the four teacher val sets.

Nothing here touches the protocol artifact: outputs go to <output.path>/diag-T_all/, nothing is uploaded,
no handoff, and T_all never reaches the student caches.

    python scripts/train_diag_all.py --config configs/teachers-v4.yaml --overlay configs/gpu-profiles/rtx-4090.yaml \\
        --input-lock configs/input.local.yaml [--resume] [--eval-only]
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
from wkd_teachers.pipeline import TEACHER_MANIFESTS, TeacherContext, check_ultralytics_version, training_args
from wkd_teachers.yolo_data import YoloExport

NAME = "T_all"


def _extra(ap):
    ap.add_argument("--resume", action="store_true", help="resume an interrupted T_all from its last.pt")
    ap.add_argument("--eval-only", action="store_true", help="skip training, evaluate the existing T_all.pt")


def train(ctx: TeacherContext, diag: Path, resume: bool) -> dict:
    from ultralytics import YOLO
    import yaml

    tcfg = ctx.cfg["teachers"]
    installed = check_ultralytics_version(tcfg.get("ultralytics_version"), ctx.smoke)
    weights = check_pretrained_weights(tcfg["arch"], tcfg.get("pretrained_weights_sha256"), ctx.smoke,
                                       download=not ctx.cfg.get("dry_run"))
    exp = YoloExport(ctx.release, ctx.work / "yolo")
    mans = list(TEACHER_MANIFESTS.values())
    train_lists = [str(exp.export_manifest(f"{m}_train", limit=ctx.limit).resolve()) for m in mans]
    val_lists = [str(exp.export_manifest(f"{m}_val", limit=ctx.limit).resolve()) for m in mans]
    data_yaml = diag / f"{NAME}.yaml"
    data_yaml.write_text(yaml.safe_dump({
        "path": str((ctx.work / "yolo").resolve()), "train": train_lists, "val": val_lists,
        "names": {i: c for i, c in enumerate(ctx.release.classes)}}, sort_keys=False), encoding="utf-8")
    args = {**training_args(ctx), "data": str(data_yaml), "project": str((diag / "runs").resolve()), "name": NAME}
    if ctx.cfg.get("dry_run"):
        print(f"[dry-run] would train {NAME} from {weights['path'] or tcfg['arch']} on {data_yaml}")
        return {"sha256": "dry-run", "n_train_images": sum(len(ctx.manifest(f"{m}_train")) for m in mans)}
    last = diag / "runs" / NAME / "weights" / "last.pt"
    if resume and last.exists():
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        model = YOLO(weights["path"] or tcfg["arch"])
        model.train(**args)
    best = Path(model.trainer.best)
    if not best.exists():
        best = Path(model.trainer.last)
    shutil.copy2(best, diag / f"{NAME}.pt")
    rows = [r for m in mans for r in ctx.manifest(f"{m}_train")]
    summary = {
        "teacher": NAME, "diagnostic": True, "protocol_artifact": False,
        "checkpoint": f"{NAME}.pt", "sha256": sha256_file(diag / f"{NAME}.pt"),
        "init_from": tcfg["arch"], "init_sha256": weights["sha256"], "init_sha256_verified": weights["verified"],
        "ultralytics_version": installed,
        "train_manifests": [f"{m}_train" for m in mans],
        "train_manifest_sha256": {f"{m}_train": ctx.release.manifest_sha256(f"{m}_train") for m in mans},
        "val_manifests": [f"{m}_val" for m in mans],
        "n_train_images": len(rows), "n_unique_sources": len({r["source_image_id"] for r in rows}),
        "n_synthetic_images": sum(1 for r in rows if r["is_synthetic"]),
        "selected_by": "Ultralytics best fitness on the union of the four teacher val sets",
        "train_args": {k: v for k, v in args.items() if k not in {"project", "data"}},
    }
    (diag / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def evaluate(ctx: TeacherContext, diag: Path) -> Path:
    """Same loop, manifests and metrics as pipeline.evaluate_teachers, for T_all only."""
    ctx.ckpt = lambda teacher: diag / f"{NAME}.pt"  # predictor() reads the checkpoint through ctx.ckpt
    ecfg = ctx.cfg["evaluate"]
    names = ctx.release.classes
    out = []
    for role in ("val", "test"):
        optional = [m for m in ecfg.get("optional_test", []) if ctx.release.has_manifest(m)] if role == "test" else []
        for man in list(ecfg[role]) + optional:
            rows = ctx.manifest(man)
            if not rows:
                continue
            cache = ctx.predictions(NAME, man)
            preds = {sid: cache.get(sid) for sid in map(str, cache.sample_ids)}
            res = evaluate_grouped(rows, preds, len(names), group_key="weather", class_names=names,
                                   pr_score_threshold=ecfg.get("pr_score_threshold", 0.25))
            for group, m in res.items():
                out.append({"teacher": NAME, "role": role, "manifest": man, "group": group, **flatten_metrics(m)})
    path = diag / f"{NAME}_cross_weather.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    return path


def main() -> int:
    cfg = parse(__doc__, _extra)
    a = cfg["_args"]
    ctx = TeacherContext(cfg)
    diag = ctx.out / f"diag-{NAME}"
    diag.mkdir(parents=True, exist_ok=True)
    if not a.get("eval_only"):
        s = train(ctx, diag, bool(a.get("resume")))
        print(json.dumps({"T_all": s["sha256"][:12], "n_train_images": s["n_train_images"]}))
    if cfg.get("dry_run"):
        return 0
    if not (diag / f"{NAME}.pt").exists():
        raise SystemExit(f"{diag / (NAME + '.pt')} missing: train first")
    print(f"T_all cross-weather: {evaluate(ctx, diag)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

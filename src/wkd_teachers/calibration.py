"""Confidence calibration and per-image teacher reliability features."""
from __future__ import annotations

import numpy as np

from wkd_data.metrics import box_iou


def match_tp(pred: dict, gt_boxes, gt_labels, iou_thr: float = 0.5) -> np.ndarray:
    """Greedy (score-ordered) class-aware matching; returns TP flags aligned with pred order."""
    gb = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    gl = np.asarray(gt_labels, dtype=np.int64).reshape(-1)
    n = len(pred["scores"])
    tp = np.zeros(n, bool)
    if n == 0 or len(gb) == 0:
        return tp
    iou = box_iou(pred["boxes"], gb)
    iou[pred["labels"][:, None] != gl[None, :]] = 0
    taken = np.zeros(len(gb), bool)
    for i in np.argsort(-pred["scores"], kind="mergesort"):
        row = np.where(taken, -1, iou[i])
        j = int(row.argmax())
        if row[j] >= iou_thr:
            taken[j] = True
            tp[i] = True
    return tp


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_platt(scores: np.ndarray, tp: np.ndarray, iters: int = 100, l2: float = 1e-3) -> dict:
    """P(TP | score) = sigmoid(a * logit(score) + b), fitted by Newton's method (regularised)."""
    x = _logit(scores.astype(np.float64))
    y = tp.astype(np.float64)
    w = np.array([1.0, 0.0])
    if len(x) < 10 or y.min() == y.max():
        return {"a": 1.0, "b": 0.0, "n": int(len(x)), "fitted": False}
    X = np.stack([x, np.ones_like(x)], 1)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(2)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return {"a": float(w[0]), "b": float(w[1]), "n": int(len(x)), "fitted": True}


def apply_platt(scores: np.ndarray, cal: dict) -> np.ndarray:
    return 1 / (1 + np.exp(-(cal["a"] * _logit(scores.astype(np.float64)) + cal["b"])))


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    if len(probs) == 0:
        return float("nan")
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(probs, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(probs[m].mean() - y[m].mean())
    return float(total)


def calibrate_teacher(preds: list[dict], rows: list[dict], iou_thr: float = 0.5) -> dict:
    scores, tps = [], []
    for p, r in zip(preds, rows):
        scores.append(p["scores"])
        tps.append(match_tp(p, r["boxes"], r["labels"], iou_thr))
    s = np.concatenate(scores) if scores else np.zeros(0)
    t = np.concatenate(tps) if tps else np.zeros(0, bool)
    cal = fit_platt(s, t)
    cal["ece_before"] = ece(s, t.astype(float))
    cal["ece_after"] = ece(apply_platt(s, cal), t.astype(float)) if len(s) else float("nan")
    cal["iou_thr"] = iou_thr
    return cal


RELIABILITY_FEATURES = [
    "mean_quality_top5",      # mean calibrated P(TP) of the 5 most confident detections
    "log_num_confident",      # log1p(#dets with score >= conf) / log1p(100)
    "mean_class_entropy",     # normalised entropy of the class score vector (confident dets)
    "cross_teacher_agreement",  # fraction of confident dets confirmed by the other teachers
    "has_confident",          # 1 if at least one confident detection
    "mean_box_quality_top5",  # mean localisation quality (one-to-one vs one-to-many IoU) of the top-5 dets
]


def _entropy(probs: np.ndarray) -> np.ndarray:
    p = probs / np.clip(probs.sum(1, keepdims=True), 1e-9, None)
    h = -(p * np.log(np.clip(p, 1e-9, 1))).sum(1)
    return h / np.log(probs.shape[1])


def reliability_features(per_teacher: list[dict], conf: float = 0.25, agree_iou: float = 0.5) -> np.ndarray:
    """per_teacher: list over K teachers of one image's detections (with 'quality'). Returns (K, F)."""
    k = len(per_teacher)
    feats = np.zeros((k, len(RELIABILITY_FEATURES)), np.float32)
    confident = []
    for d in per_teacher:
        m = d["scores"] >= conf
        confident.append({key: d[key][m] for key in ("boxes", "labels", "scores", "probs", "quality")})
    top5_bq = []
    for d in per_teacher:
        bq = d.get("box_quality")
        if bq is None or len(bq) == 0:
            top5_bq.append(0.0)
        else:
            order = np.argsort(-np.asarray(d["scores"]))[:5]
            top5_bq.append(float(np.asarray(bq)[order].mean()))
    for i, d in enumerate(confident):
        n = len(d["scores"])
        q_all = per_teacher[i]["quality"]
        top = np.sort(q_all)[::-1][:5]
        feats[i, 0] = float(top.mean()) if len(top) else 0.0
        feats[i, 1] = np.log1p(n) / np.log1p(100)
        feats[i, 2] = float(_entropy(d["probs"]).mean()) if n else 1.0
        if n and k > 1:
            agree = []
            for j, o in enumerate(confident):
                if j == i:
                    continue
                if len(o["scores"]) == 0:
                    agree.append(0.0)
                    continue
                iou = box_iou(d["boxes"], o["boxes"])
                iou[d["labels"][:, None] != o["labels"][None, :]] = 0
                agree.append(float((iou.max(1) >= agree_iou).mean()))
            feats[i, 3] = float(np.mean(agree))
        elif k == 1:
            feats[i, 3] = 1.0
        feats[i, 4] = 1.0 if n else 0.0
        feats[i, 5] = top5_bq[i]
    return feats

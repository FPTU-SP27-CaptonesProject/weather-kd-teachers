"""YOLO26 target-cache adapter: detector-agnostic detections with the full class-score vector.

Frozen inference protocol ``yolo26-end2end-topk-v1`` (defined once in ``wkd_data.detect_protocol`` and
used by every teacher and student run):

* shared letterbox preprocessing from ``wkd_data.preprocess``;
* the YOLO26 **one-to-one (end-to-end, NMS-free)** head; no NMS is applied;
* per anchor: decoded xyxy box + sigmoid class-score vector (C = 10); the anchors with the highest
  max-class score (``>= conf_min``) are kept, at most ``max_det`` per image;
* ``box_quality`` = IoU between the one-to-one box and the one-to-many box predicted at the same
  anchor (a localisation-consistency score in [0, 1]); ``scores`` = max class score.

Ultralytics' high-level ``predict`` returns only the arg-max class, so the raw head outputs are used.
Non-YOLO26 (no one-to-one head, e.g. YOLO11) checkpoints are rejected.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from wkd_data.detect_protocol import DETECTOR_FAMILY, INFERENCE_PROTOCOL, end2end_detections  # noqa: F401
from wkd_data.preprocess import boxes_from_letterbox, letterbox
from wkd_data.reader import DataRelease

LOG = logging.getLogger("wkd.teachers.predict")


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def is_yolo26(model) -> bool:
    head = model.model[-1]
    yaml_file = str((getattr(model, "yaml", {}) or {}).get("yaml_file", ""))
    return getattr(head, "one2one_cv2", None) is not None and "yolo26" in yaml_file.lower()


def assert_yolo26(model, what: str = "model") -> None:
    if not is_yolo26(model):
        yaml_file = (getattr(model, "yaml", {}) or {}).get("yaml_file")
        raise RuntimeError(f"{what} is not a YOLO26 end-to-end detector (yaml {yaml_file!r}); protocol v4 rejects "
                           "YOLO11/YOLOv8 artifacts")


def raw_branches(model, x: torch.Tensor) -> dict:
    """Run the model and return the head's raw {"one2many": ..., "one2one": ...} dict."""
    out = model(x)
    preds = out[1] if isinstance(out, (list, tuple)) else out
    if not isinstance(preds, dict) or "one2one" not in preds:
        raise RuntimeError("unexpected YOLO26 head output: no one-to-one branch")
    return preds


def load_yolo_model(weights: str, device: torch.device, half: bool):
    from ultralytics import YOLO

    model = YOLO(str(weights)).model  # no fuse(): fusion would drop the one-to-many branch
    assert_yolo26(model, str(weights))
    model = model.to(device).eval()
    if half:
        model = model.half()
    return model


class TeacherPredictor:
    def __init__(self, weights: str | None, input_size: int, pad_value: int = 114, device: str = "auto",
                 half: bool = True, conf_min: float = 0.05, max_det: int = 100, batch_size: int = 16,
                 model=None, **_ignored):
        self.device = resolve_device(device)
        self.half = half and self.device.type == "cuda"
        if model is None:
            model = load_yolo_model(weights, self.device, self.half)
        else:
            assert_yolo26(model)
            model = model.to(self.device).eval()
        self.model = model
        self.head = self.model.model[-1]
        self.nc = int(self.head.nc)
        self.input_size = int(input_size)
        self.pad_value = int(pad_value)
        self.conf_min, self.max_det = float(conf_min), int(max_det)
        self.batch_size = batch_size

    @torch.inference_mode()
    def predict_arrays(self, images: list[np.ndarray]) -> list[dict]:
        lbs = [letterbox(im, self.input_size, self.pad_value) for im in images]
        x = torch.from_numpy(np.stack([lb[0] for lb in lbs])).to(self.device)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = (x.half() if self.half else x.float()) / 255.0
        branches = raw_branches(self.model, x)
        dets = end2end_detections(branches, self.head.stride.tolist(), int(self.head.reg_max), self.conf_min,
                                  self.max_det)
        res = []
        for b, d in enumerate(dets):
            if d["probs"].shape[-1] != self.nc:
                raise RuntimeError(f"unexpected head output: {d['probs'].shape[-1]} classes != nc={self.nc}")
            res.append({
                "boxes": boxes_from_letterbox(d["boxes"].cpu().numpy(), lbs[b][1]).astype(np.float32),
                "scores": d["scores"].cpu().numpy().astype(np.float32),
                "labels": d["labels"].cpu().numpy().astype(np.int64),
                "probs": d["probs"].cpu().numpy().astype(np.float32),
                "box_quality": d["box_quality"].cpu().numpy().astype(np.float32),
            })
        return res

    def predict_rows(self, release: DataRelease, rows: list[dict], log_every: int = 2000) -> list[dict]:
        out: list[dict] = []
        release.prefetch(rows)
        with ThreadPoolExecutor(max_workers=4) as pool:
            batches = [rows[i: i + self.batch_size] for i in range(0, len(rows), self.batch_size)]
            nxt = pool.submit(lambda b: [release.load_image(r) for r in b], batches[0]) if batches else None
            for bi in range(len(batches)):
                imgs = nxt.result()
                if bi + 1 < len(batches):
                    nxt = pool.submit(lambda b: [release.load_image(r) for r in b], batches[bi + 1])
                out.extend(self.predict_arrays(imgs))
                if log_every and (bi * self.batch_size) % log_every < self.batch_size and bi:
                    LOG.info("  predicted %d / %d", len(out), len(rows))
        return out

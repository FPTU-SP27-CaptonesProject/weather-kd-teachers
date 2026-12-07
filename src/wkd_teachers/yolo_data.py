"""Materialise manifests as an Ultralytics YOLO dataset (images + normalised labels + list files)."""
from __future__ import annotations

import logging
from pathlib import Path

from wkd_data.reader import DataRelease

LOG = logging.getLogger("wkd.teachers.data")


class YoloExport:
    """One shared image/label pool; one list file per manifest.

    Layout (Ultralytics finds labels by replacing ``/images/`` with ``/labels/``)::

        <root>/images/<sample_id>.<ext>   <root>/labels/<sample_id>.txt   <root>/lists/<manifest>.txt
    """

    def __init__(self, release: DataRelease, root: str | Path):
        self.release = release
        self.root = Path(root)
        (self.root / "images").mkdir(parents=True, exist_ok=True)
        (self.root / "labels").mkdir(parents=True, exist_ok=True)
        (self.root / "lists").mkdir(parents=True, exist_ok=True)

    def image_path(self, row: dict) -> Path:
        return self.root / "images" / f"{row['sample_id']}{self.release.image_suffix(row)}"

    def _write_row(self, row: dict) -> Path:
        img = self.image_path(row)
        if not img.exists():
            tmp = img.with_suffix(img.suffix + ".part")
            tmp.write_bytes(self.release.image_bytes(row))  # byte copy, no re-encoding
            tmp.replace(img)
        lab = self.root / "labels" / f"{row['sample_id']}.txt"
        if not lab.exists():
            w, h = row["width"], row["height"]
            lines = []
            for (x1, y1, x2, y2), c in zip(row["boxes"], row["labels"]):
                lines.append(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            lab.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return img

    def export_manifest(self, name: str, limit: int | None = None) -> Path:
        rows = self.release.manifest(name, limit=limit)
        self.release.prefetch(rows)
        paths = []
        for i, r in enumerate(rows):
            paths.append(self._write_row(r))
            if i and i % 5000 == 0:
                LOG.info("  %s: %d / %d", name, i, len(rows))
        lst = self.root / "lists" / f"{name}.txt"
        lst.write_text("\n".join(str(p.resolve()) for p in paths) + "\n", encoding="utf-8")
        LOG.info("exported %s: %d images", name, len(paths))
        return lst

    def dataset_yaml(self, name: str, train_list: Path, val_list: Path) -> Path:
        import yaml

        names = {i: c for i, c in enumerate(self.release.classes)}
        cfg = {"path": str(self.root.resolve()), "train": str(train_list.resolve()), "val": str(val_list.resolve()),
               "names": names}
        out = self.root / f"{name}.yaml"
        out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        return out

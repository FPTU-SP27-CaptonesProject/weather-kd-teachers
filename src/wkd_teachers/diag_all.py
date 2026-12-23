"""Diagnostic T_all (outside protocol v4): one teacher on the union of the four teacher train sets.

Two sampling modes, same init, recipe, optimiser-step budget, warm-up (in steps) and evaluator as the teachers:

    nat  natural union: every image once per epoch, so each set gets steps in proportion to its size.
    bal  balanced: every epoch lists ``per_set`` images of each set (stratified repetition: each image of a set
         appears floor(per_set / n) or one more times, the extra ones drawn without replacement with a fixed seed),
         so each set is 1/k of the images seen.  Repeated paths in an Ultralytics list file are kept as separate
         samples (checked after training: dataset length == list length).

Nothing here is a protocol artifact: T_all never reaches the student caches or a handoff.
"""
from __future__ import annotations

import math
import random

MODES = ("nat", "bal")


def diag_plan(sizes: dict[str, int], mode: str, *, batch: int, steps: int, warmup_steps: float,
              close_share: float, bal_epochs: int = 3) -> dict:
    """Training length of T_all-<mode> for train-set sizes ``sizes`` (set name -> images).

    nat: epochs = round(steps / batches_per_epoch) over the union (as ``pipeline.budget_plan``).
    bal: ``bal_epochs`` epochs of k * per_set images, per_set = ceil(steps * batch / (k * bal_epochs)).
    Warm-up is a fixed number of optimiser steps (``warmup_epochs`` = warmup_steps / batches_per_epoch);
    close_mosaic keeps the teachers' share of epochs (at least 1 epoch when the share is > 0).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if not sizes or min(sizes.values()) < 1:
        raise ValueError(f"every train set needs images, got {sizes}")
    k = len(sizes)
    if mode == "nat":
        images = sum(sizes.values())
        nb = max(1, math.ceil(images / batch))
        epochs = max(1, round(steps / nb))
        per_set = None
        draws = {s: n * epochs for s, n in sizes.items()}
    else:
        epochs = int(bal_epochs)
        if epochs < 1:
            raise ValueError(f"bal_epochs must be >= 1, got {bal_epochs}")
        per_set = math.ceil(steps * batch / (k * epochs))
        images = k * per_set
        nb = max(1, math.ceil(images / batch))
        draws = {s: per_set * epochs for s in sizes}
    close = max(1, round(close_share * epochs)) if close_share > 0 else 0
    return {
        "mode": mode, "sets": dict(sizes), "images_per_epoch": images, "per_set_per_epoch": per_set,
        "batches_per_epoch": nb, "epochs": epochs, "steps": epochs * nb, "target_steps": int(steps),
        "warmup_steps": float(warmup_steps), "draws_per_set": draws,
        "passes_per_image": {s: round(draws[s] / sizes[s], 2) for s in sizes},
        "share_of_draws": {s: round(draws[s] / sum(draws.values()), 4) for s in sizes},
        "overrides": {"epochs": epochs, "warmup_epochs": round(float(warmup_steps) / nb, 4),
                      "close_mosaic": close, "patience": 0},
    }


def balanced_list(paths_by_set: dict[str, list[str]], per_set: int, seed: int) -> list[str]:
    """``per_set`` entries per set: every path floor(per_set / n) times, plus a seeded draw without replacement
    for the remainder.  Deterministic for a given seed; order within the list does not matter (the loader shuffles)."""
    rng = random.Random(seed)
    out: list[str] = []
    for name in sorted(paths_by_set):
        paths = list(paths_by_set[name])
        if not paths:
            raise ValueError(f"{name}: empty train set")
        q, r = divmod(int(per_set), len(paths))
        out += paths * q + rng.sample(paths, r)
    return out

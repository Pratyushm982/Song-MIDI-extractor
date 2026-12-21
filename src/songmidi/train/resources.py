"""Training budget (D6) and laptop safety (D24): checked before any training starts."""

from __future__ import annotations

from collections.abc import Callable

from songmidi.resources import ON_KAGGLE

MAX_PARAMS_M = 10.0  # D6: models stay moderate
LAPTOP = {"batch_size": 2, "num_workers": 2}  # D6 laptop caps (VRAM is capped by light mode)


def check_budget(stage: dict, n_params: int, overfit_test: bool, allow_laptop: bool,
                 echo: Callable[[str], None] = print) -> dict:
    """Refuse oversized models and real training on the laptop; clamp laptop batch/workers.
    Returns the stage settings to use."""
    if n_params / 1e6 > MAX_PARAMS_M:
        raise RuntimeError(f"{n_params / 1e6:.1f}M params is above the {MAX_PARAMS_M}M budget (D6)")
    if ON_KAGGLE:
        return stage
    if not (overfit_test or allow_laptop):
        raise RuntimeError("training runs on Kaggle (D24). On the laptop only "
                           "--overfit-test is allowed; --allow-laptop overrides after asking.")
    stage = dict(stage)
    for key, cap in LAPTOP.items():
        if stage.get(key, 0) > cap:
            echo(f"laptop: {key} {stage[key]} -> {cap} (D6)")
            stage[key] = cap
    return stage

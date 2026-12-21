"""Generic training loop: AMP, gradient clipping, warm-up + cosine LR, validation-driven early
stopping, best/last checkpoints, CSV + TensorBoard logs, resume. Model-agnostic: the caller
passes forward/loss/validate/save functions (hFT in train/hft.py, our own model in Phase 13)."""

from __future__ import annotations

import csv
import math
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import torch


def lr_lambda(warmup: int, total: int, floor: float = 0.05) -> Callable[[int], float]:
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        t = min(1.0, (step - warmup) / max(1, total - warmup))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))

    return f


class Logger:
    """Appends rows to <log_dir>/<name>.csv and scalars to TensorBoard (if installed)."""

    def __init__(self, log_dir: Path) -> None:
        log_dir.mkdir(parents=True, exist_ok=True)
        self.dir = log_dir
        try:
            from torch.utils.tensorboard import SummaryWriter

            self.tb = SummaryWriter(str(log_dir))
        except ImportError:
            self.tb = None

    def log(self, name: str, step: int, values: dict[str, float]) -> None:
        path = self.dir / f"{name}.csv"
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["step", *values])
            if new:
                w.writeheader()
            w.writerow({"step": step, **values})
        if self.tb:
            for k, v in values.items():
                self.tb.add_scalar(f"{name}/{k}", v, step)

    def close(self) -> None:
        if self.tb:
            self.tb.close()


def fit(net: torch.nn.Module, batches: Iterator[dict], forward: Callable, loss_fn: Callable,
        stage: dict, out_dir: Path, log_dir: Path, save_best: Callable[[Path], None],
        validate: Callable[[], dict[str, float]] | None = None, resume: bool = False,
        ema: torch.optim.swa_utils.AveragedModel | None = None,
        echo: Callable[[str], None] = print) -> dict:
    """Train until stage["steps"] or early stop. validate() returns metrics with a "score"
    (higher is better); the best score's weights go to out_dir/best.pt via save_best.

    stage keys: steps, lr, warmup, eval_every, patience, log_every, clip, weight_decay,
    max_hours (optional: stop after this much wall time, with a last validation),
    lr_by_time (optional, needs max_hours: the LR decay also follows the clock, so it always
    finishes; a resumed run restarts the clock). ema: averaged copy of net, updated every step
    and kept in last.pt; the caller's validate/save_best read it."""
    device = next(net.parameters()).device
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=stage["lr"], weight_decay=stage.get("weight_decay", 0.0))
    started, max_s = time.perf_counter(), stage.get("max_hours", math.inf) * 3600
    decay = lr_lambda(stage.get("warmup", 0), stage["steps"])

    def lr_at(step: int) -> float:
        if not stage.get("lr_by_time") or step < stage.get("warmup", 0):
            return decay(step)
        return decay(max(step, int((time.perf_counter() - started) / max_s * stage["steps"])))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    use_amp = device.type == "cuda" and stage.get("amp", True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    out_dir.mkdir(parents=True, exist_ok=True)
    last = out_dir / "last.pt"
    logger = Logger(log_dir)
    step, best, bad = 0, -math.inf, 0
    if resume and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        if ema is not None:
            ema.load_state_dict(ck["ema"])
        step, best, bad = ck["step"], ck["best"], ck["bad"]
        echo(f"resumed at step {step} (best {best:.4f})")

    def evaluate() -> bool:
        """Validate, keep the best, return True when patience has run out."""
        nonlocal best, bad
        if validate is None:
            return False
        t0 = time.perf_counter()
        m = validate()
        net.train()
        if m["score"] > best:
            best, bad = m["score"], 0
            save_best(out_dir / "best.pt")
        else:
            bad += 1
        logger.log("valid", step, {**m, "best": best})
        echo(f"step {step}: " + "  ".join(f"{k} {v:.4f}" for k, v in m.items())
             + f"  (best {best:.4f}, {time.perf_counter() - t0:.0f} s)")
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "step": step, "best": best, "bad": bad,
                    **({"ema": ema.state_dict()} if ema is not None else {})}, last)
        return bad >= stage.get("patience", 1_000_000)

    if step == 0 and evaluate():  # step-0 score = the starting model: never end up worse
        return {"best": best, "steps": 0, "losses": []}
    net.train()
    losses: list[float] = []
    t0, log_every = time.perf_counter(), stage.get("log_every", 50)
    started = time.perf_counter()
    while step < stage["steps"]:
        if time.perf_counter() - started > max_s:
            echo(f"time limit: {stage['max_hours']} h reached at step {step}")
            if validate and step % stage["eval_every"]:
                evaluate()  # score the last weights too, so nothing trained is lost
            break
        batch = next(batches)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            out = forward(batch)
        loss, parts = loss_fn(out, batch)  # float32, outside autocast
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(params, stage.get("clip", 1.0))
        scaler.step(opt)
        scaler.update()
        sched.step()
        if ema is not None:
            ema.update_parameters(net)
        step += 1
        losses.append(float(loss.detach()))
        if step % log_every == 0 or step == stage["steps"]:
            sec = (time.perf_counter() - t0) / log_every
            mean = sum(losses[-log_every:]) / len(losses[-log_every:])
            logger.log("train", step, {"loss": mean, "lr": sched.get_last_lr()[0],
                                       "grad_norm": float(gnorm), "sec_per_step": sec, **parts})
            mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            echo(f"step {step}/{stage['steps']}  loss {mean:.4f}  "
                 f"{sec:.2f} s/step  peak {mem:.2f} GB")
            t0 = time.perf_counter()
        if validate and (step % stage["eval_every"] == 0 or step == stage["steps"]):
            if evaluate():
                echo(f"early stop: no improvement in {bad} evaluations")
                break
    logger.close()
    return {"best": best, "steps": step, "losses": losses}

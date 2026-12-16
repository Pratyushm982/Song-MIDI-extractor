"""Train and evaluate the hand-split GRU (Phase 11). Training runs on Kaggle (D24); the laptop
runs only --overfit-test. Evaluation compares middle-C split, the Phase 4 rules and the model
on the held-out test pieces and writes results/hands.csv."""

from __future__ import annotations

import csv
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from songmidi.data.hands_data import load_hands, performances
from songmidi.models.hands import HandsGRU, note_features, predict_right
from songmidi.pipeline.hands_rule import split_hands
from songmidi.train.loop import fit
from songmidi.train.resources import check_budget


def augment(notes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Pitch shift, tempo stretch and duration change (transcribed offsets differ from
    played ones), keeping the order of notes."""
    n = notes.copy()
    shift = rng.integers(-4, 5)
    n[:, 2] = np.clip(n[:, 2] + shift, 21, 108)
    t0 = n[0, 0]
    stretch = rng.uniform(0.8, 1.25)
    dur = (n[:, 1] - n[:, 0]) * rng.uniform(0.5, 2.0)
    n[:, 0] = t0 + (n[:, 0] - t0) * stretch
    n[:, 1] = n[:, 0] + dur
    n[:, 3] = np.clip(n[:, 3] + rng.normal(0, 8, len(n)), 1, 127)
    return n


def make_batch(items: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, torch.Tensor]:
    t = max(len(x) for x, _ in items)
    pitch = torch.zeros(len(items), t, dtype=torch.long)
    feats = torch.zeros(len(items), t, note_features(items[0][0][:1])[1].shape[1])
    label = torch.full((len(items), t), -1.0)
    for i, (notes, lab) in enumerate(items):
        p, f = note_features(notes)
        pitch[i, : len(p)] = torch.from_numpy(p)
        feats[i, : len(p)] = torch.from_numpy(f)
        label[i, : len(p)] = torch.from_numpy(lab.astype(np.float32))
    return {"pitch": pitch, "feats": feats, "label": label}


def windows(perfs: list[tuple[np.ndarray, np.ndarray]], batch_size: int, window: int,
            seed: int = 0, aug: bool = True) -> Iterator[dict[str, torch.Tensor]]:
    rng = np.random.default_rng(seed)
    sizes = np.array([len(n) for n, _ in perfs], dtype=np.float64)
    prob = sizes / sizes.sum()  # longer performances are sampled more (per note, fair)
    while True:
        items = []
        for k in rng.choice(len(perfs), size=batch_size, p=prob):
            notes, lab = perfs[k]
            a = int(rng.integers(0, max(1, len(notes) - window + 1)))
            w_notes, w_lab = notes[a:a + window], lab[a:a + window]
            items.append((augment(w_notes, rng) if aug else w_notes, w_lab))
        yield make_batch(items)


def accuracy(pred: list[np.ndarray], perfs: list[tuple[np.ndarray, np.ndarray]]) -> float:
    right = total = 0
    for p, (_, lab) in zip(pred, perfs, strict=True):
        m = lab >= 0
        right += int((p[m] == (lab[m] == 1)).sum())
        total += int(m.sum())
    return right / max(1, total)


def load_hands_net(path: Path, device: str = "cpu") -> HandsGRU:
    ck = torch.load(path, map_location=device, weights_only=False)
    net = HandsGRU(**ck["params"]).to(device)
    net.load_state_dict(ck["model"])
    return net.eval()


def evaluate(cfg: dict, net: HandsGRU | None, split: str = "test", device: str = "cpu",
             echo: Callable[[str], None] = print) -> list[dict]:
    """Note accuracy of middle-C split, rules and (if given) the model on one split."""
    perfs = performances(load_hands(Path(cfg["data"]["out"])), split)
    methods: dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "middle_c": lambda n: n[:, 2] >= 60,
        "rules": split_hands,
    }
    if net is not None:
        methods["hands_gru"] = lambda n: predict_right(net, n, device)
    n_notes = sum(int((lab >= 0).sum()) for _, lab in perfs)
    rows = []
    for name, fn in methods.items():
        acc = accuracy([fn(n) for n, _ in perfs], perfs)
        rows.append({"split": split, "method": name, "accuracy": round(acc, 4),
                     "performances": len(perfs), "notes": n_notes})
        echo(f"{split} {name}: {acc:.4f} ({len(perfs)} performances, {n_notes} notes)")
    return rows


def write_results(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(cfg: dict, overfit_test: bool = False, allow_laptop: bool = False, resume: bool = False,
        echo: Callable[[str], None] = print) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    net = HandsGRU(**cfg["model"]).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    stage = check_budget(dict(cfg["train"]), n_params, overfit_test, allow_laptop, echo)
    echo(f"hands_gru: {n_params / 1e6:.2f}M params on {device}")
    data = load_hands(Path(cfg["data"]["out"]))
    train, valid = performances(data, "train"), performances(data, "valid")
    out_dir, log_dir = Path(cfg["out"]), Path(cfg["runs"])

    def forward(b: dict) -> torch.Tensor:
        return net(b["pitch"].to(device), b["feats"].to(device))

    def loss_fn(logits: torch.Tensor, b: dict) -> tuple[torch.Tensor, dict]:
        lab = b["label"].to(device)
        m = lab >= 0
        loss = F.binary_cross_entropy_with_logits(logits.float()[m], lab[m])
        return loss, {}

    def save_best(path: Path) -> None:
        torch.save({"model": net.state_dict(), "params": cfg["model"]}, path)

    if overfit_test:
        batch = make_batch([(n[:128], lab[:128]) for n, lab in train[:4]])
        stage.update(steps=300, eval_every=10**9, warmup=0, log_every=50)
        res = fit(net, iter(lambda: batch, None), forward, loss_fn, stage, out_dir / "overfit",
                  log_dir / "overfit", save_best=lambda p: None, echo=echo)
        first, last = np.mean(res["losses"][:10]), np.mean(res["losses"][-10:])
        ok = last < 0.5 * first
        echo(f"overfit test: loss {first:.4f} -> {last:.4f} -> {'PASS' if ok else 'FAIL'}")
        return {"pass": bool(ok)}

    def validate() -> dict[str, float]:
        net.eval()
        acc = accuracy([predict_right(net, n, device) for n, _ in valid], valid)
        return {"valid_acc": acc, "score": acc}

    batches = windows(train, stage["batch_size"], stage["window"])
    res = fit(net, batches, forward, loss_fn, stage, out_dir, log_dir, save_best, validate,
              resume=resume, echo=echo)
    best = load_hands_net(out_dir / "best.pt", device)
    rows = evaluate(cfg, best, "valid", device, echo) + evaluate(cfg, best, "test", device, echo)
    write_results(rows, Path(cfg["results"]))
    return res

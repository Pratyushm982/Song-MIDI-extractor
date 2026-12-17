"""Train our own CRNN from scratch on MAESTRO (Phase 12 short run, Phase 13 full run).
Real training runs on Kaggle (D24); the laptop runs only --overfit-test."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from songmidi.audio.io import load_audio
from songmidi.data.dataset import SegmentDataset, pick_subset, read_manifest
from songmidi.data.labels import midi_to_notes
from songmidi.eval.metrics import score
from songmidi.inference.base import FramePredictions
from songmidi.inference.crnn_runner import CRNNTranscriber
from songmidi.models.crnn import OwnCRNN, crnn_loss
from songmidi.pipeline.postprocess import decode_notes
from songmidi.train.loop import fit
from songmidi.train.resources import check_budget
from songmidi.types import FPS, SAMPLE_RATE


def _cycle(loader: DataLoader) -> Iterator[dict]:
    while True:
        yield from loader


def make_validator(runner: CRNNTranscriber, manifest: str, n_pieces: int,
                   max_seconds: float) -> Callable[[], dict[str, float]]:
    """Note F1 (onsets) on the first max_seconds of fixed MAESTRO validation pieces."""
    pieces = pick_subset(read_manifest(manifest, "validation"), n_pieces)
    cache = []
    for p in pieces:
        audio = load_audio(p["audio"])[: int(max_seconds * SAMPLE_RATE)]
        ref = midi_to_notes(p["midi"])
        cache.append((audio, ref[ref[:, 0] < max_seconds]))

    def validate() -> dict[str, float]:
        f1 = [score(ref, decode_notes(runner.transcribe(a, SAMPLE_RATE)))["note_f1"]
              for a, ref in cache]
        return {"note_f1": float(np.mean(f1)), "score": float(np.mean(f1))}

    return validate


def memorised_f1(net: OwnCRNN, items: list[dict], device: str) -> float:
    """Note F1 of the model in eval mode against the decoded labels of the same segments.
    Catches models that only fit in train mode (e.g. leaning on BatchNorm batch statistics)."""
    runner, f1 = CRNNTranscriber(net=net, device=device), []
    for it in items:
        ref = decode_notes(FramePredictions(it["onset"].numpy(), it["frame"].numpy(),
                                            it["offset"].numpy(), it["velocity"].numpy() * 127,
                                            FPS))
        est = decode_notes(runner.transcribe(it["audio"].numpy(), SAMPLE_RATE))
        f1.append(score(ref, est)["note_f1"] if len(ref) else float(len(est) == 0))
    return float(np.mean(f1))


def run(cfg: dict, overfit_test: bool = False, allow_laptop: bool = False, resume: bool = False,
        max_hours: float | None = None, echo: Callable[[str], None] = print) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    params = dict(cfg["model"])
    if overfit_test:  # memorising needs no regularisation
        params["dropout"] = cfg["overfit"].get("dropout", params["dropout"])
    net = OwnCRNN(**params).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    echo(f"own_crnn: {n_params / 1e6:.2f}M params on {device}")
    out_dir, log_dir = Path(cfg["out"]), Path(cfg["runs"])
    manifest = cfg["data"]["maestro_manifest"]
    seg = cfg["data"]["segment_seconds"]

    def forward(b: dict) -> dict[str, torch.Tensor]:
        return net(b["audio"].to(device, non_blocking=True))

    def loss_fn(out: dict, b: dict) -> tuple[torch.Tensor, dict]:
        keys = ("onset", "offset", "frame", "velocity")
        tgt = {k: b[k].to(device, non_blocking=True) for k in keys}
        return crnn_loss(out, tgt, cfg["train"].get("onset_weight", 1.0))

    def save_best(path: Path) -> None:
        torch.save({"model": net.state_dict(), "params": cfg["model"]}, path)

    if overfit_test:
        o = cfg["overfit"]
        stage = check_budget(dict(o), n_params, True, allow_laptop, echo)
        ds = SegmentDataset(manifest, "train", seg, random=False)
        idx = np.linspace(0, len(ds) - 1, o["segments"]).round().astype(int).tolist()
        batches = _cycle(DataLoader(Subset(ds, idx), batch_size=stage["batch_size"], shuffle=True,
                                    drop_last=True))
        res = fit(net, batches, forward, loss_fn, stage, out_dir / "overfit", log_dir / "overfit",
                  save_best=lambda p: None, echo=echo)
        first, last = np.mean(res["losses"][:10]), np.mean(res["losses"][-10:])
        f1 = memorised_f1(net, [ds[i] for i in idx], device)  # eval mode, decoded notes
        ok = last < o["max_loss_ratio"] * first and f1 >= o["min_note_f1"]
        echo(f"overfit test: loss {first:.4f} -> {last:.4f} "
             f"(must be < {o['max_loss_ratio']} x start), memorised note F1 {f1:.3f} "
             f"(must be >= {o['min_note_f1']}) -> {'PASS' if ok else 'FAIL'}")
        return {"pass": bool(ok), "note_f1": f1}

    stage = check_budget(dict(cfg["train"]), n_params, False, allow_laptop, echo)
    if max_hours is not None:
        stage["max_hours"] = max_hours
    ds = SegmentDataset(manifest, "train", seg, augment=cfg["data"].get("augment", False))
    sampler = torch.utils.data.RandomSampler(ds, replacement=True,
                                             num_samples=stage["steps"] * stage["batch_size"])
    loader = DataLoader(ds, batch_size=stage["batch_size"], sampler=sampler,
                        num_workers=stage["num_workers"], drop_last=True, pin_memory=True,
                        persistent_workers=stage["num_workers"] > 0)
    v = cfg["validation"]
    validate = make_validator(CRNNTranscriber(net=net, device=device), manifest, v["pieces"],
                              v["seconds"])
    return fit(net, _cycle(loader), forward, loss_fn, stage, out_dir, log_dir, save_best,
               validate, resume=resume, echo=echo)

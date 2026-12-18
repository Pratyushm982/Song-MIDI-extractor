"""Train our own CRNN from scratch on MAESTRO (Phase 12 short run, Phase 13 full run).
Real training runs on Kaggle (D24); the laptop runs only --overfit-test."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset, WeightedRandomSampler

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


def validation_cache(sets: dict[str, str], n_pieces: int, max_seconds: float
                     ) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """{set name: [(audio, reference notes)]} for the first max_seconds of fixed pieces."""
    cache = {}
    for name, manifest in sets.items():
        cache[name] = []
        for p in pick_subset(read_manifest(manifest, "validation"), n_pieces):
            ref = midi_to_notes(p["midi"])
            cache[name].append((load_audio(p["audio"])[: int(max_seconds * SAMPLE_RATE)],
                                ref[ref[:, 0] < max_seconds]))
    return cache


def make_validator(runner: CRNNTranscriber, cache: dict) -> Callable[[], dict[str, float]]:
    """Note F1 per validation set; score = mean over the sets."""

    def validate() -> dict[str, float]:
        m = {f"{k}_f1": float(np.mean([score(ref, decode_notes(runner.transcribe(a, SAMPLE_RATE)))
                                       ["note_f1"] for a, ref in v])) for k, v in cache.items()}
        m["score"] = float(np.mean(list(m.values())))
        return m

    return validate


def tune_thresholds(runner: CRNNTranscriber, cache: dict, onsets: list[float],
                    frames: list[float], echo: Callable[[str], None]) -> dict[str, float]:
    """Grid-search the onset/frame thresholds on the validation sets (mean note F1)."""
    preds = [(runner.transcribe(a, SAMPLE_RATE), ref) for v in cache.values() for a, ref in v]
    best = (-1.0, 0.5, 0.5)
    for t_on in onsets:
        for t_fr in frames:
            f1 = float(np.mean([score(ref, decode_notes(p, thr_onset=t_on, thr_frame=t_fr))
                                ["note_f1"] for p, ref in preds]))
            echo(f"threshold onset {t_on:.2f} frame {t_fr:.2f}: validation note F1 {f1:.4f}")
            best = max(best, (f1, t_on, t_fr))
    echo(f"best thresholds: onset {best[1]}, frame {best[2]} (note F1 {best[0]:.4f})")
    return {"onset": best[1], "frame": best[2], "note_f1": best[0]}


def train_loader(cfg: dict, stage: dict) -> DataLoader:
    """data.mix absent: MAESTRO train only. Otherwise a weighted mix of clean MAESTRO,
    augmented MAESTRO (Phase 5 room/EQ/noise/codec chain) and the other-piano renders
    (augmented too), e.g. {clean: 0.4, augmented: 0.3, robust: 0.3}."""
    d, seg = cfg["data"], cfg["data"]["segment_seconds"]
    n = stage["steps"] * stage["batch_size"]
    if "mix" not in d:
        ds = SegmentDataset(d["maestro_manifest"], "train", seg, augment=d.get("augment", False))
        sampler = torch.utils.data.RandomSampler(ds, replacement=True, num_samples=n)
    else:
        parts = {"clean": SegmentDataset(d["maestro_manifest"], "train", seg),
                 "augmented": SegmentDataset(d["maestro_manifest"], "train", seg, augment=True),
                 "robust": SegmentDataset(d["robust_manifest"], "train", seg, augment=True)}
        parts = {k: v for k, v in parts.items() if d["mix"].get(k, 0) > 0}
        ds = ConcatDataset(list(parts.values()))
        weights = [d["mix"][k] / len(v) for k, v in parts.items() for _ in range(len(v))]
        sampler = WeightedRandomSampler(weights, num_samples=n, replacement=True)
    return DataLoader(ds, batch_size=stage["batch_size"], sampler=sampler,
                      num_workers=stage["num_workers"], drop_last=True, pin_memory=True,
                      persistent_workers=stage["num_workers"] > 0)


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

    def save_best(path: Path, thresholds: dict | None = None) -> None:
        ck = {"model": net.state_dict(), "params": cfg["model"]}
        if thresholds:
            ck["thresholds"] = thresholds  # applied by CRNNTranscriber (pipeline decodes at 0.5)
        torch.save(ck, path)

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
    v = cfg["validation"]
    cache = validation_cache(v.get("sets", {"maestro": manifest}), v["pieces"], v["seconds"])
    runner = CRNNTranscriber(net=net, device=device)
    res = fit(net, _cycle(train_loader(cfg, stage)), forward, loss_fn, stage, out_dir, log_dir,
              save_best, make_validator(runner, cache), resume=resume, echo=echo)
    if "thresholds" in cfg:  # Phase 13: tune the note thresholds of the best checkpoint
        net.load_state_dict(torch.load(out_dir / "best.pt", map_location=device)["model"])
        t = cfg["thresholds"]
        res["thresholds"] = tune_thresholds(runner, cache, t["onset"], t["frame"], echo)
        save_best(out_dir / "best.pt", res["thresholds"])
    return res

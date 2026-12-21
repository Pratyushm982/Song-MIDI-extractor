"""Fine-tuning hFT-Transformer on robust piano audio (Phase 6): data, features, freezing,
validation and the stage A -> stage B schedule. The generic loop lives in train/loop.py."""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import torch
import torchaudio
from torch.utils.data import ConcatDataset, DataLoader, Subset, WeightedRandomSampler

from songmidi.audio.io import load_audio
from songmidi.data.dataset import SegmentDataset, pick_subset, read_manifest
from songmidi.data.labels import midi_to_notes, notes_to_hft_labels
from songmidi.eval.metrics import score
from songmidi.inference.hft_runner import HFTTranscriber
from songmidi.models.hft import CONFIG, build_model
from songmidi.pipeline.postprocess import decode_notes
from songmidi.train.loop import fit
from songmidi.train.losses import hft_loss
from songmidi.train.resources import check_budget
from songmidi.types import FPS, HOP_LENGTH, SAMPLE_RATE

MARGIN, N_FRAME = CONFIG["margin"], CONFIG["num_frame"]
WINDOW = N_FRAME + 2 * MARGIN  # model input frames: 32 context + 128 labelled + 32 context
SEGMENT_SECONDS = WINDOW * HOP_LENGTH / SAMPLE_RATE  # 3.072 s


def window_labels(notes: np.ndarray, n_frames: int, start: float) -> dict[str, np.ndarray]:
    """Soft hFT labels for the middle N_FRAME frames of a WINDOW-frame segment."""
    return notes_to_hft_labels(notes, n_frames - 2 * MARGIN, start + MARGIN / FPS)


class LogMel(torch.nn.Module):
    """Same features as HFTTranscriber, on a batch of segments: [B, samples] -> [B, 256, WINDOW]."""

    def __init__(self) -> None:
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=CONFIG["sr"], n_fft=CONFIG["n_fft"], win_length=CONFIG["n_fft"],
            hop_length=CONFIG["hop"], pad_mode="constant", n_mels=CONFIG["n_mels"],
            norm="slaney")

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        # float32 even under autocast: fp16 power spectra overflow and log(0 + 1e-8) = -inf
        with torch.autocast(audio.device.type, enabled=False):
            return torch.log(self.mel(audio.float()) + CONFIG["log_offset"])[..., :WINDOW]


def load_net(path: Path, device: str) -> tuple[torch.nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = build_model(ck["params"], device)
    net.load_state_dict(ck["state_dict"])
    return net, ck["params"]


def save_net(net: torch.nn.Module, params: dict, path: Path, meta: dict) -> None:
    """Same {"params", "state_dict"} format as the converted pretrained file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    torch.save({"params": params, "state_dict": state, "meta": meta}, path)


def freeze(net: torch.nn.Module, patterns: list[str]) -> tuple[int, int]:
    """requires_grad=False for parameters whose name matches any regex. Returns (trainable, all)."""
    names = [n for n, _ in net.named_parameters()]
    unused = [pat for pat in patterns if not any(re.search(pat, n) for n in names)]
    if unused:  # a typo here silently trains everything (Kaggle OOM, Phase 6)
        raise ValueError(f"freeze patterns match no parameter: {unused}")
    for name, p in net.named_parameters():
        p.requires_grad = not any(re.search(pat, name) for pat in patterns)
    n_all = sum(p.numel() for p in net.parameters())
    return sum(p.numel() for p in net.parameters() if p.requires_grad), n_all


def _cycle(loader: DataLoader) -> Iterator[dict]:
    while True:
        yield from loader


def train_batches(data: dict, batch_size: int, num_workers: int, steps: int) -> Iterator[dict]:
    """Robust renders (augmented on the fly) mixed with clean MAESTRO (clean_fraction of items)."""
    robust = SegmentDataset(data["robust_manifest"], "train", SEGMENT_SECONDS, augment=True,
                            label_fn=window_labels)
    clean = SegmentDataset(data["maestro_manifest"], "train", SEGMENT_SECONDS,
                           label_fn=window_labels)
    frac = data.get("clean_fraction", 0.3)
    weights = [(1 - frac) / len(robust)] * len(robust) + [frac / len(clean)] * len(clean)
    sampler = WeightedRandomSampler(weights, num_samples=steps * batch_size, replacement=True)
    loader = DataLoader(ConcatDataset([robust, clean]), batch_size=batch_size, sampler=sampler,
                        num_workers=num_workers, drop_last=True,
                        persistent_workers=num_workers > 0, pin_memory=True)
    return _cycle(loader)


def overfit_batches(data: dict, n_segments: int, batch_size: int) -> Iterator[dict]:
    """The same few fixed segments over and over (no augmentation): a model that works must
    memorise them."""
    ds = SegmentDataset(data["robust_manifest"], "train", SEGMENT_SECONDS, random=False,
                        label_fn=window_labels)
    idx = np.linspace(0, len(ds) - 1, n_segments).round().astype(int).tolist()
    return _cycle(DataLoader(Subset(ds, idx), batch_size=batch_size, shuffle=True,
                             drop_last=True))


def make_validator(net: torch.nn.Module, data: dict, n_pieces: int, device: str
                   ) -> Callable[[], dict[str, float]]:
    """Note F1 on fixed validation pieces: robust (train pianos, fixed effects) and clean
    MAESTRO (checks we do not forget). score = mean of the two."""
    sets = {"robust": pick_subset(read_manifest(data["robust_manifest"], "validation"), n_pieces),
            "maestro": pick_subset(read_manifest(data["maestro_manifest"], "validation"),
                                   n_pieces)}
    cache = {k: [(load_audio(p["audio"]), midi_to_notes(p["midi"])) for p in v]
             for k, v in sets.items()}
    runner = HFTTranscriber(net=net, device=device)

    def validate() -> dict[str, float]:
        net.eval()
        m = {f"{k}_f1": float(np.mean([score(ref, decode_notes(runner.transcribe(a, SAMPLE_RATE)))
                                       ["note_f1"] for a, ref in v]))
             for k, v in cache.items()}
        m["score"] = (m["robust_f1"] + m["maestro_f1"]) / 2
        return m

    return validate


def run(cfg: dict, overfit_test: bool = False, allow_laptop: bool = False,
        resume: bool = False, echo: Callable[[str], None] = print) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_root, log_root = Path(cfg["out_dir"]), Path(cfg["log_dir"])
    data = cfg["data"]
    feats = LogMel().to(device)

    def make_fns(net: torch.nn.Module, stage: dict) -> tuple[Callable, Callable]:
        def forward(batch: dict) -> tuple:
            return net(feats(batch["audio"].to(device, non_blocking=True)))

        def loss_fn(out: tuple, batch: dict) -> tuple[torch.Tensor, dict]:
            tgt = {k: batch[k].to(device, non_blocking=True)
                   for k in ("onset", "offset", "frame", "velocity")}
            return hft_loss(out, tgt, stage.get("weight_a", 1.0), stage.get("weight_b", 1.0))

        return forward, loss_fn

    if overfit_test:
        o = cfg["overfit"]
        net, _ = load_net(Path(cfg["init"]), device)
        stage = check_budget(o, sum(p.numel() for p in net.parameters()), True, allow_laptop,
                             echo)
        forward, loss_fn = make_fns(net, stage)
        res = fit(net, overfit_batches(data, o["segments"], stage["batch_size"]), forward,
                  loss_fn, {**stage, "eval_every": 10**9}, out_root / "overfit",
                  log_root / "overfit", save_best=lambda p: None, echo=echo)
        first, final = np.mean(res["losses"][:10]), np.mean(res["losses"][-20:])
        ok = final < o["max_loss_ratio"] * first
        echo(f"overfit test: loss {first:.4f} -> {final:.4f} "
             f"(must be < {o['max_loss_ratio']} x start) -> {'PASS' if ok else 'FAIL'}")
        shutil.rmtree(out_root / "overfit", ignore_errors=True)  # nothing worth keeping
        return {"pass": bool(ok), "first": float(first), "final": float(final)}

    init = Path(cfg["init"])
    results = {}
    for stage in cfg["stages"]:
        out_dir = out_root / stage["name"]
        if (out_dir / "done").exists():
            echo(f"== {stage['name']}: already done, skipping ==")
            init = out_dir / "best.pt"
            continue
        net, params = load_net(init, device)
        trainable, n_all = freeze(net, stage.get("freeze", []))
        stage = check_budget(stage, n_all, False, allow_laptop, echo)
        echo(f"== {stage['name']}: {trainable / 1e6:.2f}M of {n_all / 1e6:.2f}M params train, "
             f"init {init} ==")
        forward, loss_fn = make_fns(net, stage)
        validate = make_validator(net, data, cfg["validation"]["pieces_per_set"], device)
        meta = {"stage": stage["name"], "init": str(init)}
        res = fit(net, train_batches(data, stage["batch_size"], stage["num_workers"],
                                     stage["steps"]),
                  forward, loss_fn, stage, out_dir, log_root / stage["name"],
                  save_best=lambda p, net=net, params=params, meta=meta:
                  save_net(net, params, p, meta),
                  validate=validate, resume=resume, echo=echo)
        (out_dir / "done").write_text(f"{res['best']:.4f}\n")
        results[stage["name"]] = res["best"]
        init = out_dir / "best.pt"
        del net
        torch.cuda.empty_cache()
    shutil.copy(init, out_root / "best.pt")  # the last stage's best (never below its start)
    echo(f"final model: {out_root / 'best.pt'}  (validation scores {results})")
    return results

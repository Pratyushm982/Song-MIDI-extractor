"""hFT-Transformer (Sony, ISMIR 2023), ported: code MIT, checkpoints CC BY-NC-SA 4.0.

The official checkpoint is a pickled nn.Module. `convert_checkpoint` reads it once through
a restricted unpickler and saves a plain state_dict; afterwards only the state_dict is loaded.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import torch

from songmidi.models.hft import model as hft_model

# feature + input settings of the released MAESTRO model (corpus/config.json, make_dataset.py)
CONFIG = {
    "sr": 16000, "hop": 256, "n_fft": 2048, "n_mels": 256, "log_offset": 1e-8,
    "margin": 32, "num_frame": 128, "n_note": 88, "n_velocity": 128,
}


def build_model(params: dict, device: str) -> hft_model.Model_SPEC2MIDI:
    """Build the network from the checkpoint's parameter.json."""
    t, cnn = params["transformer"], params["cnn"]
    enc = hft_model.Encoder_SPEC2MIDI(
        CONFIG["margin"], CONFIG["num_frame"], CONFIG["n_mels"], cnn["channel"], cnn["kernel"],
        t["hid_dim"], t["encoder"]["n_layer"], t["encoder"]["n_head"], t["pf_dim"],
        params["training"]["dropout"], device)
    dec = hft_model.Decoder_SPEC2MIDI(
        CONFIG["num_frame"], CONFIG["n_mels"], CONFIG["n_note"], CONFIG["n_velocity"],
        t["hid_dim"], t["decoder"]["n_layer"], t["decoder"]["n_head"], t["pf_dim"],
        params["training"]["dropout"], device)
    return hft_model.Model_SPEC2MIDI(enc, dec).to(device)


class _RestrictedUnpickler(pickle.Unpickler):
    """Only torch, collections and the ported model classes may be created."""

    def find_class(self, module: str, name: str):
        if module == "model.model_spec2midi":
            return getattr(hft_model, name)
        if module.split(".")[0] in {"torch", "collections"}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name} in hFT checkpoint")


def convert_checkpoint(pkl_path: Path, params_path: Path, out_path: Path) -> Path:
    """Official .pkl -> {"params", "state_dict"} .pt file."""
    with open(pkl_path, "rb") as f:
        net = _RestrictedUnpickler(f).load()
    params = json.loads(Path(params_path).read_text(encoding="utf-8"))
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"params": params, "state_dict": state}, out_path)
    return out_path


def load_pretrained(pt_path: Path, device: str) -> hft_model.Model_SPEC2MIDI:
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
    net = build_model(ckpt["params"], device)
    net.load_state_dict(ckpt["state_dict"])
    return net.eval()

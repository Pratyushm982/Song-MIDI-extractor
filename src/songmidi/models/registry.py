"""Model name -> Transcriber factory. Lazy imports: one model's deps never load another's."""

from __future__ import annotations

from collections.abc import Callable

from songmidi.inference.base import Transcriber


def _hft() -> Transcriber:
    from songmidi.inference.hft_runner import HFTTranscriber

    return HFTTranscriber()


def _hft_ckpt(name: str, path: str) -> Callable[[], Transcriber]:
    def make() -> Transcriber:
        from pathlib import Path

        from songmidi.inference.hft_runner import HFTTranscriber

        return HFTTranscriber(ckpt=Path(path), name=name)

    return make


def _crnn(name: str, path: str) -> Callable[[], Transcriber]:
    def make() -> Transcriber:
        from pathlib import Path

        from songmidi.inference.crnn_runner import CRNNTranscriber

        return CRNNTranscriber(ckpt=Path(path), name=name)

    return make


def _basic_pitch() -> Transcriber:
    from songmidi.inference.basic_pitch_runner import BasicPitchTranscriber

    return BasicPitchTranscriber()


MODELS: dict[str, Callable[[], Transcriber]] = {
    "hft_pretrained": _hft,
    "basic_pitch": _basic_pitch,
    # Phase 6: our fine-tuned checkpoints (trained on Kaggle, copied into checkpoints/)
    "hft_finetuned": _hft_ckpt("hft_finetuned", "checkpoints/hft_finetuned/best.pt"),
    "hft_stage_a": _hft_ckpt("hft_stage_a", "checkpoints/hft_finetuned/stage_a/best.pt"),
    # Phase 12-13: our own CRNN, trained from scratch on Kaggle (full run, Phase 12 short run)
    "own_crnn": _crnn("own_crnn", "checkpoints/own_crnn_full/best.pt"),
    "own_crnn_v2": _crnn("own_crnn_v2", "checkpoints/own_crnn_v2/best.pt"),  # D33
    "own_crnn_short": _crnn("own_crnn_short", "checkpoints/own_crnn/best.pt"),
}


def get_model(name: str) -> Transcriber:
    if name not in MODELS:
        raise KeyError(f"unknown model '{name}', known: {', '.join(MODELS)}")
    return MODELS[name]()

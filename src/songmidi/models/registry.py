"""Model name -> Transcriber factory. Lazy imports: one model's deps never load another's."""

from __future__ import annotations

from collections.abc import Callable

from songmidi.inference.base import Transcriber


def _hft() -> Transcriber:
    from songmidi.inference.hft_runner import HFTTranscriber

    return HFTTranscriber()


def _basic_pitch() -> Transcriber:
    from songmidi.inference.basic_pitch_runner import BasicPitchTranscriber

    return BasicPitchTranscriber()


MODELS: dict[str, Callable[[], Transcriber]] = {
    "hft_pretrained": _hft,
    "basic_pitch": _basic_pitch,
}


def get_model(name: str) -> Transcriber:
    if name not in MODELS:
        raise KeyError(f"unknown model '{name}', known: {', '.join(MODELS)}")
    return MODELS[name]()

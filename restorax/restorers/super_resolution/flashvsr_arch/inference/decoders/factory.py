from __future__ import annotations

from ..config import DecoderConfig

from .tiny import TinyDecoder


def build_decoder(config: DecoderConfig, module):
    config.validate()
    return TinyDecoder(
        module,
        parallel=False,
        parallel_mode=config.tiny_decoder_parallel_mode,
        channels_last=config.tiny_decoder_channels_last,
    )

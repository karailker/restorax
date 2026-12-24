# Vendored FlashVSR+

Source: https://github.com/OpenImagingLab/FlashVSR_Plus at `b515ffc6dba57fdc9ad84c66cadd87d05f27590a`, Apache License 2.0
(see LICENSE). `inference/decoders/tiny_model.py` derives from TAEHV
(https://github.com/madebyollin/taehv, MIT).

Only the streaming inference core is included. Changes from upstream: imports rewritten to this
package, `__init__.py` files trimmed, the Wan VAE decoder, video file input/output, checkpoint
loader and command line left out. Upstream's `models/` is `network/` here, because this repository ignores folders named
`models/`. `flashvsr_attn` comes from `operators/flashvsr_attn`.
The diffusion transformer derives from Wan2.1 (https://github.com/Wan-Video/Wan2.1, Apache-2.0).

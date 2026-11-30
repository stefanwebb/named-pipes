"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

"""Forced alignment: aligner components and batch alignment of audio files.

Aligners are registry components (``kind="aligner"``); build one with
``named_pipes.stt.pipeline.registry.build("aligner", name)``:

- :mod:`~named_pipes.stt.align.qwen3` — Qwen3-ForcedAligner on MLX
  (``qwen3``, ``qwen3-8bit``);
- :mod:`~named_pipes.stt.align.ctc` — any wav2vec2-style CTC model on the CPU
  (``ctc-en``, ``mms``);
- :mod:`~named_pipes.stt.align.postprocess` — model-free text normalisation,
  outlier repair and offset calibration shared by both.

Batch alignment lives in :mod:`named_pipes.stt.align.batch`, with a CLI::

    python -m named_pipes.stt.align talk.wav --text-file talk.txt --format srt

Lightweight to import; aligner modules load their runtimes lazily.
"""

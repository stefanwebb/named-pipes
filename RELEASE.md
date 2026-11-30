## New features

- **Composable realtime voice pipeline (`named_pipes.stt.pipeline`)**
  - `VoicePipeline` runs isolator → denoiser → VAD → streaming ASR → end-of-turn on one thread. The denoiser feeds only the VAD/turn path by default (`denoise_asr=True` to change that).
  - When a turn model judges a pause incomplete, the server sends `speech_pause` and the turn continues instead of splitting the transcript.
  - Every `speech_end` carries `reason`, `turn_prob`, `endpoint_ms`, `first_token_ms`, `flush_ms` and compute times.
  - A registry (`pipeline/registry.py`) catalogues every component with licence, runtime, requirements and cautions.
- **Streaming recognizers**
  - On MLX via mlx-audio: Nemotron Speech Streaming EN, Nemotron 3.5, Nemotron/Parakeet Unified, Voxtral Realtime.
  - Parakeet TDT v2/v3 (parakeet-mlx). Parakeet Realtime EOU 120M is converted from `.nemo` to MLX, and its `<EOU>` token drives `turn="asr-eou"`.
  - On CPU via sherpa-onnx: Parakeet Unified, Nemotron Streaming, Nemotron 3.5, Zipformer, Kroko.
  - Moonshine v2 tiny/small/medium.
  - Kyutai STT 1B, in-process or as a worker in a pinned venv (`NAMED_PIPES_KYUTAI_PYTHON`), exposing its end-of-speech head as `eou`.
  - Voxtral is now an incremental recognizer, and utterances shorter than about 0.5 s are flushed instead of dropped.
- **VADs:** Silero v6 (ONNX, without torch), Silero on MLX, TEN, FireRedVAD (NumPy), Inworld SAVA, MarbleNet v2 (NumPy, without NeMo), WebRTC, and an energy baseline.
- **End-of-turn:**
  - Smart Turn v3.2 (ONNX and MLX)
  - turn-1-mini (streaming; barge-in via torch)
  - NAMO (text)
  - SAVA turn head
  - recognizer EOU
  - silence
- **Denoisers:** DPDFNet (+ lite), GTCRN, UL-UNAS, RNNoise, Hush, and a spectral-gate baseline.
- **VoxLock target-speaker isolation:** it auto-enrolls from the call, and supports `enroll()` and `reset_speaker`.
- **Server commands:**
  - `set_pipeline` swaps components on a live server
  - `get_pipeline`
  - `list_components`
  - `reset_speaker`
  - `get_stats`
- **New events:** `speech_pause`, `speech_resume`, and `speech` with `revised: true` when a recognizer rewrites earlier text.
- **CLI:** `cpipe --serve stt --asr … --vad … --turn … --denoiser … --isolator …` and `cpipe --stt-components`. The TUI STT launcher has a selector for each component.
- **A/B harness:** `python -m named_pipes.stt.bench` reports WER, RTF and latency for every listed combination, with optional noise mixing.

## Improvements

- `STTConfig` now extends `PipelineConfig`. Legacy keys (`model_path`, `temperature`, `vad_onset`, `vad_offset`) are still accepted.

## Infrastructure / Documentation

- `named_pipes/stt/README.md` rewritten for the pipeline, including measured numbers, setup notes and licence cautions.
- Tests for every component. Each one skips cleanly when its weights or packages are missing.

"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

STTServer — a named-pipe server that streams speech-to-text transcription
from a microphone to all subscribers.

Audio flows through a configurable :class:`VoicePipeline` (echo canceller →
target-speaker isolator → denoiser → VAD → streaming recognizer → end-of-turn
detector); see ``named_pipes.stt.pipeline``. The default pipeline — vendored Voxtral Mini 4B
Realtime, Silero VAD, silence-only endpointing — reproduces the original
behaviour.

The microphone is not opened until a "start" command is received. Before
that, clients may call "list_devices"/"get_device"/"set_device" to choose
an input device. Implements the `stt` interface
(named_pipes.interfaces.stt.STT).
"""

from __future__ import annotations

import sys
import threading
from enum import Enum

import numpy as np
from pydantic import Field, model_validator

from named_pipes.stt.alignment import (
    CoalescingAligner,
    detect_word_boundary,
    to_absolute,
)
from named_pipes.stt.pipeline import registry
from named_pipes.stt.pipeline.engine import (
    PipelineConfig,
    PipelineListener,
    VoicePipeline,
)
from named_pipes.tools.server import ToolServer, ToolState
from named_pipes.utils import install_hint

#: Silero frames were 32 ms; legacy ``vad_onset``/``vad_offset`` counted them.
_LEGACY_FRAME_MS = 32


class STTState(Enum):
    RUNNING = ToolState.RUNNING.value
    STOPPING = ToolState.STOPPING.value
    READY = "ready"
    LOADING = "loading"
    LISTENING = "listening"
    TRANSCRIBING = "transcribing"
    PAUSED = "paused"
    ERROR = "error"


class STTConfig(PipelineConfig):
    """Server configuration: pipeline choice plus server-level settings.

    ``align=True`` turns on forced alignment with the registry aligner
    ``aligner`` (``qwen3``, ``qwen3-8bit``, ``ctc-en``, ``mms``), optionally
    with ``aligner_model`` and ``aligner_options`` (e.g. ``{"language": "fr"}``).

    Legacy keys are still accepted: ``model_path`` (→ ``asr_model``),
    ``temperature`` (→ ``asr_options``), ``vad_onset`` / ``vad_offset`` in
    32 ms frames (→ ``vad_onset_ms`` / ``max_silence_ms``), ``align_model``
    (→ ``aligner_model``) and ``align_language`` (→
    ``aligner_options["language"]``).
    """

    name: str = "stt"
    description: str = "👂 Real-time speech-to-text server over a named pipe."
    device: int | None = None
    align: bool = False
    aligner: str = "qwen3"
    aligner_model: str | None = None
    aligner_options: dict = Field(default_factory=dict)
    #: Load the pipeline in the background at construction.
    preload: bool = True
    verbose: bool = True

    @model_validator(mode="before")
    @classmethod
    def _legacy_keys(cls, data):
        if not isinstance(data, dict):
            return data
        data = dict(data)
        if "model_path" in data:
            mp = data.pop("model_path")
            if mp and not data.get("asr_model"):
                data["asr_model"] = mp
        if "temperature" in data:
            temp = data.pop("temperature")
            opts = dict(data.get("asr_options") or {})
            opts.setdefault("temperature", temp)
            data["asr_options"] = opts
        if "vad_onset" in data:
            n = data.pop("vad_onset")
            data.setdefault("vad_onset_ms", int(n) * _LEGACY_FRAME_MS)
        if "vad_offset" in data:
            n = data.pop("vad_offset")
            data.setdefault("max_silence_ms", int(n) * _LEGACY_FRAME_MS)
        if "align_model" in data:
            am = data.pop("align_model")
            if am and not data.get("aligner_model"):
                data["aligner_model"] = am
        if "align_language" in data:
            lang = data.pop("align_language")
            opts = dict(data.get("aligner_options") or {})
            if lang:
                opts.setdefault("language", lang)
            data["aligner_options"] = opts
        return data

    def pipeline_config(self) -> PipelineConfig:
        return PipelineConfig(
            **self.model_dump(include=set(PipelineConfig.model_fields))
        )


def run_session(
    pipeline: VoicePipeline, stop_event: threading.Event, device, on_ready
) -> None:
    """Worker-thread body: capture until ``stop_event``. Module-level so tests
    can replace it without a microphone or models."""
    pipeline.run_microphone(stop_event, device=device, on_ready=on_ready)


class _ServerListener(PipelineListener):
    def __init__(self, server: STTServer):
        self.s = server

    def on_speech_start(self, abs_start: float) -> None:
        self.s._on_start(abs_start)

    def on_audio(self, chunk: np.ndarray) -> None:
        self.s._on_audio(chunk)

    def on_token(self, delta: str) -> None:
        self.s._on_token(delta)

    def on_text(self, text: str, revised: bool) -> None:
        if revised:
            self.s._on_revision(text)

    def on_words(self, words, abs_start: float) -> None:
        self.s._on_asr_words(words, abs_start)

    def on_pause(self, info: dict) -> None:
        self.s._on_pause(info)

    def on_resume(self) -> None:
        self.s._on_resume()

    def on_speech_end(self, info: dict) -> None:
        self.s._on_end(info)


class STTServer(ToolServer):
    """Named-pipe STT server backed by a configurable realtime voice pipeline.

    The pipeline's models start loading in a background thread at construction
    time (state is "loading" until they're ready), and the forced aligner — if
    enabled — is warmed concurrently. "list_devices" / "get_device" /
    "set_device" don't depend on any of this and remain available immediately.
    A later "start" reuses the loaded pipeline rather than reloading it.
    """

    def __init__(
        self, config: STTConfig | None = None, aligner=None, *, components=None
    ):
        config = config if config is not None else STTConfig()
        if config.align and aligner is None:
            registry.spec("aligner", config.aligner)  # fail fast, before any I/O
        super().__init__(config.name, description=config.description)
        self._config = config
        self._device = config.device
        self._current_text = ""
        self._broadcast_lock = threading.Lock()
        self._stop_event: threading.Event | None = None
        self._worker: threading.Thread | None = None
        self._components = components
        self._pipeline = self._make_pipeline(config.pipeline_config())
        self._preload_thread: threading.Thread | None = None
        self._load_error: Exception | None = None

        # Per-utterance forced-alignment state.
        self._utt_audio = np.zeros(0, dtype=np.float32)
        self._utt_abs_start = 0.0
        self._aligner = None
        self._coalescer = None
        if config.align:
            if aligner is None:
                # Run the aligner out-of-process: an MLX aligner cannot share a
                # process with the MLX recognizer (concurrent Metal use hangs).
                # See named_pipes.stt.aligner_process.
                from named_pipes.stt.aligner_process import SubprocessAligner

                aligner = SubprocessAligner(
                    config.aligner_model,
                    aligner=config.aligner,
                    options=config.aligner_options,
                )
            self._aligner = aligner
            self._coalescer = CoalescingAligner(
                align_fn=self._aligner.align,
                emit_fn=self._emit_words,
                on_error=self._on_align_error,
            )

        if config.preload:
            self.set_state(STTState.LOADING)
            # Warm the out-of-process aligner concurrently; fire-and-forget, so
            # it doesn't gate READY — only the pipeline does.
            self._warm_aligner()
            self._preload_thread = threading.Thread(
                target=self._preload_models, daemon=True, name="stt-preload"
            )
            self._preload_thread.start()
        else:
            self.set_state(STTState.READY)

        self.handler("start")(self._handle_start)
        self.handler("pause")(self._handle_pause)
        self.handler("list_devices")(self._handle_list_devices)
        self.handler("get_device")(self._handle_get_device)
        self.handler("set_device")(self._handle_set_device)
        self.handler("get_pipeline")(self._handle_get_pipeline)
        self.handler("set_pipeline")(self._handle_set_pipeline)
        self.handler("list_components")(self._handle_list_components)
        self.handler("reset_speaker")(self._handle_reset_speaker)
        self.handler("get_stats")(self._handle_get_stats)

    def _list_interfaces(self) -> list[str]:
        return super()._list_interfaces() + ["stt"]

    def _make_pipeline(self, pcfg: PipelineConfig) -> VoicePipeline:
        return VoicePipeline(
            pcfg,
            _ServerListener(self),
            components=self._components,
            verbose=self._config.verbose,
        )

    def _warm_aligner(self) -> None:
        warm = getattr(self._aligner, "warm", None)
        if callable(warm):
            warm()

    def _preload_models(self) -> None:
        """Load every pipeline component so the first "start" is instant."""
        try:
            self._pipeline.load()
        except Exception as e:  # surfaced on "start" and as an error event
            self._load_error = e
            hint = install_hint(e, "stt")
            if hint:  # a missing package: always say so, not only with -v
                print(
                    f"[STT] pipeline load failed: {hint}", file=sys.stderr, flush=True
                )
            elif self._config.verbose:
                print(f"[STT] pipeline load failed: {e}", flush=True)
            self.set_state(STTState.ERROR)
            with self._broadcast_lock:
                self.send_event("error", message=f"pipeline load failed: {hint or e}")
            return
        self.set_state(STTState.READY)

    def _wait_preload(self) -> None:
        if self._preload_thread is not None and self._preload_thread.is_alive():
            self._preload_thread.join()

    # -----------------------------------------------------------------------
    # Command handlers
    # -----------------------------------------------------------------------

    def _handle_start(self, _msg: dict, _pid: int | None) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self.set_state(STTState.LOADING)
        # Eagerly warm the out-of-process aligner so its model loads while the
        # recognizer spins up, hiding the load latency before the first utterance.
        self._warm_aligner()
        # The background preload may still be running — wait for it so the
        # worker reuses the loaded pipeline instead of racing to load it again.
        self._wait_preload()
        self._stop_event = threading.Event()
        self._worker = threading.Thread(
            target=self._worker_main,
            args=(self._pipeline, self._stop_event, self._device),
            daemon=True,
            name="stt-worker",
        )
        self._worker.start()

    def _worker_main(self, pipeline, stop_event, device) -> None:
        try:
            run_session(pipeline, stop_event, device, self._on_ready)
        except Exception as e:
            if self._config.verbose:
                print(f"[STT] worker error: {e}", flush=True)
            self.set_state(STTState.ERROR)
            with self._broadcast_lock:
                self.send_event("error", message=str(e))

    def _handle_pause(self, _msg: dict, _pid: int | None) -> None:
        if self._stop_event is None:
            return
        self._stop_event.set()
        if self._worker is not None:
            self._worker.join(timeout=10)
        self._worker = None
        self._stop_event = None
        self.set_state(STTState.PAUSED)

    def _handle_list_devices(self, _msg: dict, pid: int | None) -> None:
        import sounddevice as sd

        devices = [
            {"index": i, "name": info["name"], "channels": info["max_input_channels"]}
            for i, info in enumerate(sd.query_devices())
            if info["max_input_channels"] > 0
        ]
        self.send_event("devices", pid, devices=devices)

    def _handle_get_device(self, _msg: dict, pid: int | None) -> None:
        self.send_event("device", pid, device=self._device)

    def _handle_set_device(self, msg: dict, pid: int | None) -> None:
        try:
            device = self._resolve_device(msg.get("device"))
        except ValueError as e:
            self.send_event("error", pid, message=str(e))
            return

        self._device = device

        # No live device-switch primitive — if listening, pause and restart
        # on the new device.
        if self._is_listening():
            self._handle_pause(msg, pid)
            self._handle_start(msg, pid)

        self.send_event("device", pid, device=device)

    def _resolve_device(self, value) -> int | None:
        import sounddevice as sd

        if value is None or value == "":
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            pass
        name = str(value).lower()
        for i, info in enumerate(sd.query_devices()):
            if info["max_input_channels"] > 0 and name in info["name"].lower():
                return i
        raise ValueError(f"no input device matching {value!r}")

    def _is_listening(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def _handle_get_pipeline(self, _msg: dict, pid: int | None) -> None:
        self.send_event(
            "pipeline",
            pid,
            pipeline=self._pipeline.describe(),
            config=self._pipeline.config.model_dump(),
            loaded=self._pipeline._loaded,
        )

    def _handle_list_components(self, msg: dict, pid: int | None) -> None:
        cat = registry.catalogue()
        kind = msg.get("kind")
        if kind:
            cat = {kind: cat.get(kind, {})}
        self.send_event("components", pid, components=cat)

    def _handle_set_pipeline(self, msg: dict, pid: int | None) -> None:
        """Swap pipeline components/parameters. Fields not given are kept.

        Validates names against the registry, pauses if listening, loads the
        new pipeline (state "loading"), then resumes. Components are rebuilt
        from scratch; the old pipeline is closed.
        """
        updates = {
            k: v
            for k, v in msg.items()
            if k in PipelineConfig.model_fields and k != "pid"
        }
        try:
            new_cfg = PipelineConfig(
                **{**self._pipeline.config.model_dump(), **updates}
            )
            for kind in ("asr", "vad", "turn", "denoiser", "isolator", "aec"):
                name = getattr(new_cfg, kind)
                if name and name != "none":
                    registry.spec(kind, name)
        except Exception as e:
            self.send_event("error", pid, message=f"set_pipeline: {e}")
            return

        was_listening = self._is_listening()
        if was_listening:
            self._handle_pause(msg, pid)
        self._wait_preload()
        old = self._pipeline
        self.set_state(STTState.LOADING)
        try:
            new = self._make_pipeline(new_cfg)
            new.load()
        except Exception as e:
            self.set_state(STTState.ERROR)
            self.send_event(
                "error",
                pid,
                message=f"set_pipeline load failed: {install_hint(e, 'stt') or e}",
            )
            return
        old.close()
        self._pipeline = new
        self.set_state(STTState.READY)
        self._handle_get_pipeline({}, pid)
        if was_listening:
            self._handle_start(msg, pid)

    def _handle_reset_speaker(self, _msg: dict, pid: int | None) -> None:
        iso = self._pipeline.isolator
        if iso is None:
            self.send_event("error", pid, message="no isolator configured")
            return
        self._pipeline.call_soon(iso.reset_speaker)
        self.send_event("speaker_reset", pid)

    def _handle_get_stats(self, _msg: dict, pid: int | None) -> None:
        stats = self._pipeline.stats.to_dict()
        aec = self._pipeline.aec
        if aec is not None:
            # Read from the listener thread while the worker runs: a snapshot
            # of plain numbers, good enough for monitoring.
            stats["aec"] = aec.stats()
        self.send_event("stats", pid, stats=stats)

    # -----------------------------------------------------------------------
    # Pipeline callbacks (invoked from the stt-worker thread)
    # -----------------------------------------------------------------------

    def _on_ready(self) -> None:
        self.set_state(STTState.LISTENING)

    def _on_token(self, text: str) -> None:
        if (
            self._coalescer is not None
            and detect_word_boundary(self._current_text, text)
            and self._current_text.strip()
        ):
            self._coalescer.submit(
                self._utt_audio.copy(), self._current_text, self._utt_abs_start
            )
        self._current_text += text
        with self._broadcast_lock:
            self.send_event("token", text=text)
            self.send_event("speech", text=self._current_text)

    def _on_revision(self, text: str) -> None:
        """The recognizer replaced (not extended) its hypothesis."""
        self._current_text = text
        with self._broadcast_lock:
            self.send_event("speech", text=text, revised=True)

    def _on_start(self, abs_start: float = 0.0) -> None:
        self._current_text = ""
        self._utt_audio = np.zeros(0, dtype=np.float32)
        self._utt_abs_start = abs_start
        self.set_state(STTState.TRANSCRIBING)
        with self._broadcast_lock:
            self.send_event("speech_start")

    def _on_audio(self, chunk) -> None:
        if self._coalescer is not None:
            self._utt_audio = np.append(self._utt_audio, chunk)

    def _on_pause(self, info: dict) -> None:
        with self._broadcast_lock:
            self.send_event("speech_pause", **info)

    def _on_resume(self) -> None:
        with self._broadcast_lock:
            self.send_event("speech_resume")

    def _on_end(self, info: dict | None = None) -> None:
        info = dict(info or {})
        # The pipeline's final text can differ from the token stream when the
        # recognizer revised it; make sure subscribers see the final version.
        final = info.get("text")
        if final is not None and final != self._current_text:
            self._on_revision(final)
        if self._config.verbose and info:
            print(
                f"[STT] turn end: reason={info.get('reason')} "
                f"endpoint={info.get('endpoint_ms')}ms flush={info.get('flush_ms')}ms "
                f"first_token={info.get('first_token_ms')}ms",
                flush=True,
            )
        with self._broadcast_lock:
            self.send_event("speech_end", **info)
        if self._coalescer is not None and self._current_text.strip():
            self._coalescer.submit(
                self._utt_audio.copy(), self._current_text, self._utt_abs_start
            )
        if self._state is STTState.TRANSCRIBING:
            self.set_state(STTState.LISTENING)

    def _emit_words(self, items, text: str, abs_start: float) -> None:
        words = to_absolute(items, abs_start)
        if self._config.verbose:
            line = " ".join(f"{it.word}[{it.start:.2f}–{it.end:.2f}]" for it in items)
            print(f"[STT] words: {line}", flush=True)
        with self._broadcast_lock:
            self.send_event("speech", text=text, words=words, words_source="aligner")

    def _on_asr_words(self, items, abs_start: float) -> None:
        """Recognizer word timings (live, before any forced alignment)."""
        with self._broadcast_lock:
            self.send_event(
                "speech",
                text=self._current_text,
                words=to_absolute(items, abs_start),
                words_source="asr",
            )

    def _on_align_error(self, exc: Exception) -> None:
        if self._config.verbose:
            print(f"[STT] alignment error: {exc}", flush=True)

    # -----------------------------------------------------------------------
    # Cleanup
    # -----------------------------------------------------------------------

    def _close(self):
        if getattr(self, "_closed", True):  # closed, or construction failed early
            return
        if self._preload_thread is not None:
            self._preload_thread.join(timeout=30)
        if self._coalescer is not None:
            self._coalescer.stop()
            # Stop the coalescer first (joins its worker, so no align is in
            # flight), then shut down the out-of-process aligner if it has one.
            stop = getattr(self._aligner, "stop", None)
            if callable(stop):
                stop()
        if self._stop_event is not None:
            self._stop_event.set()
        if self._worker is not None:
            self._worker.join(timeout=5)
        self._pipeline.close()
        super()._close()

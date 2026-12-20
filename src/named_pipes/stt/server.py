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

import logging
import threading
from enum import Enum

import numpy as np
from pydantic import Field, model_validator

from named_pipes import models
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
from named_pipes.tools.model_server import ModelServer
from named_pipes.utils import install_hint

log = logging.getLogger(__name__)

#: Silero frames were 32 ms; legacy ``vad_onset``/``vad_offset`` counted them.
_LEGACY_FRAME_MS = 32


class STTState(Enum):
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

    @model_validator(mode="after")
    def _listed_aligner_model(self) -> STTConfig:
        if self.aligner in registry.names("aligner"):
            registry.check_model(
                "aligner", self.aligner, self.aligner_model, self.allow_unvetted
            )
        return self

    def registry_entries(self) -> dict[str, models.Entry | None]:
        entries = super().registry_entries()
        if self.align and self.aligner in registry.names("aligner"):
            entries["aligner"] = registry.entry(
                "aligner", self.aligner, self.aligner_model
            )
        return entries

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


class STTServer(ModelServer):
    """Named-pipe STT server backed by a configurable realtime voice pipeline.

    The pipeline's models start loading in a background thread at construction
    time (state is "loading" until they're ready), and the forced aligner — if
    enabled — is warmed concurrently. Nothing that takes long runs on the
    listener: "start" and "set_pipeline" return at once and do their loading
    on threads of their own, so "ping", "get_state" and the device commands
    are answered throughout. A later "start" reuses the loaded pipeline rather
    than reloading it.
    """

    kind = "stt"
    registry_server = "stt"
    loading_state = STTState.LOADING
    ready_state = STTState.READY
    error_state = STTState.ERROR
    # `set_pipeline` can replace a pipeline that failed to load, so a failed
    # load leaves the server up, in the error state, for a client to do that.
    stop_on_load_failure = False

    #: Seconds "pause" waits for the capture thread to stop.
    PAUSE_TIMEOUT_S = 10.0

    def __init__(
        self, config: STTConfig | None = None, aligner=None, *, components=None
    ):
        config = config if config is not None else STTConfig()
        if config.align and aligner is None:
            registry.spec("aligner", config.aligner)  # fail fast, before any I/O
        super().__init__(
            config.name, description=config.description, verbose=config.verbose
        )
        self._config = config
        self._device = config.device
        self._current_text = ""
        self._stop_event: threading.Event | None = None
        self._worker: threading.Thread | None = None
        # Guards the capture thread and the pipeline it runs: start, pause and
        # set_pipeline come from the listener and from the swap thread.
        self._control_lock = threading.RLock()
        self._swapping = False
        self._components = components
        self._pipeline = self._make_pipeline(config.pipeline_config())

        # Per-utterance forced-alignment state.
        self._utt_chunks: list[np.ndarray] = []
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

        self._announce_models()
        if config.preload:
            # Warm the out-of-process aligner concurrently; fire-and-forget, so
            # it doesn't gate READY — only the pipeline does.
            self._warm_aligner()
            self._start_loading(self._pipeline.load)
        else:
            self._model_ready.set()  # nothing is loading; "start" loads
            self.set_state(STTState.READY)

    def _list_interfaces(self) -> list[str]:
        return [*super()._list_interfaces(), "models", "stt"]

    def _get_config(self) -> dict:
        return {"registry": self._registry_config()}

    def _models_in_use(self) -> dict[str, models.Entry | None]:
        entries = self._pipeline.config.registry_entries()
        if "aligner" in (configured := self._config.registry_entries()):
            entries["aligner"] = configured["aligner"]
        return entries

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

    # -----------------------------------------------------------------------
    # Command handlers
    # -----------------------------------------------------------------------

    def _handle_start(self, _msg: dict, pid: int | None) -> None:
        with self._control_lock:
            if self._swapping:
                self.reply(pid, "error", message="the pipeline is being replaced")
                return
            self._start_capture()

    def _start_capture(self) -> None:
        """Start the capture thread unless one is running. Returns at once."""
        with self._control_lock:
            if self._is_listening():
                return
            self.set_state(STTState.LOADING)
            # Eagerly warm the out-of-process aligner so its model loads while
            # the recognizer spins up, hiding the load latency before the
            # first utterance.
            self._warm_aligner()
            self._stop_event = threading.Event()
            self._worker = threading.Thread(
                target=self._worker_main,
                args=(self._pipeline, self._stop_event, self._device),
                daemon=True,
                name="stt-worker",
            )
            self._worker.start()

    def _worker_main(self, pipeline, stop_event, device) -> None:
        # The background preload may still be running — wait for it here, off
        # the listener, so the pipeline is loaded once and commands are still
        # answered meanwhile.
        self._model_ready.wait()
        if stop_event.is_set():
            return
        if self._load_error is not None:
            self.set_state(STTState.ERROR)
            self.broadcast("error", message=f"model failed to load: {self._load_error}")
            return
        try:
            run_session(pipeline, stop_event, device, self._on_ready)
        except Exception as e:
            log.exception("%s: capture stopped", self._tool_name)
            self.set_state(STTState.ERROR)
            self.broadcast("error", message=install_hint(e, "stt") or str(e))

    def _handle_pause(self, _msg: dict, pid: int | None) -> None:
        with self._control_lock:
            if self._stop_event is None:
                return
            if not self._stop_capture():
                self.reply(
                    pid,
                    "error",
                    message=f"capture did not stop within {self.PAUSE_TIMEOUT_S:g} s",
                )
                return
            self.set_state(STTState.PAUSED)

    def _stop_capture(self) -> bool:
        """Ask the capture thread to stop and wait for it. False if it has not.

        A thread that outlives the wait is kept: forgetting it would let the
        next "start" open the microphone a second time on the same pipeline.
        """
        with self._control_lock:
            if self._stop_event is not None:
                self._stop_event.set()
            worker = self._worker
            if worker is not None and worker is not threading.current_thread():
                worker.join(timeout=self.PAUSE_TIMEOUT_S)
                if worker.is_alive():
                    return False
            self._worker = None
            self._stop_event = None
            return True

    def _handle_list_devices(self, _msg: dict, pid: int | None) -> None:
        import sounddevice as sd

        devices = [
            {"index": i, "name": info["name"], "channels": info["max_input_channels"]}
            for i, info in enumerate(sd.query_devices())
            if info["max_input_channels"] > 0
        ]
        self.reply(pid, "devices", devices=devices)

    def _handle_get_device(self, _msg: dict, pid: int | None) -> None:
        self.reply(pid, "device", device=self._device)

    def _handle_set_device(self, msg: dict, pid: int | None) -> None:
        try:
            device = self._resolve_device(msg.get("device"))
        except ValueError as e:
            self.reply(pid, "error", message=str(e))
            return

        with self._control_lock:
            self._device = device
            # No live device-switch primitive — if listening, pause and restart
            # on the new device.
            if self._is_listening() and not self._swapping:
                if not self._stop_capture():
                    self.reply(pid, "error", message="capture did not stop")
                    return
                self._start_capture()

        self.reply(pid, "device", device=device)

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

    def _pipeline_fields(self) -> dict:
        return {
            "pipeline": self._pipeline.describe(),
            "config": self._pipeline.config.model_dump(),
            "loaded": self._pipeline.loaded,
        }

    def _handle_get_pipeline(self, _msg: dict, pid: int | None) -> None:
        self.reply(pid, "pipeline", **self._pipeline_fields())

    def _handle_list_components(self, msg: dict, pid: int | None) -> None:
        cat = registry.catalogue()
        kind = msg.get("kind")
        if kind:
            cat = {kind: cat.get(kind, {})}
        self.reply(pid, "components", components=cat)

    def _handle_set_pipeline(self, msg: dict, pid: int | None) -> None:
        """Swap pipeline components/parameters. Fields not given are kept.

        Validates names against the registry here, then pauses if listening,
        loads the new pipeline (state "loading") and resumes on a thread of
        its own: loading models can take minutes, and the listener must keep
        answering. Components are rebuilt from scratch; the old pipeline is
        closed. Answered with ``pipeline`` when the new one is in place.
        """
        # allow_unvetted is the server's setting: a client cannot lift it.
        updates = {
            k: v
            for k, v in msg.items()
            if k in PipelineConfig.model_fields and k not in ("pid", "allow_unvetted")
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
            self.reply(pid, "error", message=f"set_pipeline: {e}")
            return

        with self._control_lock:
            if self._swapping:
                self.reply(
                    pid, "error", message="set_pipeline: another swap is in progress"
                )
                return
            self._swapping = True
        tag = self.request_tag(msg)
        threading.Thread(
            target=self._swap_pipeline,
            args=(new_cfg, pid, tag),
            daemon=True,
            name="stt-swap",
        ).start()

    def _swap_pipeline(self, new_cfg: PipelineConfig, pid: int | None, tag: dict):
        """Replace the pipeline with one built from *new_cfg* (swap thread)."""
        try:
            self._model_ready.wait()  # a preload still running would be wasted
            with self._control_lock:
                was_listening = self._is_listening()
                if was_listening and not self._stop_capture():
                    self.reply(
                        pid,
                        "error",
                        message="set_pipeline: capture did not stop",
                        **tag,
                    )
                    return
            self.set_state(STTState.LOADING)
            try:
                new = self._make_pipeline(new_cfg)
                new.load()
            except Exception as e:
                self.set_state(STTState.ERROR)
                self.reply(
                    pid,
                    "error",
                    message=f"set_pipeline load failed: {install_hint(e, 'stt') or e}",
                    **tag,
                )
                return
            with self._control_lock:
                old, self._pipeline = self._pipeline, new
                self._load_error = None  # the pipeline in place did load
            old.close()
            self._announce_models()
            self.set_state(STTState.READY)
            self.reply(pid, "pipeline", **self._pipeline_fields(), **tag)
            if was_listening:
                self._start_capture()
        finally:
            with self._control_lock:
                self._swapping = False

    def _handle_reset_speaker(self, _msg: dict, pid: int | None) -> None:
        iso = self._pipeline.isolator
        if iso is None:
            self.reply(pid, "error", message="no isolator configured")
            return
        self._pipeline.call_soon(iso.reset_speaker)
        self.reply(pid, "speaker_reset")

    def _handle_get_stats(self, _msg: dict, pid: int | None) -> None:
        stats = self._pipeline.stats.to_dict()
        aec = self._pipeline.aec
        if aec is not None:
            # Read from the listener thread while the worker runs: a snapshot
            # of plain numbers, good enough for monitoring.
            stats["aec"] = aec.stats()
        self.reply(pid, "stats", stats=stats)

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
                self._utterance_audio(), self._current_text, self._utt_abs_start
            )
        self._current_text += text
        with self._send_lock:  # the pair reaches every client back to back
            self.broadcast("token", text=text)
            self.broadcast("speech", text=self._current_text)

    def _on_revision(self, text: str) -> None:
        """The recognizer replaced (not extended) its hypothesis."""
        self._current_text = text
        self.broadcast("speech", text=text, revised=True)

    def _on_start(self, abs_start: float = 0.0) -> None:
        self._current_text = ""
        self._utt_chunks = []
        self._utt_abs_start = abs_start
        self.set_state(STTState.TRANSCRIBING)
        self.broadcast("speech_start")

    def _on_audio(self, chunk) -> None:
        if self._coalescer is not None:
            # Kept in pieces: appending to one array copies the whole
            # utterance on every block, which grows with its square.
            self._utt_chunks.append(np.asarray(chunk, dtype=np.float32))

    def _utterance_audio(self) -> np.ndarray:
        """The utterance so far, as one array the aligner can keep."""
        if not self._utt_chunks:
            return np.zeros(0, dtype=np.float32)
        if len(self._utt_chunks) > 1:  # fold, so the next call copies once
            self._utt_chunks = [np.concatenate(self._utt_chunks)]
        return self._utt_chunks[0].copy()

    def _on_pause(self, info: dict) -> None:
        self.broadcast("speech_pause", **info)

    def _on_resume(self) -> None:
        self.broadcast("speech_resume")

    def _on_end(self, info: dict | None = None) -> None:
        info = dict(info or {})
        # The pipeline's final text can differ from the token stream when the
        # recognizer revised it; make sure subscribers see the final version.
        final = info.get("text")
        if final is not None and final != self._current_text:
            self._on_revision(final)
        if info:
            log.info(
                "turn end: reason=%s endpoint=%sms flush=%sms first_token=%sms",
                info.get("reason"),
                info.get("endpoint_ms"),
                info.get("flush_ms"),
                info.get("first_token_ms"),
            )
        self.broadcast("speech_end", **info)
        if self._coalescer is not None and self._current_text.strip():
            self._coalescer.submit(
                self._utterance_audio(), self._current_text, self._utt_abs_start
            )
        if self._state is STTState.TRANSCRIBING:
            self.set_state(STTState.LISTENING)

    def _emit_words(self, items, text: str, abs_start: float) -> None:
        words = to_absolute(items, abs_start)
        if log.isEnabledFor(logging.INFO):
            line = " ".join(f"{it.word}[{it.start:.2f}–{it.end:.2f}]" for it in items)
            log.info("words: %s", line)
        self.broadcast("speech", text=text, words=words, words_source="aligner")

    def _on_asr_words(self, items, abs_start: float) -> None:
        """Recognizer word timings (live, before any forced alignment)."""
        self.broadcast(
            "speech",
            text=self._current_text,
            words=to_absolute(items, abs_start),
            words_source="asr",
        )

    def _on_align_error(self, exc: Exception) -> None:
        log.warning("alignment error: %s", exc)

    # -----------------------------------------------------------------------
    # Cleanup
    # -----------------------------------------------------------------------

    def close(self):
        if getattr(self, "_closed", True):  # closed, or construction failed early
            return
        load_thread = self._load_thread
        if load_thread is not None and load_thread is not threading.current_thread():
            load_thread.join(timeout=30)
        coalescer = getattr(self, "_coalescer", None)
        if coalescer is not None:
            coalescer.stop()
            # Stop the coalescer first (joins its worker, so no align is in
            # flight), then shut down the out-of-process aligner if it has one.
            stop = getattr(self._aligner, "stop", None)
            if callable(stop):
                stop()
        stop_event = getattr(self, "_stop_event", None)
        if stop_event is not None:
            stop_event.set()
        self._model_ready.set()  # release a capture thread waiting for the load
        worker = getattr(self, "_worker", None)
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=5)
        pipeline = getattr(self, "_pipeline", None)
        if pipeline is not None:
            pipeline.close()
        super().close()

"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Streaming transducers through sherpa-onnx (Apache-2.0,
https://github.com/k2-fsa/sherpa-onnx) on ONNX Runtime, CPU.

``SherpaOnlineASR`` wraps sherpa-onnx's ``OnlineRecognizer.from_transducer``,
which handles every streaming transducer sherpa exports: icefall streaming
Zipformers, Kroko Zipformers, and NVIDIA's cache-aware / chunked NeMo
FastConformer-RNNT models (the model type is read from the ONNX metadata).
Greedy transducer decoding is append-only, so updates carry ``delta`` only.

``SherpaParakeetUnifiedASR`` is the same class preset for NVIDIA Parakeet
Unified EN 0.6B (``nvidia/parakeet-unified-en-0.6b``, NVIDIA Open Model
License). sherpa-onnx publishes it as genuinely streaming ONNX exports, one per
chunk size, with the encoder's chunked-attention cache carried between chunks —
no re-decoding of a buffer:

=========  =====================================================================
chunk_ms   Hugging Face repo (``-int8`` dropped for ``int8=False``)
=========  =====================================================================
240        ``csukuangfj2/sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-240ms``
560        ``csukuangfj2/sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-560ms``
1120       ``csukuangfj2/sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-1120ms``
=========  =====================================================================

(The same files are mirrored as ``.tar.bz2`` on the k2-fsa GitHub
``asr-models`` release.) int8 is ~660 MB; the fp32 export is ~2.5 GB because
the encoder is stored as external data (``encoder.weights``).

Short model aliases (``model=``): ``parakeet-unified-en-0.6b``,
``nemotron-speech-streaming-en-0.6b`` (80/160/560/1120 ms),
``nemotron-3.5-asr-streaming-0.6b`` (80/160/320/560/1120 ms), ``zipformer-en``
(icefall LibriSpeech 2023-06-26, upper-case, no punctuation) and ``kroko-en``.
The ``nvidia/`` prefix is accepted on the NVIDIA names. Anything else is taken
as a local directory or a Hugging Face repo id holding ``encoder*.onnx``,
``decoder*.onnx``, ``joiner*.onnx`` and ``tokens.txt``.

Measured on an M5 (16 GB, 4 ORT threads, CPU provider, int8, 7.1 s ``say``
clip, 80 ms chunks; peak RSS of the whole benchmark process):

===================================  =====  =======  ========  ==========
model                                RTF    flush    peak RSS  first text
===================================  =====  =======  ========  ==========
Parakeet Unified 560 ms              0.51   135 ms   1.6 GB    1.04 s
Parakeet Unified 1120 ms             0.16   150 ms   2.0 GB    1.52 s
Nemotron Speech Streaming 160 ms     0.16   27 ms    1.2 GB    0.24 s
Nemotron 3.5 ASR Streaming 560 ms    0.07   ~0 ms    1.6 GB    0.48 s
icefall Zipformer (``zipformer-en``)  0.025  ~0 ms    0.3 GB    0.64 s
Kroko Zipformer (``kroko-en``)        0.01   ~0 ms    0.3 GB    1.28 s
===================================  =====  =======  ========  ==========

("first text" is audio time from turn start, pre-roll included.) The 560 ms
Unified export costs ~3x the 1120 ms one per second of audio because every
chunk re-attends a fixed left context. All transcribed the test sentence
correctly; Parakeet/Nemotron/Kroko are cased and punctuated (Nemotron 3.5
sometimes emits a double space after a full stop), the icefall
Zipformer is upper-case without punctuation. An earlier run measured
``provider="coreml"`` as 3-5x *slower* (most int8 ops fall back to the CPU with
copies at partition boundaries); not recommended.

There is no sherpa-onnx export of Parakeet Realtime EOU 120M, so recognizer
end-of-utterance is not available here; ``endpoint=True`` exposes sherpa's
*rule-based* trailing-silence endpointer as ``eou`` instead.

Token timings (``emits_timings``): ``OnlineRecognizer.get_result_all`` (an
``OnlineRecognizerResult``) gives ``tokens`` (with their leading spaces) and
``timestamps`` (emission frame of each token, seconds from the stream
start). Each token spans from its timestamp to the next token's, capped at
one 80 ms step; the ``lead_pad_ms`` silence, when inserted, is subtracted.
Delta updates carry the timings of the new characters, revisions the whole
hypothesis. ``timing_offset_ms`` (signed; default per model, below) is added.

Calibration (``timing_offset_ms`` defaults, registry chunk sizes): measured
through ``VoicePipeline(asr=<name>, vad="energy", turn="silence")`` on 4
clips of single words synthesised with macOS ``say`` (trimmed, joined with
80-250 ms gaps and one 600 ms pause; 35 words). Transducers emit a token
after hearing it, so raw times are late by the mean signed start error
below, which the default removes (``say`` concatenations are out of domain;
treat the residuals as indicative):

=========================  =====  =====  =====================================
alias                      chunk  raw    default (start / end MAE, %<=50/100)
=========================  =====  =====  =====================================
parakeet-unified-en-0.6b   560    +353   -350 ms (93 / 298 ms, 41% / 74%)
nemotron-speech-streaming  160    +374   -370 ms (138 / 281 ms, 15% / 32%)
nemotron-3.5-asr-streaming 560    +281   -280 ms (83 / 244 ms, 30% / 67%)
zipformer-en               --     +380   -380 ms (45 / 184 ms, 55% / 93%)
kroko-en                   --     +345   -350 ms (44 / 196 ms, 80% / 90%)
=========================  =====  =====  =====================================

(raw = mean signed start error in ms without an offset.) Ends come out early
because a token spans at most 80 ms. Other chunk sizes shift the bias;
recalibrate when changing ``chunk_ms``. Unknown models get
``FALLBACK_TIMING_OFFSET_MS``.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from named_pipes import models
from named_pipes.stt.asr._timing import align_text, shift, slice_from
from named_pipes.stt.pipeline.base import SAMPLE_RATE, ASRUpdate, StreamingASR

# alias -> (repo template, allowed chunk sizes in ms, default chunk)
# ``{q}`` is "-int8" or "" and ``{chunk}`` the chunk size.
_ALIASES: dict[str, tuple[str, tuple[int, ...], int | None]] = {
    "parakeet-unified-en-0.6b": (
        "csukuangfj2/sherpa-onnx-nemo-parakeet-unified-en-0.6b{q}-streaming-{chunk}ms",
        (240, 560, 1120),
        560,
    ),
    "nemotron-speech-streaming-en-0.6b": (
        "csukuangfj2/sherpa-onnx-nemotron-speech-streaming-en-0.6b-{chunk}ms{q}-2026-04-25",
        (80, 160, 560, 1120),
        160,
    ),
    "nemotron-3.5-asr-streaming-0.6b": (
        "csukuangfj2/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-{chunk}ms{q}-2026-06-11",
        (80, 160, 320, 560, 1120),
        560,
    ),
    "zipformer-en": (
        "csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26",
        (),
        None,
    ),
    "kroko-en": (
        "csukuangfj/sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06",
        (),
        None,
    ),
}

# Approximate algorithmic latency for the alias families without a chunk size.
_ALIAS_LATENCY_MS = {"zipformer-en": 320, "kroko-en": 320}

# Trailing silence a model needs before ``input_finished()`` to emit its last
# word (measured with ``say`` speech ending abruptly). sherpa's NeMo runners
# pad the final chunk themselves; icefall-style Zipformers do not, and lose
# the last word (Kroko: the last three) without it.
_TAIL_MS = {"zipformer-en": 400, "kroko-en": 600}
_NEMO_HINTS = ("parakeet", "nemotron", "nemo")

#: Calibrated ``timing_offset_ms`` per alias (module docstring).
DEFAULT_TIMING_OFFSETS_MS = {
    "parakeet-unified-en-0.6b": -350.0,
    "nemotron-speech-streaming-en-0.6b": -370.0,
    "nemotron-3.5-asr-streaming-0.6b": -280.0,
    "zipformer-en": -380.0,
    "kroko-en": -350.0,
}
FALLBACK_TIMING_OFFSET_MS = -350.0
_MAX_TOKEN_S = 0.08


def token_timings(
    tokens: list[str], timestamps: list[float], shift_s: float = 0.0
) -> list[tuple[str, float, float]]:
    """``(token, start, end)``: each token runs to the next one's timestamp,
    capped at ``_MAX_TOKEN_S``; ``shift_s`` is added to every time."""
    out = []
    n = min(len(tokens), len(timestamps))
    for i in range(n):
        t0 = float(timestamps[i])
        nxt = float(timestamps[i + 1]) if i + 1 < n else t0 + _MAX_TOKEN_S
        t1 = t0 + min(_MAX_TOKEN_S, max(0.0, nxt - t0))
        out.append((tokens[i], t0 + shift_s, t1 + shift_s))
    return out


def default_tail_ms(model: str) -> int:
    key = model.removeprefix("nvidia/")
    if key in _TAIL_MS:
        return _TAIL_MS[key]
    return 0 if any(h in model.lower() for h in _NEMO_HINTS) else 600


def resolve_repo(
    model: str, chunk_ms: int | None, int8: bool
) -> tuple[str, int | None]:
    """Map an alias (or pass through a repo id / path). Returns (repo_or_path, latency_ms)."""
    key = model.removeprefix("nvidia/")
    if key not in _ALIASES:
        return model, chunk_ms
    template, chunks, default_chunk = _ALIASES[key]
    if not chunks:
        return template, _ALIAS_LATENCY_MS.get(key)
    chunk = int(chunk_ms or default_chunk)
    if chunk not in chunks:
        raise ValueError(f"{key}: chunk_ms must be one of {chunks}, got {chunk}")
    return template.format(q="-int8" if int8 else "", chunk=chunk), chunk


def _pick(names: list[str], part: str, int8: bool) -> str | None:
    """Choose ``part`` (encoder/decoder/joiner) among the repo's onnx files."""
    cands = sorted(
        n for n in names if os.path.basename(n).startswith(part) and n.endswith(".onnx")
    )
    q = [n for n in cands if ".int8." in os.path.basename(n)]
    f = [n for n in cands if ".int8." not in os.path.basename(n)]
    pref = (q or f) if int8 else (f or q)
    return pref[0] if pref else None


def cached_snapshot_dir(repo: str) -> str | None:
    """Snapshot folder of ``repo`` in the HF cache if its ``tokens.txt`` is there.

    (``snapshot_download(local_files_only=True)`` refuses partial snapshots,
    and we deliberately download only one precision.)
    """
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    hit = try_to_load_from_cache(repo, "tokens.txt", **models.pin(repo))
    return os.path.dirname(hit) if isinstance(hit, str) else None


def fetch_model_files(repo_or_path: str, int8: bool = True) -> dict[str, str]:
    """Return local paths ``{encoder, decoder, joiner, tokens}``, downloading
    only the files needed (one precision) from Hugging Face when necessary."""
    p = Path(os.path.expanduser(repo_or_path))
    if p.is_dir():
        names = [x.name for x in p.iterdir()]
        files = {k: _pick(names, k, int8) for k in ("encoder", "decoder", "joiner")}
        if not all(files.values()) or not (p / "tokens.txt").exists():
            raise FileNotFoundError(
                f"{p}: need encoder/decoder/joiner*.onnx and tokens.txt"
            )
        out = {k: str(p / v) for k, v in files.items()}
        out["tokens"] = str(p / "tokens.txt")
        return out

    from huggingface_hub import hf_hub_download, list_repo_files

    # A repository the registry lists is always the revision it pins.
    pin = models.pin(repo_or_path)
    try:
        names = list_repo_files(repo_or_path, **pin)
    except Exception:
        # Offline: fall back to whatever is already in the HF cache.
        local = cached_snapshot_dir(repo_or_path)
        if local is None:
            raise
        return fetch_model_files(local, int8)
    files = {k: _pick(names, k, int8) for k in ("encoder", "decoder", "joiner")}
    if not all(files.values()) or "tokens.txt" not in names:
        raise FileNotFoundError(f"{repo_or_path}: not a sherpa-onnx transducer repo")
    out = {k: hf_hub_download(repo_or_path, v, **pin) for k, v in files.items()}
    out["tokens"] = hf_hub_download(repo_or_path, "tokens.txt", **pin)
    # External-data encoders (fp32 NeMo exports) keep weights next to the graph.
    for extra in ("encoder.weights",):
        if extra in names:
            hf_hub_download(repo_or_path, extra, **pin)
    return out


class SherpaOnlineASR(StreamingASR):
    """Generic sherpa-onnx streaming transducer.

    Options:

    chunk_ms: chunk size for the multi-chunk alias families (selects the repo).
    int8: prefer int8-quantised ONNX files (default True).
    provider: ONNX Runtime provider, ``"cpu"`` (default) or ``"coreml"``.
    num_threads: ORT intra-op threads (default 4).
    decoding_method: ``"greedy_search"`` (default) or ``"modified_beam_search"``.
    tail_pad_ms: trailing silence the model must have seen before finalising.
        Default: per model (0 for NeMo exports, 400 for the icefall Zipformer,
        600 for Kroko / unknown Zipformers). Quiet audio already fed (e.g. the
        engine's endpointing silence) counts towards it, so :meth:`flush` only
        pads the shortfall.
    endpoint: expose sherpa's rule-based endpointer as ``ASRUpdate.eou``.
    rule2_min_trailing_silence: endpointer silence after speech, seconds.
    hotwords_file / hotwords_score: contextual biasing (beam search only).
    lead_pad_ms: silence prepended to an utterance whose first audio is already
        loud (default 200). NeMo exports drop a word that starts at sample 0;
        live audio normally starts with the engine's pre-roll, so this rarely
        triggers.
    timing_offset_ms: signed correction added to token times (default: the
        model's calibrated value, see the module docstring).
    """

    emits_timings = True

    #: Model used when ``model`` is None (subclasses override).
    default_model = "zipformer-en"

    def __init__(
        self,
        model: str | None = None,
        chunk_ms: int | None = None,
        int8: bool = True,
        provider: str = "cpu",
        num_threads: int = 4,
        decoding_method: str = "greedy_search",
        tail_pad_ms: int | None = None,
        endpoint: bool = False,
        rule1_min_trailing_silence: float = 2.4,
        rule2_min_trailing_silence: float = 0.8,
        rule3_min_utterance_length: float = 300.0,
        hotwords_file: str = "",
        hotwords_score: float = 1.5,
        lead_pad_ms: int = 200,
        timing_offset_ms: float | None = None,
        **_options,
    ):
        self.model = model or self.default_model
        self.timing_offset_ms = (
            float(timing_offset_ms)
            if timing_offset_ms is not None
            else DEFAULT_TIMING_OFFSETS_MS.get(
                self.model.removeprefix("nvidia/"), FALLBACK_TIMING_OFFSET_MS
            )
        )
        self.int8 = int8
        self.provider = provider
        self.num_threads = int(num_threads)
        self.decoding_method = decoding_method
        self.tail_pad_ms = (
            default_tail_ms(self.model) if tail_pad_ms is None else int(tail_pad_ms)
        )
        self.emits_eou = bool(endpoint)
        self.rules = (
            float(rule1_min_trailing_silence),
            float(rule2_min_trailing_silence),
            float(rule3_min_utterance_length),
        )
        self.hotwords_file = hotwords_file
        self.hotwords_score = float(hotwords_score)
        self.lead_pad = int(SAMPLE_RATE * int(lead_pad_ms) / 1000)
        self.repo, self.latency_ms = resolve_repo(self.model, chunk_ms, int8)
        self._fed = False
        self._quiet = 0  # trailing quiet samples fed this utterance
        self._rec = None
        self._stream = None
        self._text = ""
        self._eou_sent = False

    def load(self) -> None:
        import sherpa_onnx

        files = fetch_model_files(self.repo, self.int8)
        self._rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=files["tokens"],
            encoder=files["encoder"],
            decoder=files["decoder"],
            joiner=files["joiner"],
            num_threads=self.num_threads,
            sample_rate=SAMPLE_RATE,
            provider=self.provider,
            decoding_method=self.decoding_method,
            enable_endpoint_detection=self.emits_eou,
            rule1_min_trailing_silence=self.rules[0],
            rule2_min_trailing_silence=self.rules[1],
            rule3_min_utterance_length=self.rules[2],
            hotwords_file=self.hotwords_file,
            hotwords_score=self.hotwords_score,
        )
        self.files = files
        self.reset()
        # Warm-up: the first decode allocates ORT buffers (~100s of ms).
        self.accept(np.zeros(SAMPLE_RATE, dtype=np.float32))
        self.flush()
        self.reset()

    def reset(self) -> None:
        if self._rec is not None:
            self._stream = self._rec.create_stream()
        self._text = ""
        self._eou_sent = False
        self._fed = False
        self._quiet = 0
        self._lead_s = 0.0  # lead padding inserted before the first audio
        self._audio_s = 0.0  # real audio accepted this utterance

    def close(self) -> None:
        self._stream = None
        self._rec = None

    def _decode(self) -> list[ASRUpdate]:
        rec, s = self._rec, self._stream
        while rec.is_ready(s):
            rec.decode_stream(s)
        res = rec.get_result_all(s)
        new = res.text.strip()  # what OnlineRecognizer.get_result returns
        out: list[ASRUpdate] = []
        if new != self._text:
            timings = self._timings(new, res)
            if new.startswith(self._text):
                pos = len(self._text)
                out.append(ASRUpdate(delta=new[pos:], timings=slice_from(timings, pos)))
            else:
                out.append(ASRUpdate(text=new, timings=timings))
            self._text = new
        if self.emits_eou and not self._eou_sent and self._text and rec.is_endpoint(s):
            self._eou_sent = True
            out.append(ASRUpdate(eou=True))
        return out

    def _timings(self, text: str, res):
        toks = token_timings(list(res.tokens), list(res.timestamps), -self._lead_s)
        off, hi = self.timing_offset_ms / 1000.0, self._audio_s
        return align_text(
            text, [(t, shift(a, off, hi), shift(b, off, hi)) for t, a, b in toks]
        )

    def accept(self, audio: np.ndarray) -> list[ASRUpdate]:
        if self._stream is None:
            raise RuntimeError("call load() first")
        a = np.asarray(audio, dtype=np.float32).reshape(-1)
        if a.size == 0:
            return []
        self._audio_s += a.size / SAMPLE_RATE
        if not self._fed:
            self._fed = True
            head = a[: SAMPLE_RATE // 33]
            if self.lead_pad and float(np.sqrt(np.mean(head * head))) > 3e-3:
                a = np.concatenate([np.zeros(self.lead_pad, dtype=np.float32), a])
                self._lead_s = self.lead_pad / SAMPLE_RATE
        self._stream.accept_waveform(SAMPLE_RATE, a)
        self._track_quiet(a)
        return self._decode()

    def _track_quiet(self, a: np.ndarray, block: int = 160, rms: float = 3e-3) -> None:
        """Update the count of trailing quiet samples (10 ms block RMS)."""
        n = a.size // block
        if n == 0:
            loud = float(np.sqrt(np.mean(a * a))) >= rms
            self._quiet = 0 if loud else self._quiet + a.size
            return
        e = np.sqrt(np.mean(a[: n * block].reshape(n, block) ** 2, axis=1)) >= rms
        if not e.any():
            self._quiet += a.size
        else:
            last = int(np.flatnonzero(e)[-1])
            self._quiet = a.size - (last + 1) * block

    def flush(self) -> list[ASRUpdate]:
        if self._stream is None:
            return []
        need = int(SAMPLE_RATE * self.tail_pad_ms / 1000) - self._quiet
        if self._fed and need > 0:
            self._stream.accept_waveform(SAMPLE_RATE, np.zeros(need, dtype=np.float32))
            self._quiet += need
        self._stream.input_finished()
        out = self._decode()
        return [u for u in out if not u.eou]

    def describe(self) -> dict:
        d = super().describe()
        d.update(repo=self.repo, provider=self.provider, int8=self.int8)
        return d


class SherpaParakeetUnifiedASR(SherpaOnlineASR):
    """Parakeet Unified EN 0.6B, streaming sherpa-onnx export (default 560 ms).

    ``chunk_ms`` picks the export: 240, 560 (default; NVIDIA's accuracy sweet
    spot) or 1120. Other options as :class:`SherpaOnlineASR`.
    """

    default_model = "nvidia/parakeet-unified-en-0.6b"

    def __init__(self, model: str | None = None, chunk_ms: int | None = 560, **options):
        model = model or self.default_model
        key = model.removeprefix("nvidia/")
        if key != "parakeet-unified-en-0.6b" and not (
            "parakeet-unified" in model or Path(os.path.expanduser(model)).is_dir()
        ):
            raise ValueError(f"not a Parakeet Unified model: {model!r}")
        super().__init__(model=model, chunk_ms=chunk_ms, **options)
        if self.latency_ms is None:
            self.latency_ms = chunk_ms

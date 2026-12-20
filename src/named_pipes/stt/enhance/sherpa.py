"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

sherpa-onnx streaming speech enhancement: GTCRN, DPDFNet and VoxLock.

All three run through sherpa-onnx's ``OnlineSpeechDenoiser`` (sherpa-onnx
>= 2.0.3) on ONNX Runtime (CPU). The ONNX files come from the official k2-fsa
release https://github.com/k2-fsa/sherpa-onnx/releases/tag/speech-enhancement-models
and are cached under ``~/.cache/named_pipes/models``. ``model=`` also accepts a
local file (GTCRN/DPDFNet) or directory (VoxLock).

**GTCRN** (``arch="gtcrn"``, ``gtcrn_simple.onnx``) — MIT, 48.2K parameters,
16 kHz native, 512-point STFT with a 256-sample hop. Measured on an Apple
Silicon CPU (1 thread, 80 ms chunks): ~3.1 ms per chunk (RTF ~0.04); 32 ms
delay through this wrapper (sherpa's output is sample-aligned with the input
but produced up to 511 samples late). Synthetic tests: SI-SDR +11.7/+9.8/+8.0
dB in white noise at 0/5/10 dB, but ~0 to +3 dB in babble — weaker than
DPDFNet, and its fluctuating residual noise still fools an energy VAD
(non-speech noise frames flagged as speech fall only from ~55% to ~25-28%,
with more onsets than the raw noise; in a 10 dB white-noise pipeline run the
energy VAD never endpointed). Pair GTCRN with Silero/TEN VAD, or use DPDFNet.

**DPDFNet** (``arch="dpdfnet"``) — Apache-2.0, Ceva (December 2025):
DeepFilterNet2 encoder plus dual-path RNN blocks. The release ships
``dpdfnet_baseline``, ``dpdfnet2``, ``dpdfnet4`` and ``dpdfnet8`` (16 kHz,
more dual-path blocks = more compute) and ``dpdfnet2_48khz_hr`` (48 kHz; sherpa
resamples the input internally and this wrapper resamples the output back to
16 kHz). Default ``dpdfnet2.onnx``. 20 ms window, 10 ms hop; the exported
graph additionally delays its output by 40 ms (measured by cross-correlation,
identical for all variants), so the wrapper reports 60 ms. Cost per 80 ms
chunk (1 thread): baseline ~4 ms, dpdfnet2 ~7 ms, dpdfnet4 ~10 ms, dpdfnet8
~17 ms, 48 kHz hr ~16 ms (RTF 0.05-0.21). Synthetic tests (dpdfnet2): SI-SDR +14.0/+11.8/+9.6
dB in white noise at 0/5/10 dB and +5.1/+5.6/+5.5 dB in babble; stationary and
bursty non-speech noise stopped triggering an energy VAD entirely. Ceva's
paper reports PESQ 3.14-3.20 vs 2.76 for DeepFilterNet3 and 2.21 for GTCRN on
its own low-SNR set (self-reported).

**VoxLock** — Apache-2.0, 27.3M parameters (BSRNN separator with an ECAPA
speaker encoder), 16 kHz, 24 ms algorithmic latency (512-point STFT, 128 hop).
Target-speaker extraction: keeps one talker, removes the other voices. With no
voice sample sherpa passes audio through unchanged until it has heard 3 s of
speech (10 ms frames >= 10 dB above the 2 s noise floor), takes that speech as
the caller, warms the stream up on the call so far and fades in. The wrapper
adds sherpa's output-production lag, so ``delay_ms`` is 32 ms. Cost with the
int8 chunk model: ~38 ms per 80 ms chunk on one thread (RTF ~0.48), ~29 ms
with ``num_threads=2`` (RTF ~0.36); loading takes ~0.6 s; peak RSS ~0.4-0.55 GB. At the moment of auto-enrollment
sherpa re-runs the stream over the audio heard so far inside one call (see
``max_warmup_s``): expect one ~0.6-1.1 s stall (3.7 s without the trim
after 12 s of room noise). Synthetic tests (Samantha vs
Daniel ``say`` voices): a competing talker speaking alone after enrollment is
attenuated by ~45-50 dB; in 0 dB overlap SI-SDR rises from ~0-2 dB to ~16-17
dB with the target level unchanged. If the competitor talks first, auto
enrollment locks onto the wrong voice (the target is then removed) — enroll a
clip of the intended talker for that case. The model card reports Krisp Voice
Isolation Benchmark WER 23.21% -> 4.95% (Parakeet) and AMI 33.03% -> 10.12% —
single-author, self-reported, no independent replication yet.

Caveats:

* Denoisers feed the VAD/turn path only by default; generic denoising before a
  modern recognizer usually hurts WER (``Realtime ASR companion models.md``).
* sherpa-onnx's Python binding has no ``set_voice_sample``; :meth:`enroll`
  writes the clip to a temporary WAV and rebuilds the denoiser (~0.5 s), so
  call it outside the hot path.
* sherpa forgets an auto-enrolled caller on ``reset()``. This wrapper mirrors
  sherpa's enrollment detector, keeps the clip it used and re-applies it on
  :meth:`reset`; :meth:`reset_speaker` forgets it.
* An unsupported DPDFNet export makes sherpa call ``exit()``; only the release
  file names below (or local files you trust) are accepted.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np

from named_pipes import models
from named_pipes.stt.enhance._download import (
    cache_root,
    download,
    extract_tar,
    fetch,
)
from named_pipes.stt.pipeline.base import (
    SAMPLE_RATE,
    Denoiser,
    Isolator,
    StreamResampler,
    as_mono_f32,
)

RELEASE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models"
)

#: Files in the official release, by architecture.
RELEASE_FILES = {
    "gtcrn": ("gtcrn_simple.onnx",),
    "dpdfnet": (
        "dpdfnet_baseline.onnx",
        "dpdfnet2.onnx",
        "dpdfnet4.onnx",
        "dpdfnet8.onnx",
        "dpdfnet2_48khz_hr.onnx",
    ),
}
DEFAULT_FILES = {"gtcrn": "gtcrn_simple.onnx", "dpdfnet": "dpdfnet2.onnx"}
#: Names people (and older notes) use for the 16 kHz files.
ALIASES = {
    "gtcrn": "gtcrn_simple.onnx",
    "dpdfnet": "dpdfnet2.onnx",
    "dpdfnet_16khz.onnx": "dpdfnet_baseline.onnx",
    "dpdfnet2_16khz.onnx": "dpdfnet2.onnx",
    "dpdfnet4_16khz.onnx": "dpdfnet4.onnx",
    "dpdfnet8_16khz.onnx": "dpdfnet8.onnx",
}
#: Output delay built into each exported graph, in ms (measured).
INHERENT_DELAY_MS = {"gtcrn": 0.0, "dpdfnet": 40.0}

VOXLOCK_BUNDLES = {
    # name: (archive, directory, chunk model file)
    "voxlock": (
        "sherpa-onnx-voxlock-int8.tar.bz2",
        "sherpa-onnx-voxlock-int8",
        "chunk_int8.onnx",
    ),
    "voxlock-int8": (
        "sherpa-onnx-voxlock-int8.tar.bz2",
        "sherpa-onnx-voxlock-int8",
        "chunk_int8.onnx",
    ),
    "voxlock-fp32": (
        "sherpa-onnx-voxlock.tar.bz2",
        "sherpa-onnx-voxlock",
        "chunk.onnx",
    ),
}
#: VoxLock output lags input by n_fft - hop (384) plus up to one hop (127).
VOXLOCK_PAD = 512


def _import_sherpa():
    try:
        import sherpa_onnx
    except ImportError as e:  # pragma: no cover - depends on env
        raise ImportError(
            "sherpa-onnx is required for this enhancer: pip install 'sherpa-onnx>=2.0.3'"
        ) from e
    if not hasattr(sherpa_onnx, "OnlineSpeechDenoiser"):
        raise ImportError("sherpa-onnx >= 2.0.3 is required (no OnlineSpeechDenoiser)")
    return sherpa_onnx


class _AlignedOutput:
    """FIFO that turns variable-length model output into same-length output.

    Starts with ``pad`` zeros, so as long as the model never lags its input by
    more than ``pad`` samples the caller always gets exactly what it gave.
    """

    def __init__(self, pad: int):
        self.pad = int(pad)
        self.underruns = 0
        self.reset()

    def reset(self) -> None:
        self._buf = np.zeros(self.pad, dtype=np.float32)

    def push(self, samples: np.ndarray) -> None:
        if len(samples):
            self._buf = np.concatenate(
                [self._buf, samples.astype(np.float32, copy=False)]
            )

    def pop(self, n: int) -> np.ndarray:
        out = self._buf[:n]
        self._buf = self._buf[n:]
        if len(out) < n:  # model lagged more than expected — keep length anyway
            self.underruns += 1
            out = np.concatenate([out, np.zeros(n - len(out), np.float32)])
        return out


class _SherpaEnhancer:
    """Shared plumbing: run an ``OnlineSpeechDenoiser`` with same-length output."""

    _sd = None
    _post: StreamResampler | None = None
    _fifo: _AlignedOutput | None = None

    def _run(self, audio: np.ndarray) -> np.ndarray:
        x = as_mono_f32(audio)
        if x.size == 0:
            return x
        r = self._sd(x, SAMPLE_RATE)
        y = np.asarray(r.samples, dtype=np.float32)
        if self._post is not None:
            y = self._post(y)
        self._fifo.push(y)
        return self._fifo.pop(len(x))

    def _measure_lag(self, n: int = 4096) -> int:
        """Worst-case (input - output) sample lag, fed one sample at a time.

        Output of these frame-based models depends only on the total input
        count, so the max over every prefix length bounds any chunking.
        """
        tout = lag = 0
        rng = np.random.default_rng(0)
        z = (1e-3 * rng.standard_normal(n)).astype(np.float32)
        for i in range(n):
            y = np.asarray(
                self._sd(z[i : i + 1], SAMPLE_RATE).samples, dtype=np.float32
            )
            if self._post is not None:
                y = self._post(y)
            tout += len(y)
            lag = max(lag, i + 1 - tout)
        self._sd.reset()
        if self._post is not None:
            self._post.reset()
        return lag


class SherpaDenoiser(_SherpaEnhancer, Denoiser):
    """GTCRN or DPDFNet streaming denoiser via sherpa-onnx.

    Options: ``arch`` ("gtcrn" | "dpdfnet"; inferred from the file name when
    omitted), ``num_threads`` (default 1), ``provider`` ("cpu"),
    ``cache_dir``, ``inherent_delay_ms`` (override the measured graph delay
    for a custom export).
    """

    def __init__(
        self,
        model: str | None = None,
        arch: str | None = None,
        num_threads: int = 1,
        provider: str = "cpu",
        cache_dir: str | None = None,
        inherent_delay_ms: float | None = None,
        **_options,
    ):
        if arch is None:
            name = os.path.basename(str(model or "")).lower()
            arch = "dpdfnet" if "dpdfnet" in name else "gtcrn"
        arch = arch.lower()
        if arch not in RELEASE_FILES:
            raise ValueError(
                f"arch must be one of {sorted(RELEASE_FILES)}, got {arch!r}"
            )
        self.arch = arch
        self.model = model or DEFAULT_FILES[arch]
        self.num_threads = int(num_threads)
        self.provider = provider
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else None
        self._inherent_ms = (
            INHERENT_DELAY_MS[arch]
            if inherent_delay_ms is None
            else float(inherent_delay_ms)
        )
        self.model_path: Path | None = None
        self.model_sample_rate: int | None = None
        self.delay_ms = 0.0

    def resolve_model(self) -> Path:
        """Local path of the model file, downloading a release file if needed."""
        m = str(self.model)
        p = Path(m).expanduser()
        if p.is_file():
            return p
        if os.sep in m:
            raise FileNotFoundError(f"model file not found: {m}")
        name = ALIASES.get(m, m)
        if not name.endswith(".onnx"):
            name = ALIASES.get(name + ".onnx", name + ".onnx")
        if name not in RELEASE_FILES[self.arch]:
            raise ValueError(
                f"unknown {self.arch} model {m!r}; release files: {', '.join(RELEASE_FILES[self.arch])}"
                " (or pass a local .onnx path)"
            )
        root = self.cache_dir or cache_root() / "sherpa-speech-enhancement"
        # A file the model registry lists comes from the address it gives and
        # is checked against its SHA-256; any other release file is not.
        listed = models.download(f"sherpa-speech-enhancement/{name}")
        if listed is not None:
            return fetch(listed, root / name)
        return download(f"{RELEASE_URL}/{name}", root / name)

    def load(self) -> None:
        so = _import_sherpa()
        self.model_path = self.resolve_model()
        mc = so.OfflineSpeechDenoiserModelConfig(
            num_threads=self.num_threads, debug=False, provider=self.provider
        )
        if self.arch == "gtcrn":
            mc.gtcrn = so.OfflineSpeechDenoiserGtcrnModelConfig(
                model=str(self.model_path)
            )
        else:
            mc.dpdfnet = so.OfflineSpeechDenoiserDpdfNetModelConfig(
                model=str(self.model_path)
            )
        cfg = so.OnlineSpeechDenoiserConfig(model=mc)
        if not cfg.validate():
            raise ValueError(f"invalid sherpa-onnx denoiser config: {cfg}")
        self._sd = so.OnlineSpeechDenoiser(cfg)
        self.model_sample_rate = int(self._sd.sample_rate)
        self._post = (
            StreamResampler(self.model_sample_rate, SAMPLE_RATE)
            if self.model_sample_rate != SAMPLE_RATE
            else None
        )
        pad = self._measure_lag()
        self._fifo = _AlignedOutput(pad)
        self.delay_ms = 1000.0 * pad / SAMPLE_RATE + self._inherent_ms

    def process(self, audio: np.ndarray) -> np.ndarray:
        if self._sd is None:
            self.load()
        return self._run(audio)

    def reset(self) -> None:
        if self._sd is not None:
            self._sd.reset()
            if self._post is not None:
                self._post.reset()
            self._fifo.reset()

    def close(self) -> None:
        self._sd = None

    def describe(self) -> dict:
        d = super().describe()
        d.update(arch=self.arch, model_sample_rate=self.model_sample_rate)
        return d


class _EnrollmentTracker:
    """Mirror of sherpa's VoxLock online enrollment detector.

    Speech = 10 ms frames whose energy is >= 10 dB above the quietest of the
    last 200 non-silent frames (needs >= 20). Once ``seconds`` of speech have
    been collected, :attr:`clip` holds them — the same clip sherpa uses.
    """

    SILENCE_DB = -90.0
    MARGIN_DB = 10.0
    FLOOR_FRAMES = 200
    MIN_FLOOR_FRAMES = 20

    def __init__(self, seconds: float = 3.0, sr: int = SAMPLE_RATE):
        self.frame = sr // 100
        self.needed = int(seconds * 100) * self.frame
        self.reset()

    def reset(self) -> None:
        self._rest = np.zeros(0, dtype=np.float32)
        self._energy: list[float] = []
        self._voiced: list[np.ndarray] = []
        self._n_voiced = 0
        self.clip: np.ndarray | None = None
        self.samples_seen = 0
        # Input sample indices (since the last reset) of enrollment and of the
        # end of the most recent speech frame.
        self.enrolled_at: int | None = None
        self.last_voiced: int | None = None

    @property
    def voiced_samples(self) -> int:
        return self._n_voiced

    def push(self, x: np.ndarray) -> None:
        if self.clip is not None:
            return
        self._rest = np.concatenate([self._rest, x])
        nf = len(self._rest) // self.frame
        for i in range(nf):
            fr = self._rest[i * self.frame : (i + 1) * self.frame]
            db = 10.0 * np.log10(float(np.mean(fr.astype(np.float64) ** 2)) + 1e-10)
            if db > self.SILENCE_DB:
                self._energy.append(db)
                if len(self._energy) > self.FLOOR_FRAMES:
                    self._energy.pop(0)
            if (
                len(self._energy) >= self.MIN_FLOOR_FRAMES
                and db >= min(self._energy) + self.MARGIN_DB
            ):
                self._voiced.append(fr.copy())
                self._n_voiced += len(fr)
                self.last_voiced = self.samples_seen + (i + 1) * self.frame
                if self._n_voiced >= self.needed:
                    self.clip = np.concatenate(self._voiced)[: self.needed]
                    self.enrolled_at = self.samples_seen + (i + 1) * self.frame
                    self._voiced = []
                    self._energy = []
                    self.samples_seen += nf * self.frame
                    self._rest = np.zeros(0, dtype=np.float32)
                    return
        self.samples_seen += nf * self.frame
        self._rest = self._rest[nf * self.frame :]


class SherpaVoxLockIsolator(_SherpaEnhancer, Isolator):
    """VoxLock target-speaker isolation via sherpa-onnx's online denoiser.

    ``model``: "voxlock" (int8 chunk model, default), "voxlock-fp32", or a
    local directory holding ``enroll.onnx`` and ``chunk*.onnx``. Options:
    ``voice_sample`` (path to a WAV with >= 3 s of the target, or a 16 kHz
    float array), ``num_threads`` (1), ``provider``, ``cache_dir``,
    ``keep_speaker_on_reset`` (True), ``max_warmup_s`` (4.0; see below).

    At auto-enrollment sherpa re-runs the stream over all audio since its
    last reset (up to 30 s) inside one ``process`` call — a stall of about
    0.4 x that duration. While nothing has been enrolled yet and no speech is
    being collected, this wrapper resets sherpa every ``max_warmup_s`` seconds
    (sherpa is in exact passthrough then, so nothing is lost), which bounds
    the stall to ~0.5-1.3 s (measured). ``None`` disables this.
    """

    def __init__(
        self,
        model: str | None = None,
        voice_sample: str | np.ndarray | None = None,
        num_threads: int = 1,
        provider: str = "cpu",
        cache_dir: str | None = None,
        keep_speaker_on_reset: bool = True,
        max_warmup_s: float | None = 4.0,
        **_options,
    ):
        self.model = model or "voxlock"
        self.num_threads = int(num_threads)
        self.provider = provider
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else None
        self.keep_speaker_on_reset = keep_speaker_on_reset
        self.max_warmup_s = max_warmup_s
        self._tracker_offset = 0
        self._voice_sample: np.ndarray | None = None
        self._voice_sample_path: str | None = None
        if isinstance(voice_sample, (str, os.PathLike)):
            self._voice_sample_path = str(voice_sample)
        elif voice_sample is not None:
            self._voice_sample = as_mono_f32(voice_sample)
        self._tracker = _EnrollmentTracker()
        self._models: tuple[str, str] | None = None
        self._tmpdir: tempfile.TemporaryDirectory | None = None
        self.delay_ms = 1000.0 * VOXLOCK_PAD / SAMPLE_RATE

    # -- model files ---------------------------------------------------------

    def resolve_models(self) -> tuple[str, str]:
        """(enroll_model, chunk_model) paths, downloading the bundle if needed."""
        p = Path(str(self.model)).expanduser()
        if p.is_dir():
            enroll = p / "enroll.onnx"
            chunks = sorted(p.glob("chunk_int8.onnx")) or sorted(p.glob("chunk*.onnx"))
            if not enroll.is_file() or not chunks:
                raise FileNotFoundError(f"{p} must contain enroll.onnx and chunk*.onnx")
            return str(enroll), str(chunks[0])
        if self.model not in VOXLOCK_BUNDLES:
            raise ValueError(
                f"unknown VoxLock model {self.model!r}; use one of {sorted(VOXLOCK_BUNDLES)}"
                " or a local directory"
            )
        archive, dirname, chunk = VOXLOCK_BUNDLES[self.model]
        root = self.cache_dir or cache_root() / "voxlock"
        d = root / dirname
        if not (d / "enroll.onnx").is_file() or not (d / chunk).is_file():
            # The registry's address, checked against its SHA-256, if it
            # lists the bundle.
            listed = models.download(f"voxlock/{archive}")
            if listed is not None:
                tb = fetch(listed, root / archive)
            else:
                tb = download(f"{RELEASE_URL}/{archive}", root / archive)
            extract_tar(tb, root)
            tb.unlink(missing_ok=True)
        return str(d / "enroll.onnx"), str(d / chunk)

    # -- lifecycle -----------------------------------------------------------

    def _write_voice_sample(self, audio: np.ndarray) -> str:
        import soundfile as sf

        if self._tmpdir is None:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="voxlock-")
        path = os.path.join(self._tmpdir.name, "voice_sample.wav")
        sf.write(path, audio.astype(np.float32), SAMPLE_RATE, subtype="FLOAT")
        return path

    def _build(self) -> None:
        so = _import_sherpa()
        if self._models is None:
            self._models = self.resolve_models()
        enroll, chunk = self._models
        vs = ""
        if self._voice_sample is not None:
            vs = self._write_voice_sample(self._voice_sample)
        elif self._voice_sample_path:
            vs = self._voice_sample_path
        mc = so.OfflineSpeechDenoiserModelConfig(
            voxlock=so.OfflineSpeechDenoiserVoxLockModelConfig(
                enroll_model=enroll, chunk_model=chunk, voice_sample=vs
            ),
            num_threads=self.num_threads,
            debug=False,
            provider=self.provider,
        )
        cfg = so.OnlineSpeechDenoiserConfig(model=mc)
        if not cfg.validate():
            raise ValueError(f"invalid sherpa-onnx VoxLock config: {cfg}")
        self._sd = so.OnlineSpeechDenoiser(cfg)
        sr = int(self._sd.sample_rate)
        if sr != SAMPLE_RATE:  # pragma: no cover - the released model is 16 kHz
            self._post = StreamResampler(sr, SAMPLE_RATE)
        self._fifo = _AlignedOutput(VOXLOCK_PAD)
        self._tracker.reset()
        self._tracker_offset = 0

    def load(self) -> None:
        if self._voice_sample_path and self._voice_sample is None:
            from named_pipes.stt.pipeline.audio_io import load_audio

            clip = load_audio(self._voice_sample_path)
            if len(clip) < 3 * SAMPLE_RATE:
                raise ValueError(
                    "VoxLock voice_sample must hold at least 3 s of speech"
                )
            self._voice_sample = clip
        self._build()

    @property
    def enrolled(self) -> bool:
        """True once a target voice is set (explicitly or heard in the call)."""
        return self._voice_sample is not None or self._tracker.clip is not None

    @property
    def enrolled_at_s(self) -> float | None:
        """Stream time (s) of auto-enrollment since the last reset, if any."""
        t = self._tracker.enrolled_at
        return None if t is None else (t + self._tracker_offset) / SAMPLE_RATE

    def process(self, audio: np.ndarray) -> np.ndarray:
        if self._sd is None:
            self.load()
        x = as_mono_f32(audio)
        if self._voice_sample is None and self._tracker.clip is None:
            self._tracker.push(x)
            y = self._run(x)
            if self._should_trim_warmup():
                # Passthrough has zero lag, so a reset here drops no output.
                self._tracker_offset += self._tracker.samples_seen + len(
                    self._tracker._rest
                )
                self._sd.reset()
                self._tracker.reset()
            return y
        return self._run(x)

    def _should_trim_warmup(self) -> bool:
        tr = self._tracker
        if not self.max_warmup_s or tr.clip is not None:
            return False
        if tr.samples_seen < self.max_warmup_s * SAMPLE_RATE:
            return False
        if tr.voiced_samples == 0:
            return True
        idle = tr.samples_seen - (tr.last_voiced or 0)
        # Far from the 3 s needed and the talker has paused: start afresh.
        return idle > 2 * SAMPLE_RATE and tr.voiced_samples < 1.5 * SAMPLE_RATE

    def reset(self) -> None:
        """Drop stream state; keep the target voice (unless configured not to)."""
        if self._sd is None:
            return
        auto_clip = self._tracker.clip
        if (
            self.keep_speaker_on_reset
            and self._voice_sample is None
            and auto_clip is not None
        ):
            self._voice_sample = auto_clip  # sherpa would forget it; rebuild with it
            self._build()
            return
        if not self.keep_speaker_on_reset and self._voice_sample is not None:
            self.reset_speaker()
            return
        self._sd.reset()
        self._fifo.reset()
        self._tracker.reset()
        self._tracker_offset = 0

    def reset_speaker(self) -> None:
        """Forget the target voice; passthrough until 3 s of speech is heard."""
        self._voice_sample = None
        self._voice_sample_path = None
        if self._sd is not None:
            self._build()
        else:
            self._tracker.reset()
            self._tracker_offset = 0

    def enroll(self, audio: np.ndarray) -> None:
        """Use a clean clip (>= 3 s, 16 kHz) of the target talker.

        Rebuilds the sherpa denoiser (~0.5 s) and resets the stream.
        """
        clip = as_mono_f32(audio)
        if len(clip) < 3 * SAMPLE_RATE:
            raise ValueError("VoxLock enrollment needs at least 3 s of audio")
        self._voice_sample = clip.copy()
        self._voice_sample_path = None
        if self._sd is not None:
            self._build()

    def close(self) -> None:
        self._sd = None
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def describe(self) -> dict:
        d = super().describe()
        d.update(enrolled=self.enrolled)
        return d

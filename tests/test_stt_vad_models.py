"""Voice activity detectors in ``named_pipes.stt.vad`` (Silero ONNX/torch,
Silero MLX, TEN, FireRedVAD, Inworld SAVA, NVIDIA MarbleNet, WebRTC).

Every model test skips cleanly when its package is missing or its weights are
not already cached locally, and needs macOS ``say`` to synthesise speech.
Pre-fetch weights with::

    huggingface-cli download mlx-community/silero-vad
    huggingface-cli download FireRedTeam/FireRedVAD --include "Stream-VAD/*"
    huggingface-cli download inworld/sava sava.safetensors
    huggingface-cli download nvidia/Frame_VAD_Multilingual_MarbleNet_v2.0

Packages: ``silero-vad onnxruntime torch mlx-audio ten-vad sherpa-onnx
fireredvad inworld-sava webrtcvad-wheels``.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from named_pipes.stt.pipeline import registry

SR = 16000


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def speech(tmp_path_factory) -> np.ndarray:
    if shutil.which("say") is None:
        pytest.skip("macOS `say` not available")
    sf = pytest.importorskip("soundfile")
    path = tmp_path_factory.mktemp("vad") / "speech.wav"
    subprocess.run(
        [
            "say",
            "-o",
            str(path),
            "--file-format=WAVE",
            "--data-format=LEI16@16000",
            "Voice activity detection decides which parts of the signal contain speech.",
        ],
        check=True,
    )
    a, sr = sf.read(path, dtype="float32")
    assert sr == SR
    nz = np.nonzero(np.abs(a) > 1e-3)[0]
    a = a[nz[0] : nz[-1]]
    return (a * (0.1 / (np.sqrt(np.mean(a**2)) + 1e-9))).astype(
        np.float32
    )  # ~ -20 dBFS


def _scene(speech: np.ndarray):
    """quiet floor | speech | quiet floor | white noise, with segment slices."""
    rng = np.random.default_rng(0)
    quiet = (rng.standard_normal(SR) * 1e-4).astype(np.float32)
    noise = (rng.standard_normal(2 * SR) * 0.03).astype(np.float32)
    audio = np.concatenate([quiet, speech, quiet, noise])
    s0, s1 = len(quiet), len(quiet) + len(speech)
    n0 = s1 + len(quiet)
    return audio, (s0, s1), (s1 + SR // 4, n0), (n0, len(audio))


def _probs(vad, audio: np.ndarray) -> np.ndarray:
    f = vad.frame_samples
    return np.array([vad(audio[i : i + f]) for i in range(0, len(audio) - f + 1, f)])


def _seg_mean(p: np.ndarray, f: int, seg, trim: int = 0) -> float:
    a, b = seg
    return float(p[a // f + trim : b // f - trim].mean())


# ---------------------------------------------------------------------------
# Availability
# ---------------------------------------------------------------------------


def _need(*modules: str) -> None:
    for m in modules:
        try:
            found = importlib.util.find_spec(m) is not None
        except ModuleNotFoundError:  # dotted name whose parent package is missing
            found = False
        if not found:
            pytest.skip(f"{m} not installed")


def _hf_cached(repo: str, filename: str, revision: str | None = None) -> None:
    hub = pytest.importorskip("huggingface_hub")
    path = hub.try_to_load_from_cache(repo, filename, revision=revision)
    if not isinstance(path, str):
        pytest.skip(f"{repo}/{filename} not in the Hugging Face cache")


def _sava_cached() -> None:
    _need("inworld.sava")
    from inworld.sava import registry as sreg

    rel = sreg.MODELS["inworld/sava"]
    _hf_cached(rel.repo_id, rel.filename, rel.revision)


def _silero_mlx_default_available() -> None:
    _need("mlx_audio", "silero_vad")
    default = registry.spec("vad", "silero-mlx").default_model or ""
    if "/" in default:  # a Hugging Face repo rather than the bundled v6 weights
        _hf_cached(default, "model.safetensors")


def _ten_sherpa_cached() -> None:
    _need("sherpa_onnx")
    p = Path.home() / ".cache" / "named_pipes" / "sherpa-onnx" / "ten-vad.onnx"
    if not p.exists():
        pytest.skip(f"{p} not downloaded (TenVAD(backend='sherpa').load() fetches it)")


# name, options, availability check, expected frame_samples, neural (rejects white noise)
CASES = [
    (
        "silero",
        {"backend": "onnx"},
        lambda: _need("silero_vad", "onnxruntime"),
        512,
        True,
    ),
    ("silero", {"backend": "torch"}, lambda: _need("silero_vad", "torch"), 512, True),
    ("silero-mlx", {}, lambda: _silero_mlx_default_available(), 512, True),
    (
        "silero-mlx",
        {"model": "silero-vad"},
        lambda: _need("mlx_audio", "silero_vad"),
        512,
        True,
    ),
    (
        "silero-mlx",
        {"model": "mlx-community/silero-vad"},
        lambda: (
            _need("mlx_audio"),
            _hf_cached("mlx-community/silero-vad", "model.safetensors"),
        ),
        512,
        True,
    ),
    ("ten", {}, lambda: _need("ten_vad"), 256, True),
    ("ten", {"hop_ms": 10}, lambda: _need("ten_vad"), 160, True),
    ("ten", {"backend": "sherpa"}, _ten_sherpa_cached, 256, False),
    (
        "firered",
        {},
        lambda: (
            _need("kaldi_native_fbank", "kaldiio"),
            _hf_cached("FireRedTeam/FireRedVAD", "Stream-VAD/model.pth.tar"),
        ),
        160,
        True,
    ),
    ("sava", {}, _sava_cached, 640, True),
    ("sava", {"mode": "on_time"}, _sava_cached, 640, True),
    (
        "marblenet",
        {},
        lambda: _hf_cached(
            "nvidia/Frame_VAD_Multilingual_MarbleNet_v2.0",
            "frame_vad_multilingual_marblenet_v2.0.nemo",
        ),
        320,
        True,
    ),
    ("webrtc", {}, lambda: _need("webrtcvad"), 480, False),
    (
        "webrtc",
        {"frame_ms": 10, "aggressiveness": 1},
        lambda: _need("webrtcvad"),
        160,
        False,
    ),
]


def _ids(c):
    return c[0] + (
        "[" + ",".join(f"{k}={v}" for k, v in c[1].items()) + "]" if c[1] else ""
    )


def _build(name, options):
    opts = dict(options)
    model = opts.pop("model", None)
    vad = registry.build("vad", name, model, **opts)
    vad.load()
    return vad


@pytest.fixture(scope="module")
def _vads():
    cache = {}

    def get(name, options):
        key = (name, tuple(sorted(options.items())))
        if key not in cache:
            cache[key] = _build(name, options)
        return cache[key]

    return get


# ---------------------------------------------------------------------------
# Generic contract tests
# ---------------------------------------------------------------------------


def test_constructors_are_light():
    # Nothing heavy in __init__: constructing every VAD must not load weights.
    for name in (
        "silero",
        "silero-mlx",
        "ten",
        "firered",
        "sava",
        "marblenet",
        "webrtc",
    ):
        vad = registry.build("vad", name)
        assert vad.frame_samples > 0
        assert vad.name == name


@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_vad_separates_speech(case, speech, _vads):
    name, options, check, frame, neural = case
    check()
    vad = _vads(name, options)
    assert vad.frame_samples == frame
    audio, sp, quiet, noise = _scene(speech)
    vad.reset()
    p = _probs(vad, audio)
    assert np.all((p >= 0.0) & (p <= 1.0))
    f = vad.frame_samples
    trim = max(1, 200 // (f // 16))  # skip ~200 ms at segment edges
    p_speech = _seg_mean(p, f, sp, trim)
    p_quiet = _seg_mean(p, f, quiet, trim)
    assert p_speech > 0.6, (p_speech, p_quiet)
    assert p_speech - p_quiet > 0.4, (p_speech, p_quiet)
    if neural:
        p_noise = _seg_mean(p, f, noise, trim)
        assert p_speech - p_noise > 0.4, (p_speech, p_noise)


@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_vad_reset_is_deterministic(case, speech, _vads):
    name, options, check, *_ = case
    check()
    vad = _vads(name, options)
    audio = speech[:SR]
    vad.reset()
    a = _probs(vad, audio)
    vad.reset()
    b = _probs(vad, audio)
    np.testing.assert_allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_vad_rejects_wrong_frame_size(case, _vads):
    name, options, check, *_ = case
    check()
    vad = _vads(name, options)
    with pytest.raises(ValueError):
        vad(np.zeros(vad.frame_samples + 1, np.float32))


@pytest.mark.parametrize(
    "case", [c for c in CASES if not c[1]], ids=_ids
)  # default options of each registry entry
def test_vad_in_pipeline(case, speech, _vads):
    name, options, check, *_ = case
    check()
    from named_pipes.stt.pipeline.base import ASRUpdate, StreamingASR
    from named_pipes.stt.pipeline.engine import PipelineConfig, VoicePipeline

    class FakeASR(StreamingASR):
        def __init__(self):
            self.n = 0

        def accept(self, audio):
            self.n += len(audio)
            return []

        def flush(self):
            n, self.n = self.n, 0
            return [ASRUpdate(delta=f"{n}")]

        def reset(self):
            self.n = 0

    audio, *_ = _scene(speech)
    pipe = VoicePipeline(
        PipelineConfig(asr="fake", vad=name, vad_options=options),
        components={"asr": FakeASR()},
    )
    stats = pipe.run_file(
        audio[: -2 * SR], trailing_silence_ms=1500
    )  # drop the noise tail
    pipe.close()
    assert len(stats["turns"]) >= 1
    assert stats["per_stage_s"]["vad"] > 0


# ---------------------------------------------------------------------------
# Model-specific checks
# ---------------------------------------------------------------------------


def test_silero_onnx_matches_torch(speech):
    _need("silero_vad", "onnxruntime", "torch")
    a = _build("silero", {"backend": "onnx"})
    b = _build("silero", {"backend": "torch"})
    np.testing.assert_allclose(_probs(a, speech), _probs(b, speech), atol=1e-4)


def test_silero_mlx_v6_matches_onnx(speech):
    _need("mlx_audio", "silero_vad", "onnxruntime")
    a = _build("silero", {"backend": "onnx"})
    b = _build("silero-mlx", {"model": "silero-vad", "device": "cpu"})
    np.testing.assert_allclose(_probs(a, speech), _probs(b, speech), atol=1e-3)


def test_firered_numpy_matches_torch(speech):
    _need("kaldi_native_fbank", "kaldiio", "torch", "fireredvad")
    _hf_cached("FireRedTeam/FireRedVAD", "Stream-VAD/model.pth.tar")
    a = _build("firered", {"backend": "numpy"})
    b = _build("firered", {"backend": "torch", "torch_threads": 1})
    x = speech[: SR // 2]
    np.testing.assert_allclose(_probs(a, x), _probs(b, x), atol=1e-4)


def test_sava_sets_turn_prob(speech):
    _sava_cached()
    vad = _build("sava", {})
    assert vad.lag_frames == 3
    rng = np.random.default_rng(0)
    audio = np.concatenate(
        [speech, (rng.standard_normal(SR * 2) * 1e-4).astype(np.float32)]
    )
    vad.reset()
    assert vad.last_turn_prob is None
    turns = []
    for i in range(0, len(audio) - 640 + 1, 640):
        vad(audio[i : i + 640])
        assert 0.0 <= vad.last_turn_prob <= 1.0
        assert vad.last_turn_probs.shape == (4,)
        turns.append(vad.last_turn_prob)
    turns = np.array(turns)
    n_sp = len(speech) // 640
    # Mid-utterance the turn is open; after ~1.5 s of silence it has ended.
    assert turns[n_sp // 4 : 3 * n_sp // 4].mean() < 0.5
    assert turns[-10:].mean() > 0.5
    vad.reset()
    assert vad.last_turn_prob is None


def test_sava_lookahead_starts_at_floor(speech):
    _sava_cached()
    vad = _build("sava", {})
    vad.reset()
    la = [vad(speech[i : i + 640]) for i in range(0, 640 * 6, 640)]
    # The first three lookahead outputs would judge frames before the stream.
    assert max(la[:3]) < 1e-6
    assert vad.describe()["lag_ms"] == 120


def test_marblenet_frontend_matches_torch_stft(speech):
    torch = pytest.importorskip("torch")
    _hf_cached(
        "nvidia/Frame_VAD_Multilingual_MarbleNet_v2.0",
        "frame_vad_multilingual_marblenet_v2.0.nemo",
    )
    from named_pipes.stt.vad.marblenet import _load_arrays, _resolve_nemo

    vad = _build("marblenet", {"context_ms": 100000})
    x = speech[: SR * 2]
    vad.reset()
    _probs(vad, x)
    mel_stream = np.stack(vad._mel, axis=1)
    a = _load_arrays(_resolve_nemo(None))
    xt = torch.from_numpy(x)[None]
    y = torch.cat((xt[:, :1], xt[:, 1:] - 0.97 * xt[:, :-1]), dim=1)
    spec = torch.stft(
        y,
        n_fft=512,
        hop_length=160,
        win_length=400,
        center=True,
        window=torch.from_numpy(a["window"]),
        return_complex=True,
        pad_mode="constant",
    )
    mel = torch.log(torch.from_numpy(a["fb"]) @ spec.abs() ** 2 + 2.0**-24)[0].numpy()
    t = mel_stream.shape[1]
    np.testing.assert_allclose(mel_stream, mel[:, :t], atol=1e-3)


def test_webrtc_is_binary(speech):
    _need("webrtcvad")
    vad = _build("webrtc", {})
    p = _probs(vad, speech)
    assert set(np.unique(p)) <= {0.0, 1.0}

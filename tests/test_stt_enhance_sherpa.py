"""sherpa-onnx GTCRN / DPDFNet denoisers and VoxLock isolator.

Model tests skip unless sherpa-onnx is installed and the ONNX files are
already cached (``SherpaDenoiser(...).load()`` / ``SherpaVoxLockIsolator().load()``
download them, or set NAMED_PIPES_TEST_DOWNLOAD=1). Speech comes from macOS
``say``. Model-resolution tests are weight-free.
"""

import numpy as np
import pytest
from _stt_enhance_helpers import (
    COMPETITOR_TEXT,
    ENROLL_TEXT,
    SR,
    TARGET_TEXT,
    aligned_si_sdr,
    cached,
    say,
    si_sdr,
    stream,
    white,
    xcorr_lag,
)

from named_pipes.stt.enhance import sherpa as sh
from named_pipes.stt.enhance._download import cache_root
from named_pipes.stt.pipeline import registry
from named_pipes.stt.pipeline.audio_io import mix_at_snr

# ---------------------------------------------------------------------------
# Weight-free
# ---------------------------------------------------------------------------


def test_registry_entries_construct_without_loading():
    g = registry.build("denoiser", "gtcrn")
    d = registry.build("denoiser", "dpdfnet")
    v = registry.build("isolator", "voxlock")
    assert isinstance(g, sh.SherpaDenoiser) and g.arch == "gtcrn"
    assert isinstance(d, sh.SherpaDenoiser) and d.arch == "dpdfnet"
    assert isinstance(v, sh.SherpaVoxLockIsolator)
    # Nothing heavy happens in __init__.
    assert g._sd is None and d._sd is None and v._sd is None


def test_arch_inferred_from_file_name():
    assert sh.SherpaDenoiser(model="dpdfnet4.onnx").arch == "dpdfnet"
    assert sh.SherpaDenoiser().arch == "gtcrn"
    with pytest.raises(ValueError):
        sh.SherpaDenoiser(arch="nope")


def test_unknown_model_names_rejected(tmp_path):
    d = sh.SherpaDenoiser(
        model="dpdfnet99.onnx", arch="dpdfnet", cache_dir=str(tmp_path)
    )
    with pytest.raises(ValueError):
        d.resolve_model()
    with pytest.raises(FileNotFoundError):
        sh.SherpaDenoiser(model="/no/such/model.onnx").resolve_model()
    with pytest.raises(ValueError):
        sh.SherpaVoxLockIsolator(model="voxlock-xl").resolve_models()


def test_local_model_path_is_used_as_is(tmp_path):
    p = tmp_path / "my_gtcrn.onnx"
    p.write_bytes(b"x")
    assert sh.SherpaDenoiser(model=str(p), arch="gtcrn").resolve_model() == p
    vdir = tmp_path / "vl"
    vdir.mkdir()
    (vdir / "enroll.onnx").write_bytes(b"x")
    (vdir / "chunk_int8.onnx").write_bytes(b"x")
    e, c = sh.SherpaVoxLockIsolator(model=str(vdir)).resolve_models()
    assert e.endswith("enroll.onnx") and c.endswith("chunk_int8.onnx")


def test_aliases_map_to_release_files(tmp_path):
    for alias, real in [
        ("dpdfnet2_16khz.onnx", "dpdfnet2.onnx"),
        ("dpdfnet8", "dpdfnet8.onnx"),
    ]:
        (tmp_path / real).write_bytes(b"x")
        d = sh.SherpaDenoiser(model=alias, arch="dpdfnet", cache_dir=str(tmp_path))
        assert d.resolve_model() == tmp_path / real


def test_aligned_output_fifo():
    f = sh._AlignedOutput(4)
    f.push(np.arange(3, dtype=np.float32))
    np.testing.assert_array_equal(f.pop(5), [0, 0, 0, 0, 0])
    np.testing.assert_array_equal(f.pop(2), [1, 2])
    assert f.underruns == 0
    assert len(f.pop(3)) == 3 and f.underruns == 1


def test_enrollment_tracker_needs_three_seconds_of_speech():
    tr = sh._EnrollmentTracker()
    rng = np.random.default_rng(0)
    tr.push((1e-3 * rng.standard_normal(SR)).astype(np.float32))  # noise floor
    assert tr.clip is None and tr.voiced_samples == 0
    # Speech-like bursts: 300 ms loud / 200 ms near-silent, so the 2 s noise
    # floor stays low and 60% of frames count as speech.
    bursts = []
    for _ in range(16):
        bursts += [
            0.3 * rng.standard_normal(SR * 3 // 10),
            1e-3 * rng.standard_normal(SR // 5),
        ]
    loud = np.concatenate(bursts).astype(np.float32)  # 8 s
    tr.push(loud[: 2 * SR])
    assert tr.clip is None and tr.voiced_samples > 0
    tr.push(loud[2 * SR :])
    assert tr.clip is not None and len(tr.clip) == 3 * SR
    # 3 s of speech at 60% duty cycle, after the 1 s floor-only lead-in.
    assert 5.5 * SR <= tr.enrolled_at <= 6.5 * SR


# ---------------------------------------------------------------------------
# With weights
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def speech(tmp_path_factory):
    d = tmp_path_factory.mktemp("say")
    return {
        "target": say(TARGET_TEXT, "Samantha", d),
        "competitor": say(COMPETITOR_TEXT, "Daniel", d),
        "enroll": say(ENROLL_TEXT, "Samantha", d),
    }


def _denoiser(name, arch):
    pytest.importorskip("sherpa_onnx")
    cached(cache_root() / "sherpa-speech-enhancement" / name, "SherpaDenoiser().load()")
    d = sh.SherpaDenoiser(model=name, arch=arch)
    d.load()
    return d


@pytest.mark.parametrize(
    "name,arch,delay_ms",
    [("gtcrn_simple.onnx", "gtcrn", 32.0), ("dpdfnet2.onnx", "dpdfnet", 60.0)],
)
def test_denoiser_contract_delay_and_gain(speech, name, arch, delay_ms):
    d = _denoiser(name, arch)
    assert abs(d.delay_ms - delay_ms) < 0.5
    s = speech["target"]
    y = stream(d, s)  # random chunk sizes, same-length contract checked inside
    assert abs(xcorr_lag(y, s) - d.delay_ms * SR / 1000) <= 1
    d.reset()
    x = mix_at_snr(s, white(len(s)), 5.0)
    y = stream(d, x, sizes=1280)
    gain = aligned_si_sdr(d, y, s) - si_sdr(x, s)
    assert gain > 6.0, f"SI-SDR gain only {gain:.1f} dB"
    d.close()


def test_denoiser_suppresses_noise_only_energy(speech):
    d = _denoiser("dpdfnet2.onnx", "dpdfnet")
    x = 0.05 * white(3 * SR)
    y = stream(d, x, sizes=1280)
    assert np.sqrt(np.mean(y[SR:] ** 2)) < 0.1 * np.sqrt(np.mean(x[SR:] ** 2))
    d.close()


class _FakeASR:
    """Counts samples; returns its utterance length as the transcript."""

    @staticmethod
    def make():
        from named_pipes.stt.pipeline import ASRUpdate, StreamingASR

        class FakeASR(StreamingASR):
            def __init__(self):
                self.n = 0

            def reset(self):
                self.n = 0

            def accept(self, audio):
                self.n += len(audio)
                return []

            def flush(self):
                return [ASRUpdate(delta=f"{self.n}")]

        return FakeASR()


@pytest.mark.parametrize(
    "cfg,path",
    [
        (
            {"denoiser": "dpdfnet"},
            ("sherpa-speech-enhancement", "dpdfnet2.onnx"),
        ),
        (
            {"isolator": "voxlock"},
            ("voxlock", "sherpa-onnx-voxlock-int8", "chunk_int8.onnx"),
        ),
    ],
    ids=["dpdfnet", "voxlock"],
)
def test_voice_pipeline_integration(speech, cfg, path):
    pytest.importorskip("sherpa_onnx")
    cached(cache_root().joinpath(*path), "load() the component once")
    from named_pipes.stt.pipeline import PipelineConfig, VoicePipeline

    s = speech["target"]
    x = np.concatenate([np.zeros(SR // 2, np.float32), s, np.zeros(2 * SR, np.float32)])
    x = mix_at_snr(x, white(len(x)), 10.0)
    p = VoicePipeline(
        PipelineConfig(vad="energy", **cfg), components={"asr": _FakeASR.make()}
    )
    st = p.run_file(x)
    kind = next(iter(cfg))
    assert getattr(p, kind).delay_ms > 0
    turns = st["turns"]
    assert turns and turns[0]["reason"] == "silence"
    assert turns[0]["speech_ms"] > 0.8 * 1000 * len(s) / SR
    p.close()


@pytest.fixture(scope="module")
def voxlock():
    pytest.importorskip("sherpa_onnx")
    pytest.importorskip("soundfile")
    cached(
        cache_root() / "voxlock" / "sherpa-onnx-voxlock-int8" / "chunk_int8.onnx",
        "SherpaVoxLockIsolator().load()",
    )
    iso = sh.SherpaVoxLockIsolator()
    iso.load()
    yield iso
    iso.close()


def _db(x):
    return 20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-12)


def test_voxlock_passthrough_then_suppresses_competitor(voxlock, speech):
    voxlock.reset_speaker()
    t, c = speech["target"], speech["competitor"]
    c = c * np.sqrt(np.mean(t**2) / np.mean(c**2))
    a1, a2 = 7 * SR, 11 * SR  # target alone, then competitor alone
    x = np.concatenate([t[:a1], c[: a2 - a1]]).astype(np.float32)
    y = stream(voxlock, x, sizes=1280)
    assert voxlock.enrolled and voxlock.enrolled_at_s is not None
    assert 2.5 < voxlock.enrolled_at_s < 6.0
    d = int(voxlock.delay_ms * SR / 1000)
    e = int(voxlock.enrolled_at_s * SR)
    # Exact passthrough (delayed) until well before enrollment.
    np.testing.assert_array_equal(y[d : e - SR], x[: e - SR - d])
    seg = slice(a1 + SR // 2, a2 - SR // 2)
    ya = y[d:]
    assert _db(x[seg]) - _db(ya[seg]) > 20.0


def test_voxlock_enroll_keeps_target_suppresses_competitor(voxlock, speech):
    t, c = speech["target"], speech["competitor"]
    with pytest.raises(ValueError):
        voxlock.enroll(np.zeros(SR, np.float32))
    voxlock.enroll(speech["enroll"])
    assert voxlock.enrolled
    n = min(len(t), len(c))
    x = mix_at_snr(t[:n], c[:n], 0.0)
    y = stream(voxlock, x, sizes=1280)
    gain = aligned_si_sdr(voxlock, y, t[:n]) - si_sdr(x, t[:n])
    assert gain > 8.0, f"SI-SDR gain only {gain:.1f} dB"
    voxlock.reset()
    assert voxlock.enrolled  # reset keeps the speaker
    voxlock.reset_speaker()
    assert not voxlock.enrolled


def test_voxlock_auto_enrollment_survives_reset(voxlock, speech):
    voxlock.reset_speaker()
    stream(voxlock, speech["target"][: 6 * SR], sizes=1280)
    assert voxlock.enrolled
    voxlock.reset()
    assert voxlock.enrolled
    voxlock.reset_speaker()

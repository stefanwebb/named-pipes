"""Verifies the additive parameters on stream_transcribe."""

import inspect

import pytest

pytest.importorskip("mlx")

from named_pipes.stt.voxtral import stream as stream_module
from named_pipes.stt.voxtral.stream import stream_transcribe

# The session's logic lives in ``_StreamSession``; ``stream_transcribe`` sets
# one up and runs it. Behaviour is tested, without MLX, in
# test_stt_voxtral_stream_session.py.


def test_stream_transcribe_has_on_token_kwarg():
    sig = inspect.signature(stream_transcribe)
    assert "on_token" in sig.parameters
    assert sig.parameters["on_token"].default is None


def test_stream_transcribe_source_routes_tokens_through_on_token():
    src = inspect.getsource(stream_module)
    assert "on_token(text)" in src
    assert 'print(text, end=""' in src


def test_stream_transcribe_has_stop_event_kwarg():
    sig = inspect.signature(stream_transcribe)
    assert "stop_event" in sig.parameters
    assert sig.parameters["stop_event"].default is None


def test_stream_transcribe_source_checks_stop_event():
    src = inspect.getsource(stream_module)
    assert "stop_event" in src
    assert "is_set()" in src


def test_stream_transcribe_has_on_audio_kwarg():
    sig = inspect.signature(stream_transcribe)
    assert "on_audio" in sig.parameters
    assert sig.parameters["on_audio"].default is None


def test_stream_transcribe_passes_abs_start_to_on_speaking_started():
    src = inspect.getsource(stream_module)
    assert "on_speaking_started(abs_start)" in src


def test_stream_transcribe_maintains_wall_clock_anchor():
    src = inspect.getsource(stream_module)
    assert "inputBufferAdcTime" in src
    assert "samples_captured" in src


def test_stream_transcribe_routes_audio_through_on_audio():
    src = inspect.getsource(stream_module)
    assert "on_audio(" in src

"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Runs ``named_pipes/stt/voxtral/stream.py`` without MLX, torch, a microphone
or a model: each is replaced by a stand-in that records what it is asked to
do. The session's polling sleep delivers the next block of scripted audio, so
a run is single-threaded and repeats exactly.

``run`` returns the trace: every callback, every call into the model and the
VAD, and what was printed. Two versions of the file that produce the same
trace on the same script behave alike, which is how its restructuring into
``_StreamSession`` was checked against the single function it replaced.
"""

import contextlib
import importlib.util
import io
import sys
import threading
import types
from pathlib import Path

import numpy as np

import named_pipes

SPT = 1280  # samples per token
EOS = 2


def _fake_modules(trace):
    mx = types.ModuleType("mlx.core")
    mx.array = lambda v, dtype=None: np.array(v, dtype=dtype)
    mx.float32 = np.float32
    mx.eval = lambda *a: None
    mx.async_eval = lambda *a: None
    mx.argmax = lambda a, axis=None: np.argmax(a, axis=axis)
    mx.concatenate = lambda arrs, axis=0: np.concatenate(arrs, axis=axis)
    mx.clear_cache = lambda: trace.append(("clear_cache",))
    mx.random = types.SimpleNamespace(
        categorical=lambda logits: np.argmax(logits, axis=-1)
    )
    mlx = types.ModuleType("mlx")
    mlx.core = mx
    torch = types.ModuleType("torch")
    torch.no_grad = contextlib.nullcontext
    torch.from_numpy = lambda a: a
    mc = types.ModuleType("mistral_common.tokens.tokenizers.base")
    mc.SpecialTokenPolicy = types.SimpleNamespace(IGNORE="ignore")
    sd = types.ModuleType("sounddevice")
    return {
        "mlx": mlx,
        "mlx.core": mx,
        "torch": torch,
        "sounddevice": sd,
        "mistral_common": types.ModuleType("mistral_common"),
        "mistral_common.tokens": types.ModuleType("mistral_common.tokens"),
        "mistral_common.tokens.tokenizers": types.ModuleType(
            "mistral_common.tokens.tokenizers"
        ),
        "mistral_common.tokens.tokenizers.base": mc,
    }


class FakeModel:
    D = 3

    def __init__(self, trace, tokens):
        self.trace, self.tokens, self.n = trace, tokens, 0
        self.embed_count = 0
        self.language_model = types.SimpleNamespace(embed=self._embed, layers=[0, 0])

    def time_embedding(self, arr):
        return np.zeros(self.D, np.float32)

    def _embed(self, ids):
        ids = np.asarray(ids)
        return np.repeat(ids[..., None].astype(np.float32), self.D, axis=-1)

    def encode_step(self, mel, c1, c2, cache, ds_buf):
        frames = int(mel) + (ds_buf or 0)
        n_tok, rest = divmod(frames, 8)
        self.trace.append(("encode_step", int(mel), c1, c2, cache, ds_buf, n_tok))
        embeds = None
        if n_tok:
            embeds = np.arange(
                self.embed_count, self.embed_count + n_tok, dtype=np.float32
            )[:, None].repeat(self.D, 1)
            self.embed_count += n_tok
        return embeds, (c1 or 0) + 1, (c2 or 0) + 1, (cache or 0) + 1, rest

    def decode(self, embed, t_cond, mask=None, cache=None):
        tok = self.tokens[self.n % len(self.tokens)]
        self.n += 1
        self.trace.append(
            (
                "decode",
                np.asarray(embed).shape,
                float(np.asarray(embed).sum()),
                mask,
                None if cache is None else len(cache),
                tok,
            )
        )
        logits = np.zeros((1, np.asarray(embed).shape[1], 16), np.float32)
        logits[0, -1, tok] = 1.0
        return logits


STREAM = Path(named_pipes.__file__).parent / "stt" / "voxtral" / "stream.py"


def run(
    blocks,
    *,
    path=STREAM,
    tokens,
    temperature=0.0,
    vad_onset=2,
    vad_offset=32,
    notify_on_eos=False,
    use_on_token=True,
    tail_idle=40,
    verbose=False,
):
    trace = []
    fakes = _fake_modules(trace)
    saved = {k: sys.modules.get(k) for k in fakes}
    sys.modules.update(fakes)
    pkg = types.ModuleType("fakevox")
    pkg.__path__ = []
    pkg._build_prompt_tokens = lambda sp: ([1, 3, 4, 5], 6)
    pkg.load_model = lambda model_path: (_ for _ in ()).throw(
        AssertionError("model is cached")
    )
    audio_mod = types.ModuleType("fakevox.audio")
    audio_mod.SAMPLES_PER_TOKEN = SPT

    def log_mel(chunk, tail):
        trace.append(("mel", len(chunk), tail, round(float(np.abs(chunk).sum()), 3)))
        return len(chunk) // 160, (tail or 0) + 1

    audio_mod.log_mel_spectrogram_step = log_mel
    cache_mod = types.ModuleType("fakevox.cache")

    class RotatingKVCache:
        def __init__(self, size):
            self.keys = self.values = size

    cache_mod.RotatingKVCache = RotatingKVCache
    sys.modules.update(
        {"fakevox": pkg, "fakevox.audio": audio_mod, "fakevox.cache": cache_mod}
    )
    try:
        spec = importlib.util.spec_from_file_location("fakevox.stream", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["fakevox.stream"] = mod
        spec.loader.exec_module(mod)

        stop = threading.Event()
        state = {"cb": None, "i": 0, "idle": 0}

        class InputStream:
            def __init__(self, **kw):
                state["cb"] = kw["callback"]
                trace.append(
                    ("stream", kw["samplerate"], kw["blocksize"], kw["device"])
                )

            def start(self):
                trace.append(("stream.start",))

            def stop(self):
                trace.append(("stream.stop",))

            def close(self):
                trace.append(("stream.close",))

        fakes["sounddevice"].InputStream = InputStream
        mod.sd = fakes["sounddevice"]
        info = types.SimpleNamespace(currentTime=10.0, inputBufferAdcTime=9.5)

        def sleep(_):
            if state["i"] < len(blocks):
                for block in blocks[state["i"]]:
                    state["cb"](block.reshape(-1, 1), len(block), info, None)
                state["i"] += 1
            else:
                state["idle"] += 1
                if state["idle"] >= tail_idle:
                    stop.set()

        mod.time = types.SimpleNamespace(
            sleep=sleep, time=lambda: 1000.0, monotonic=lambda: 0.0
        )

        class VAD:
            def __call__(self, chunk, rate):
                return types.SimpleNamespace(
                    item=lambda: 1.0 if float(np.abs(chunk).mean()) > 0.1 else 0.0
                )

            def reset_states(self):
                trace.append(("vad.reset",))

        sp = types.SimpleNamespace(
            eos_id=EOS, decode=lambda ids, special_token_policy=None: f"<{ids[0]}>"
        )
        model = FakeModel(trace, tokens)
        cache = {"model": model, "sp": sp, "config": {}, "vad_model": VAD()}
        kwargs = {
            "temperature": temperature,
            "vad_onset": vad_onset,
            "vad_offset": vad_offset,
            "notify_on_eos": notify_on_eos,
            "on_speaking_started": lambda abs_start: trace.append(
                ("started", round(abs_start, 4))
            ),
            "on_speaking_finished": lambda: trace.append(("finished",)),
            "on_ready": lambda: trace.append(("ready",)),
            "on_audio": lambda a: trace.append(
                ("audio", len(a), round(float(np.abs(a).sum()), 3))
            ),
            "stop_event": stop,
            "device": 3,
            "verbose": verbose,
            "model_cache": cache,
        }
        if use_on_token:
            kwargs["on_token"] = lambda t: trace.append(("token", t))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            mod.stream_transcribe(**kwargs)
        trace.append(("stdout", out.getvalue()))
        return trace
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        for k in ("fakevox", "fakevox.audio", "fakevox.cache", "fakevox.stream"):
            sys.modules.pop(k, None)


def script(pattern, per_tick=1, seed=0):
    """pattern: list of (kind, n_blocks); kind 's' speech, '.' silence. Returns ticks of blocks."""
    rng = np.random.default_rng(seed)
    blocks = []
    for kind, n in pattern:
        for _ in range(n):
            amp = 0.5 if kind == "s" else 0.0
            blocks.append(
                (
                    rng.standard_normal(SPT) * 0
                    + amp * np.sign(rng.standard_normal(SPT))
                ).astype(np.float32)
                + rng.standard_normal(SPT).astype(np.float32) * 0.001
            )
    return [blocks[i : i + per_tick] for i in range(0, len(blocks), per_tick)]

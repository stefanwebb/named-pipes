"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Kyutai STT (delayed-streams modeling) inference core on MLX, plus a stdin/stdout
worker loop so it can run under a separate Python environment.

This file must stay importable without ``named_pipes``: the worker is launched
as a plain script (``python -I kyutai_worker.py``) with an interpreter whose venv
has only ``moshi-mlx`` and its pins (``huggingface-hub<0.29``, ``mlx<0.27``,
``numpy<2.3``), which conflict with the main environment. See
``named_pipes.stt.asr.kyutai`` for the user-facing class and setup notes.

Model: Kyutai STT 1B (``kyutai/stt-1b-en_fr-mlx``, EN+FR, 0.5 s text delay) or
2.6B (``kyutai/stt-2.6b-en-mlx``, EN, 2.5 s delay, needs 1 s of silence
prefix), CC-BY-4.0. A decoder-only transformer consumes 12.5 Hz Mimi audio
tokens (24 kHz, 80 ms frames) and emits one text token per frame, delayed by
``audio_delay_seconds``. The 1B checkpoint also carries four "extra heads"
that predict end of speech (semantic VAD); the MLX repo omits them, so they
are fetched (~100 KB, HTTP range request) from the matching
``kyutai/stt-1b-en_fr-candle`` checkpoint (same signature) on first use.

Wire protocol (worker mode)
---------------------------
stdin, binary frames: 1 command byte + little-endian uint32 payload length +
payload. ``A`` = float32 mono PCM at 24 kHz, ``R`` = reset, ``F`` = flush,
``Q`` = quit.

stdout, JSON lines: ``{"ev": "ready", ...}`` once loaded (or ``"error"``);
``{"ev": "text", "s": " word", "t0": 1.04, "t1": 1.12}`` (raw token span in
seconds from the first sample after reset: the step's 80 ms frame minus the
text delay, uncalibrated); ``{"ev": "eou", "p": 0.83}``;
``{"ev": "ack", "n": <samples>}`` after every ``A``; ``{"ev": "flushed"}``
after ``F``; ``{"ev": "reset"}`` after ``R``.
"""

from __future__ import annotations

import json
import math
import os
import struct
import sys
import time

import numpy as np

SR = 24000
FRAME = 1920  # 80 ms at 24 kHz, one model step
_EXTRA_HEADS_SOURCE = {
    # MLX repo -> PyTorch/candle repo with the same weights plus VAD heads.
    "kyutai/stt-1b-en_fr-mlx": "kyutai/stt-1b-en_fr-candle",
}


def _log(msg: str) -> None:
    print(f"[kyutai] {msg}", file=sys.stderr, flush=True)


def _cache_dir() -> str:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache"
    )
    d = os.path.join(base, "named_pipes", "kyutai")
    os.makedirs(d, exist_ok=True)
    return d


def fetch_extra_heads(candle_repo: str) -> dict[str, np.ndarray]:
    """Download only the ``extra_heads.*`` tensors of a safetensors checkpoint
    with HTTP range requests, cached as a small ``.npz``."""
    import urllib.request

    cache = os.path.join(
        _cache_dir(), candle_repo.replace("/", "--") + "-extra_heads.npz"
    )
    if os.path.exists(cache):
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    url = f"https://huggingface.co/{candle_repo}/resolve/main/model.safetensors"
    headers = {"User-Agent": "named-pipes-kyutai/1"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    def get_range(a: int, b: int) -> bytes:
        req = urllib.request.Request(
            url, headers={**headers, "Range": f"bytes={a}-{b}"}
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        if len(data) != b - a + 1:
            raise OSError(
                f"range request returned {len(data)} bytes, wanted {b - a + 1}"
            )
        return data

    (n,) = struct.unpack("<Q", get_range(0, 7))
    header = json.loads(get_range(8, 8 + n - 1))
    names = sorted(k for k in header if k.startswith("extra_heads."))
    if not names:
        raise KeyError(f"{candle_repo} has no extra_heads")
    lo = min(header[k]["data_offsets"][0] for k in names)
    hi = max(header[k]["data_offsets"][1] for k in names)
    blob = get_range(8 + n + lo, 8 + n + hi - 1)
    out = {}
    for k in names:
        meta = header[k]
        if meta["dtype"] != "BF16":
            raise TypeError(f"unexpected dtype {meta['dtype']}")
        a, b = meta["data_offsets"]
        raw = np.frombuffer(blob[a - lo : b - lo], dtype=np.uint16)
        # bf16 -> f32: the bf16 bits are the high half of an f32.
        out[k] = (raw.astype(np.uint32) << 16).view(np.float32).reshape(meta["shape"])
    np.savez(cache, **out)
    return out


class KyutaiEngine:
    """Single-threaded streaming Kyutai STT. Call everything from one thread."""

    def __init__(
        self,
        repo: str = "kyutai/stt-1b-en_fr-mlx",
        vad: bool = True,
        vad_head: int = 2,
        eou_threshold: float = 0.5,
        max_steps: int = 4096,
        flush_margin_s: float = 0.16,
        silence_credit: bool = True,
        silence_rms: float = 0.003,
        mimi: str = "mlx",
    ):
        self.repo = repo
        self.want_vad = vad
        self.vad_head = vad_head
        self.eou_threshold = eou_threshold
        self.max_steps = max_steps
        self.flush_margin_s = flush_margin_s
        self.silence_credit = silence_credit
        self.silence_rms = silence_rms
        self.mimi_kind = mimi
        self.has_vad = False
        self.delay_s = 0.5
        self.prefix_s = 0.0
        self._clean = False

    # ------------------------------------------------------------------
    def load(self) -> dict:
        import mlx.core as mx
        import sentencepiece
        from huggingface_hub import hf_hub_download
        from mlx import nn
        from moshi_mlx import models, utils

        self._mx = mx
        self._models = models
        self._utils = utils
        repo = self.repo
        is_candle = repo.endswith("-candle")
        with open(hf_hub_download(repo, "config.json")) as f:
            cfg = json.load(f)
        heads = None
        if self.want_vad and not cfg.get("extra_heads_num_heads") and not is_candle:
            src = _EXTRA_HEADS_SOURCE.get(repo)
            if src:
                try:
                    heads = fetch_extra_heads(src)
                    cfg["extra_heads_num_heads"] = len(heads)
                    cfg["extra_heads_dim"] = int(next(iter(heads.values())).shape[0])
                except Exception as exc:
                    _log(f"VAD heads unavailable ({exc!r}); continuing without eou")
                    heads = None
        stt = cfg.get("stt_config", {})
        self.delay_s = float(stt.get("audio_delay_seconds", 0.5))
        self.prefix_s = float(stt.get("audio_silence_prefix_seconds", 0.0))
        weights = hf_hub_download(repo, cfg.get("moshi_name", "model.safetensors"))
        mimi_weights = hf_hub_download(repo, cfg["mimi_name"])
        tok_path = hf_hub_download(repo, cfg["tokenizer_name"])

        lm_config = models.LmConfig.from_config_dict(cfg)
        model = models.Lm(lm_config)
        model.set_dtype(mx.bfloat16)
        if weights.endswith(".q4.safetensors"):
            nn.quantize(model, bits=4, group_size=32)
        elif weights.endswith(".q8.safetensors"):
            nn.quantize(model, bits=8, group_size=64)
        if is_candle:
            model.load_pytorch_weights(weights, lm_config, strict=True)
        else:
            model.load_weights(weights, strict=heads is None)
            if heads is not None:
                model.load_weights(
                    [(k, mx.array(v).astype(mx.bfloat16)) for k, v in heads.items()],
                    strict=False,
                )
        self.has_vad = self.want_vad and len(model.extra_heads) > self.vad_head
        self.model = model
        self.lm_config = lm_config
        self.other_codebooks = lm_config.other_codebooks
        n_cb = max(lm_config.generated_codebooks, lm_config.other_codebooks)
        if self.mimi_kind == "mlx":
            mimi = models.mimi.Mimi(models.mimi_202407(n_cb))
            mimi.load_pytorch_weights(str(mimi_weights), strict=True)
            self.mimi = mimi
        else:
            import rustymimi

            self.mimi = rustymimi.Tokenizer(mimi_weights, num_codebooks=n_cb)
        self.tok = sentencepiece.SentencePieceProcessor(tok_path)
        model.warmup()
        self._clean = False
        self.reset()
        # Warm the step path (first Metal kernels compile here).
        self.feed(np.zeros(FRAME * 4, np.float32))
        self._clean = False
        self.reset()
        return {
            "repo": repo,
            "delay_s": self.delay_s,
            "prefix_s": self.prefix_s,
            "vad": self.has_vad,
            "mimi": self.mimi_kind,
        }

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Fresh utterance. Idempotent: a second call with no audio in between is free."""
        if self._clean:
            return
        for c in self.model.transformer_cache:
            c.reset()
        for c in getattr(self.model, "depformer_cache", []):
            c.reset()
        if self.mimi_kind == "mlx":
            self.mimi.reset_all()
        else:
            self.mimi.reset()
        self.gen = self._models.LmGen(
            model=self.model,
            max_steps=self.max_steps,
            text_sampler=self._utils.Sampler(top_k=25, temp=0),
            audio_sampler=self._utils.Sampler(top_k=250, temp=0.8),
            check=False,
        )
        self._buf = np.zeros(0, np.float32)
        self._quiet = 0  # consecutive trailing quiet frames
        self._started = False  # emitted any text this utterance
        self._eou_armed = False
        self.steps = 0
        self._n_prefix = 0  # silence-prefix steps (not on the utterance clock)
        if self.prefix_s > 0:
            n = int(round(self.prefix_s * SR / FRAME))
            for _ in range(n):
                self._step(np.zeros(FRAME, np.float32), emit=False)
            self._n_prefix = self.steps
        self._clean = True

    def _step(self, block: np.ndarray, emit: bool = True) -> list[dict]:
        mx = self._mx
        if self.steps >= self.max_steps - 1:
            return []  # utterance too long for the generation buffer
        x = block.reshape(1, 1, FRAME)
        if self.mimi_kind == "mlx":
            codes = self.mimi.encode_step(mx.array(x))
            other = codes.transpose(0, 2, 1)[:, :, : self.other_codebooks]
        else:
            codes = self.mimi.encode_step(x)
            other = mx.array(codes).transpose(0, 2, 1)[:, :, : self.other_codebooks]
        pr = None
        if self.has_vad:
            text, heads = self.gen.step_with_extra_heads(other[0])
            pr = heads[self.vad_head][0, 0, 0].item()
        else:
            text = self.gen.step(other[0])
        tok = text[0].item()
        self.steps += 1
        if not emit:
            return []
        out: list[dict] = []
        # Hysteresis: the head hovers around the threshold for a few frames
        # after speech stops, so "speech ongoing" needs pr well below it.
        speaking = pr is None or pr < 0.5 * self.eou_threshold
        ended = pr is not None and pr > self.eou_threshold
        if tok not in (0, 3):
            piece = self.tok.id_to_piece(tok).replace("▁", " ")
            if not self._started:
                piece = piece.lstrip()
            if piece:
                self._started = True
                # Arm end-of-speech only on text decoded while the VAD head
                # says speech is ongoing; delayed text for words already
                # finished (pr high) must not re-arm it.
                if speaking:
                    self._eou_armed = True
                # This step consumed frame k; its text belongs delay_s earlier.
                t0 = (self.steps - 1 - self._n_prefix) * FRAME / SR - self.delay_s
                out.append(
                    {
                        "ev": "text",
                        "s": piece,
                        "t0": round(t0, 4),
                        "t1": round(t0 + FRAME / SR, 4),
                    }
                )
        if ended and self._eou_armed:
            self._eou_armed = False
            out.append({"ev": "eou", "p": round(pr, 4)})
        return out

    def feed(self, pcm24: np.ndarray) -> list[dict]:
        self._clean = False
        self._buf = np.concatenate(
            [self._buf, np.asarray(pcm24, np.float32).reshape(-1)]
        )
        out: list[dict] = []
        n = len(self._buf) // FRAME
        for i in range(n):
            blk = self._buf[i * FRAME : (i + 1) * FRAME]
            rms = float(np.sqrt(np.mean(blk * blk)))
            self._quiet = self._quiet + 1 if rms < self.silence_rms else 0
            out.extend(self._step(blk))
        self._buf = self._buf[n * FRAME :]
        return out

    def flush(self) -> list[dict]:
        """Drain the delayed text stream with silence; returns the tail text."""
        out: list[dict] = []
        if len(self._buf):
            pad = np.zeros(FRAME - len(self._buf), np.float32)
            out.extend(self.feed(pad))
        need = int(math.ceil((self.delay_s + self.flush_margin_s) * SR / FRAME))
        if self.silence_credit:
            need = max(0, need - self._quiet)
        zeros = np.zeros(FRAME, np.float32)
        for _ in range(need):
            out.extend(self._step(zeros))
        return [e for e in out if e["ev"] == "text"]


# ----------------------------------------------------------------------
# Worker loop
# ----------------------------------------------------------------------


def _read_exact(f, n: int) -> bytes | None:
    buf = b""
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    p.add_argument("--repo", default="kyutai/stt-1b-en_fr-mlx")
    p.add_argument("--no-vad", action="store_true")
    p.add_argument("--vad-head", type=int, default=2)
    p.add_argument("--eou-threshold", type=float, default=0.5)
    p.add_argument("--flush-margin-s", type=float, default=0.16)
    p.add_argument("--no-silence-credit", action="store_true")
    p.add_argument("--mimi", choices=("rust", "mlx"), default="mlx")
    p.add_argument("--max-steps", type=int, default=4096)
    args = p.parse_args(argv)

    # Keep stdout for the protocol; library prints go to stderr.
    out = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    sys.stdout = sys.stderr
    inp = sys.stdin.buffer

    def send(obj: dict) -> None:
        out.write(json.dumps(obj) + "\n")

    eng = KyutaiEngine(
        repo=args.repo,
        vad=not args.no_vad,
        vad_head=args.vad_head,
        eou_threshold=args.eou_threshold,
        max_steps=args.max_steps,
        flush_margin_s=args.flush_margin_s,
        silence_credit=not args.no_silence_credit,
        mimi=args.mimi,
    )
    try:
        t = time.perf_counter()
        info = eng.load()
        info["load_s"] = round(time.perf_counter() - t, 2)
        send({"ev": "ready", **info})
    except Exception as exc:
        send({"ev": "error", "msg": repr(exc)})
        return 1

    while True:
        hdr = _read_exact(inp, 5)
        if hdr is None:
            return 0
        cmd = hdr[:1]
        (n,) = struct.unpack("<I", hdr[1:])
        payload = _read_exact(inp, n) if n else b""
        if payload is None:
            return 0
        try:
            if cmd == b"A":
                pcm = np.frombuffer(payload, dtype=np.float32)
                for e in eng.feed(pcm):
                    send(e)
                send({"ev": "ack", "n": int(pcm.size)})
            elif cmd == b"R":
                eng.reset()
                send({"ev": "reset"})
            elif cmd == b"F":
                for e in eng.flush():
                    send(e)
                send({"ev": "flushed"})
            elif cmd == b"Q":
                return 0
        except Exception as exc:
            send({"ev": "error", "msg": repr(exc)})
            # Still complete the exchange so the parent never waits on a timeout.
            if cmd == b"A":
                send({"ev": "ack", "n": 0})
            elif cmd == b"F":
                send({"ev": "flushed"})


if __name__ == "__main__":
    sys.exit(main())

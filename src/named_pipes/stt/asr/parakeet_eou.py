"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

NVIDIA Parakeet Realtime EOU 120M as a pipeline ``StreamingASR`` on MLX.

Model: ``nvidia/parakeet_realtime_eou_120m-v1`` (NVIDIA Open Model License;
English; https://huggingface.co/nvidia/parakeet_realtime_eou_120m-v1). A
120M-parameter cache-aware streaming FastConformer-RNNT (17 layers, d=512,
causal 8x dw-striding subsampling, ``chunked_limited`` attention with context
``[70, 1]``, 1-layer LSTM predictor). It emits lower-case text without
punctuation plus two control tokens: ``<EOU>`` (end of utterance) and
``<EOB>`` (end of backchannel). Both are removed from the text; either sets
``ASRUpdate.eou`` so ``turn="asr-eou"`` can close the turn immediately.

Route. NVIDIA only publishes a ``.nemo``; the research notes list Swift-only
Mac routes (FluidAudio, speech-swift). The architecture is, however, exactly
what mlx-audio's ``nemotron_asr`` package implements for Nemotron Speech
Streaming (cache-aware FastConformer-RNNT), minus the language prompt. On
first ``load()`` this module converts the ``.nemo`` with mlx-audio's own
converter helpers plus a small config shim (the EOU config stores
``att_context_size`` as a flat ``[70, 1]`` and has no prompt, which the stock
converter would fill with an uninitialised 128-way prompt kernel) and caches
the result under ``~/.cache/named_pipes/mlx/`` (override with ``cache_dir``
or ``NAMED_PIPES_CACHE``). Loading is ``strict``, so a mismatch fails loudly.
Conversion needs ``torch`` and ``pyyaml`` once; afterwards only mlx-audio.
Streaming then goes through mlx-audio's ``NemotronStreamingSession`` via
:class:`~named_pipes.stt.asr.mlx_audio.MLXAudioStreamingASR`.

Latency: one native encoder chunk is ``right + 1 = 2`` frames = 160 ms
(80 ms chunk + 80 ms lookahead); that is the only trained context, so
``transcription_delay_ms`` is fixed at 160. ``<EOU>`` typically arrives
0.5-1 s after the last word (the model decides acoustically and from
context, not from a fixed silence timer). After an ``<EOU>`` the RNNT
predictor state is reset (``reset_after_eou``) so later speech decodes as a
fresh utterance, as the model saw in training.

Token timings come from the shared Nemotron-session frame tap in
:mod:`named_pipes.stt.asr.mlx_audio` (80 ms encoder frames), with control
tokens dropped before the text is cleaned. ``timing_offset_ms`` defaults to
-370 ms: raw frame times were +373 ms late on average (word starts) on the
``say`` word-concatenation benchmark described in
:mod:`named_pipes.stt.asr.mlx_audio`; after it, start MAE 148 ms (20% within
50 ms, 40% within 100 ms) and end MAE 271 ms.

Caveats: English only; no punctuation or casing (``drop_pnc`` training);
digits come out as words with odd joins (``sixthirty``). Compared with
silence endpointing, a missed ``<EOU>`` falls back to the pipeline's
``max_silence_ms``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from named_pipes import models
from named_pipes.stt.asr.mlx_audio import MLXAudioStreamingASR

DEFAULT_MODEL = "nvidia/parakeet_realtime_eou_120m-v1"
#: Calibrated ``timing_offset_ms`` (module docstring).
DEFAULT_TIMING_OFFSET_MS = -370.0
_CONTROL = ("<EOU>", "<EOB>")


def _cache_root(cache_dir: str | None) -> Path:
    if cache_dir:
        return Path(cache_dir).expanduser()
    env = os.environ.get("NAMED_PIPES_CACHE")
    return (
        Path(env) if env else Path.home() / ".cache" / "named_pipes"
    ).expanduser() / "mlx"


def convert_nemo(
    nemo_file: str | Path, out_dir: str | Path, dtype: str = "bfloat16"
) -> Path:
    """Convert a Parakeet Realtime EOU ``.nemo`` to an mlx-audio ``nemotron_asr`` dir."""
    import shutil
    import tarfile
    import tempfile

    import mlx.core as mx
    import torch
    import yaml
    from mlx_audio.stt.models.nemotron_asr import convert as nconv

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with tarfile.open(nemo_file, "r:*") as tar:
            tar.extractall(tmp, filter="data")
        cfg_path = next(tmp.glob("*model_config.yaml"))
        nemo_cfg = yaml.safe_load(cfg_path.read_text())

        # --- config shim -------------------------------------------------
        enc = nemo_cfg["encoder"]
        acs = enc.get("att_context_size") or [70, 1]
        if isinstance(acs[0], int):  # flat [left, right] -> [[left, right]]
            enc["att_context_size"] = [list(acs)]
        if enc.get("att_context_style", "chunked_limited") != "chunked_limited":
            raise ValueError("expected a cache-aware chunked_limited encoder")
        config = nconv._build_config(nemo_cfg)
        config["prompt"] = {
            "num_prompts": 0,
            "prompt_hidden": 0,
            "prompt_dictionary": {},
        }
        config["default_att_context_size"] = list(enc["att_context_size"][0])
        config["default_language"] = "en"

        for spm in tmp.glob("*tokenizer.model"):
            shutil.copy(spm, out / "tokenizer.model")
        for vocab in tmp.glob("*vocab.txt"):
            shutil.copy(vocab, out / "vocab.txt")
        ckpt = next(tmp.glob("*model_weights.ckpt"))
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if "state_dict" in state and not hasattr(next(iter(state.values())), "shape"):
            state = state["state_dict"]
        weights = nconv._convert_weights(state, getattr(mx, dtype))
    if any(k.startswith("prompt_kernel") for k in weights):
        raise ValueError("unexpected prompt weights in an EOU checkpoint")
    mx.save_safetensors(str(out / "model.safetensors"), weights)
    # Write config last: its presence marks a complete conversion.
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=1))
    return out


class ParakeetEOUASR(MLXAudioStreamingASR):
    """Options: ``dtype`` (``"bfloat16"`` default, or ``"float32"``/``"float16"``)
    for the converted weights, ``cache_dir``, ``reset_after_eou`` (default
    True), plus the :class:`MLXAudioStreamingASR` driving options."""

    emits_eou = True
    strict_load = True

    def __init__(
        self,
        model: str | None = None,
        dtype: str = "bfloat16",
        cache_dir: str | None = None,
        reset_after_eou: bool = True,
        **options,
    ):
        options.pop("language", None)  # English-only, no prompt
        options.pop("transcription_delay_ms", None)  # fixed 160 ms context
        super().__init__(model or DEFAULT_MODEL, **options)
        # Dtype of the converted weights. Kept out of the base class's
        # ``dtype`` (a post-load cast) since conversion already applies it.
        self.weights_dtype = dtype
        self.cache_dir = cache_dir
        self.reset_after_eou = reset_after_eou
        self.latency_ms = 160
        self.mlx_path: str | None = None

    def load(self) -> None:
        if self._m is not None:
            return
        super().load()
        self.emits_eou = True
        if self.latency_ms is None:
            self.latency_ms = 160

    def describe(self) -> dict:
        d = super().describe()
        d.update(mlx_path=self.mlx_path, dtype=self.weights_dtype)
        return d

    # ------------------------------------------------------------------

    def _load_source(self) -> str:
        """Local MLX dir: as given, pre-converted on HF, or converted from .nemo."""
        src = Path(self.model).expanduser()
        if src.is_dir() and (src / "config.json").exists():
            self.mlx_path = str(src)
            return self.mlx_path
        if src.suffix == ".nemo" and src.exists():
            nemo, name = src, src.stem
        else:
            from huggingface_hub import HfApi, hf_hub_download

            pin = models.pin(self.model)  # the registry's revision, if listed
            files = HfApi().list_repo_files(self.model, **pin)
            if "config.json" in files and "model.safetensors" in files:
                self.mlx_path = self.model  # already an mlx-audio conversion
                return self.mlx_path
            nemos = [f for f in files if f.endswith(".nemo")]
            if not nemos:
                raise FileNotFoundError(f"{self.model}: no .nemo or MLX weights found")
            nemo, name = None, self.model.replace("/", "--")
        out = _cache_root(self.cache_dir) / f"{name}-{self.weights_dtype}"
        if not (out / "config.json").exists():
            if nemo is None:
                nemo = hf_hub_download(self.model, nemos[0], **models.pin(self.model))
            convert_nemo(nemo, out, self.weights_dtype)
        self.mlx_path = str(out)
        return self.mlx_path

    def _load_kwargs(self) -> dict:
        # mlx-audio guesses the family from path components when the config's
        # model_type is not in its remapping table, and "parakeet" in the repo
        # name would select the wrong class; pin the nemotron_asr package.
        return {"model_name_parts": ["nemotron_asr"]}

    def _new_session(self):
        # strict loading happens in load(); sessions use the fixed 160 ms context.
        return self._m.create_streaming_session()

    def _default_timing_offset_ms(self) -> float:
        return DEFAULT_TIMING_OFFSET_MS

    def _filter_deltas(self, deltas: list[str], session) -> tuple[list[str], bool]:
        toks, eou = self._filter_tokens([(d, 0.0, 0.0) for d in deltas], session)
        return [t[0] for t in toks], eou

    def _filter_tokens(
        self, tokens: list[tuple[str, float, float]], session
    ) -> tuple[list[tuple[str, float, float]], bool]:
        eou = False
        out: list[tuple[str, float, float]] = []
        for d, t0, t1 in tokens:
            if any(tok in d for tok in _CONTROL):
                eou = True
                for tok in _CONTROL:
                    d = d.replace(tok, "")
            if d.strip() or (d and out):
                out.append((d, t0, t1))
        if eou and self.reset_after_eou:
            self._reset_predictor(session)
        return out, eou

    @staticmethod
    def _reset_predictor(s) -> None:
        """Restart the RNNT prediction network as at an utterance start."""
        try:
            s._last_token = s.model.blank_id
            s._hidden = None
            s._prediction = None
        except AttributeError:
            pass

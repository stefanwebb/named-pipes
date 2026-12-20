"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Chat backends — the three ways the chat server runs a language model.

Each backend loads one model and turns a list of chat messages into text,
whole (:meth:`ChatBackend.generate`) or as it is produced
(:meth:`ChatBackend.stream`). The framework is imported in :meth:`load`, so
this module can be imported where only one of them is installed.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Iterator
from enum import Enum
from typing import TYPE_CHECKING, Any, cast

from named_pipes import models

if TYPE_CHECKING:
    from transformers import BatchEncoding


class Backend(Enum):
    TRANSFORMERS = "transformers"
    VLLM = "vllm"
    MLX_LM = "mlx_lm"


class ChatBackend(ABC):
    """One loaded language model.

    ``options`` are the backend's own generation settings
    (``ChatConfig.backend_kwargs``); ``template_kwargs`` go to the tokenizer's
    chat template. Not thread-safe: the server calls it from one thread.
    """

    def __init__(self, model: str, options: dict, template_kwargs: dict):
        self.model = model
        self.options = dict(options)
        self.template_kwargs = dict(template_kwargs)

    @abstractmethod
    def load(self) -> None:
        """Import the framework and load the weights."""

    @abstractmethod
    def generate(self, messages: list[dict]) -> str:
        """The whole reply to *messages*."""

    def stream(self, messages: list[dict]) -> Iterator[str]:
        """The reply to *messages*, in pieces as they are generated.

        A backend that cannot stream yields the whole reply at once.
        """
        yield self.generate(messages)


class VLLMBackend(ChatBackend):
    """vLLM. ``options`` are forwarded to ``SamplingParams``
    (e.g. ``temperature=0.7``, ``max_tokens=512``).

    vLLM's synchronous ``LLM`` class does not expose token-level streaming,
    so :meth:`stream` yields the full reply as a single chunk.
    """

    def load(self) -> None:
        from vllm import LLM, SamplingParams

        self._llm = LLM(model=self.model, **models.pin(self.model))
        self._sampling_params = SamplingParams(**self.options)

    def generate(self, messages: list[dict]) -> str:
        extra = {}
        if self.template_kwargs:
            extra["chat_template_kwargs"] = self.template_kwargs
        outputs = self._llm.chat(messages, self._sampling_params, **extra)
        return outputs[0].outputs[0].text


class MLXLMBackend(ChatBackend):
    """MLX-LM (Apple Silicon). ``options`` are forwarded to ``generate``.

    Hugging Face spellings are accepted: ``max_new_tokens`` is read as
    ``max_tokens`` and ``do_sample`` is dropped.
    """

    def load(self) -> None:
        import mlx_lm

        self._mlx_lm = mlx_lm
        # load() returns a third item, the config, only with return_config=True.
        # A model the registry lists is always the revision it pins; any
        # other is loaded as it always was.
        revision = models.revision_of(self.model)
        if revision is None:
            loaded = mlx_lm.load(self.model)
        else:
            loaded = mlx_lm.load(self.model, revision=revision)
        self._model, self._tokenizer = loaded[0], loaded[1]
        options = self.options
        if "max_new_tokens" in options:
            options.setdefault("max_tokens", options.pop("max_new_tokens"))
        options.pop("do_sample", None)

    def _prompt(self, messages: list[dict]) -> str:
        return self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **self.template_kwargs,
        )

    def generate(self, messages: list[dict]) -> str:
        return self._mlx_lm.generate(
            self._model,
            self._tokenizer,
            prompt=self._prompt(messages),
            **self.options,
        )

    def stream(self, messages: list[dict]) -> Iterator[str]:
        for response in self._mlx_lm.stream_generate(
            self._model,
            self._tokenizer,
            prompt=self._prompt(messages),
            **self.options,
        ):
            if response.text:
                yield response.text


class TransformersBackend(ChatBackend):
    """Hugging Face Transformers. ``options`` are forwarded to ``model.generate``
    (e.g. ``max_new_tokens=256``, ``do_sample=True``).

    ``max_tokens``, the spelling the other backends and the default config
    use, is read as ``max_new_tokens``: ``generate`` rejects the former.
    """

    #: Seconds to wait for the next piece of text before giving up on a
    #: generation thread that has died without closing the stream.
    STREAM_TIMEOUT_S = 600.0

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if torch.backends.mps.is_available():
            self._device = "mps"
        elif torch.cuda.is_available():
            self._device = "cuda"
        else:
            self._device = "cpu"
        pin = models.pin(self.model)  # the registry's revision, if it lists the model
        self._tokenizer = AutoTokenizer.from_pretrained(self.model, **pin)
        # Any: transformers types PreTrainedModel.to through functools.wraps,
        # which loses the bound self, so a correct call fails type checking.
        model: Any = AutoModelForCausalLM.from_pretrained(self.model, **pin)
        self._model = model.to(self._device)
        options = self.options
        if "max_tokens" in options:
            options.setdefault("max_new_tokens", options.pop("max_tokens"))

    def _encode(self, messages: list[dict]) -> BatchEncoding:
        # With tokenize=True and return_dict=True the template is a BatchEncoding.
        encoded = cast(
            "BatchEncoding",
            self._tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
                **self.template_kwargs,
            ),
        )
        return encoded.to(self._device)

    def generate(self, messages: list[dict]) -> str:
        encoded = self._encode(messages)
        prompt_len = encoded["input_ids"].shape[-1]
        output_ids = self._model.generate(**encoded, **self.options)
        # One sequence of ids decodes to one string.
        return cast(
            str,
            self._tokenizer.decode(
                output_ids[0][prompt_len:], skip_special_tokens=True
            ),
        )

    def stream(self, messages: list[dict]) -> Iterator[str]:
        from transformers import TextIteratorStreamer

        streamer = TextIteratorStreamer(
            self._tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            timeout=self.STREAM_TIMEOUT_S,
        )
        failure: list[BaseException] = []

        def run():
            try:
                self._model.generate(
                    **self._encode(messages), **self.options, streamer=streamer
                )
            except BaseException as exc:
                failure.append(exc)
                streamer.end()  # or the loop below waits for text that never comes

        thread = threading.Thread(target=run, daemon=True, name="chat-generate")
        thread.start()
        for chunk in streamer:
            if chunk:
                yield chunk
        thread.join()
        if failure:
            raise failure[0]


_BACKENDS: dict[Backend, type[ChatBackend]] = {
    Backend.VLLM: VLLMBackend,
    Backend.MLX_LM: MLXLMBackend,
    Backend.TRANSFORMERS: TransformersBackend,
}


def create_backend(
    backend: Backend, model: str, options: dict, template_kwargs: dict
) -> ChatBackend:
    """The (unloaded) backend for *backend*."""
    return _BACKENDS[backend](model, options, template_kwargs)

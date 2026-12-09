"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

import argparse
import collections
import enum
import threading
import time
from collections.abc import Callable

import mlx.core as mx
import numpy as np
import sounddevice as sd
import torch
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

from . import _build_prompt_tokens, load_model
from .audio import SAMPLES_PER_TOKEN, log_mel_spectrogram_step
from .cache import RotatingKVCache

N_LEFT_PAD_TOKENS = 32
N_RIGHT_PAD_TOKENS = 17
VAD_CHUNK_SIZE = 512  # samples per Silero VAD inference call (32 ms at 16 kHz)
VAD_THRESHOLD = 0.5  # speech probability cutoff
PRE_ROLL_BLOCKS = (
    4  # sounddevice blocks to prepend on speech onset (4 × 80 ms = ~320 ms)
)


class VADState(enum.Enum):
    WAITING = "waiting"
    SPEAKING = "speaking"


def load_vad():
    """Load Silero VAD model from torch.hub (cached after first download)."""
    vad_model, _ = torch.hub.load(
        "snakers4/silero-vad", "silero_vad", verbose=False, trust_repo=True
    )
    vad_model.eval()
    return vad_model


def load_into_cache(model_cache: dict, model_path: str, verbose: bool = True) -> None:
    """Populate ``model_cache`` with the Voxtral model/sp/config and Silero VAD,
    skipping any piece already present. Lets callers preload eagerly (e.g. at
    server construction) and have ``stream_transcribe`` reuse the same objects
    across sessions instead of reloading from disk each time."""
    if "model" not in model_cache:
        model, sp, config = load_model(model_path)
        model_cache["model"] = model
        model_cache["sp"] = sp
        model_cache["config"] = config
    if "vad_model" not in model_cache:
        if verbose:
            print("Loading VAD...", flush=True)
        model_cache["vad_model"] = load_vad()


def _run_vad_chunks(
    vad_buf: np.ndarray,
    new_audio: np.ndarray,
    vad_model,
) -> tuple[np.ndarray, list[float]]:
    """Consume new_audio into vad_buf; run VAD on every complete VAD_CHUNK_SIZE slice.

    Returns (remaining_vad_buf, list_of_speech_probabilities).
    No-op if combined length < VAD_CHUNK_SIZE.
    """
    buf = np.append(vad_buf, new_audio)
    probs: list[float] = []
    while len(buf) >= VAD_CHUNK_SIZE:
        chunk = buf[:VAD_CHUNK_SIZE]
        buf = buf[VAD_CHUNK_SIZE:]
        with torch.no_grad():
            prob = vad_model(torch.from_numpy(chunk), 16000).item()
        probs.append(prob)
    return buf, probs


class _StreamSession:
    """One listening session: microphone → VAD → Voxtral encoder → decoder.

    The session holds the state :func:`stream_transcribe` used to keep in the
    locals of one long function. :meth:`run` opens the microphone and calls
    :meth:`_step` every 20 ms until told to stop; each step drains the
    microphone, runs the VAD, and, while someone is speaking, encodes the new
    audio and decodes the tokens it yields.
    """

    SAMPLE_RATE = 16000
    SLIDING_WINDOW = 8192
    POLL_S = 0.02

    def __init__(
        self,
        model,
        sp,
        vad_model,
        *,
        temperature: float,
        vad_onset: int,
        vad_offset: int,
        notify_on_eos: bool,
        on_speaking_started: Callable[[float], None],
        on_speaking_finished: Callable[[], None],
        on_token: Callable[[str], None] | None,
        on_audio: Callable[[np.ndarray], None] | None,
    ):
        self.model = model
        self.sp = sp
        self.vad_model = vad_model
        self.temperature = temperature
        self.vad_onset = vad_onset
        self.vad_offset = vad_offset
        self.notify_on_eos = notify_on_eos
        self.on_speaking_started = on_speaking_started
        self.on_speaking_finished = on_speaking_finished
        self.on_token = on_token
        self.on_audio = on_audio

        prompt_tokens, n_delay_tokens = _build_prompt_tokens(sp)
        self.prefix_len = len(prompt_tokens)
        self.eos_token_id = sp.eos_id

        self.t_cond = model.time_embedding(mx.array([n_delay_tokens], dtype=mx.float32))
        mx.eval(self.t_cond)

        prompt_ids = mx.array([prompt_tokens])
        self.text_embeds = model.language_model.embed(prompt_ids)[
            0
        ]  # [prefix_len, 3072]
        mx.eval(self.text_embeds)

        self.n_layers = len(model.language_model.layers)

        # Microphone: filled by the audio callback, drained by _step.
        self._lock = threading.Lock()
        self._audio_buf = np.zeros(0, dtype=np.float32)
        # Wall-clock anchor: map global sample 0 to a wall-clock time so each
        # captured sample has an absolute timestamp. PortAudio's input latency
        # (currentTime - inputBufferAdcTime) is subtracted so the anchor is the
        # time the first sample was captured at the ADC.
        self._samples_captured = 0
        self._wall0: float | None = None
        self._global_pos = 0  # number of samples drained from _audio_buf so far

        # Decoder state
        self._cache = None
        self._y = None

        # VAD state
        self._vad_state = VADState.WAITING
        self._speech_frame_count = 0
        self._silence_frame_count = 0
        self._vad_buf = np.zeros(0, dtype=np.float32)
        self._pre_roll: collections.deque = collections.deque(maxlen=PRE_ROLL_BLOCKS)
        self._pre_roll_starts: collections.deque = collections.deque(
            maxlen=PRE_ROLL_BLOCKS
        )

        self._reset_stream_state()

    # ------------------------------------------------------------------
    # Microphone
    # ------------------------------------------------------------------

    def _callback(self, indata, frames, time_info, status) -> None:
        with self._lock:
            if self._wall0 is None:
                try:
                    latency = time_info.currentTime - time_info.inputBufferAdcTime
                except Exception:
                    latency = 0.0
                self._wall0 = (
                    time.time() - latency - self._samples_captured / self.SAMPLE_RATE
                )
            self._audio_buf = np.append(self._audio_buf, indata[:, 0])
            self._samples_captured += frames

    def _drain_microphone(self) -> np.ndarray:
        """Take everything captured since the last call."""
        with self._lock:
            new_audio = self._audio_buf
            self._audio_buf = np.zeros(0, dtype=np.float32)
        return new_audio

    def _abs_time(self, sample_index: int) -> float:
        """Wall-clock time at which global sample *sample_index* was captured."""
        return (self._wall0 or time.time()) + sample_index / self.SAMPLE_RATE

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    def _emit(self, text: str) -> None:
        if self.on_token is not None:
            self.on_token(text)
        else:
            print(text, end="", flush=True)

    def _end_line(self) -> None:
        if self.on_token is None:
            print(flush=True)

    # ------------------------------------------------------------------
    # Decoder
    # ------------------------------------------------------------------

    def _sample(self, logits):
        if self.temperature <= 0:
            return mx.argmax(logits[0, -1:], axis=-1).squeeze()
        return mx.random.categorical(logits[0, -1:] / self.temperature).squeeze()

    def _decode_steps(self, embeds, n_to_decode: int) -> tuple[int, bool]:
        """Decode n_to_decode positions from embeds[0..n_to_decode-1].

        Returns (n_consumed, hit_eos). On EOS, cache and y are reset.
        """
        model = self.model
        for i in range(n_to_decode):
            token_embed = model.language_model.embed(self._y.reshape(1, 1))[0, 0]
            step_embed = (embeds[i] + token_embed)[None, None, :]
            logits = model.decode(step_embed, self.t_cond, mask=None, cache=self._cache)
            next_y = self._sample(logits)
            mx.async_eval(next_y)

            token_id = self._y.item()
            if token_id == self.eos_token_id:
                self._end_line()
                self._cache = None
                self._y = None
                return i, True

            self._emit(
                self.sp.decode(
                    [token_id], special_token_policy=SpecialTokenPolicy.IGNORE
                )
            )

            if i > 0 and i % 256 == 0:
                mx.clear_cache()

            self._y = next_y

        return n_to_decode, False

    def _prefill(self) -> None:
        """Start an utterance's decode: run the prompt through the decoder."""
        self._cache = [
            RotatingKVCache(self.SLIDING_WINDOW) for _ in range(self.n_layers)
        ]

        prefix_embeds = self.text_embeds + self._audio_embeds[: self.prefix_len]
        prefix_embeds = prefix_embeds[None, :, :]

        logits = self.model.decode(prefix_embeds, self.t_cond, "causal", self._cache)
        mx.eval(logits, *[x for c in self._cache for x in (c.keys, c.values)])

        self._y = self._sample(logits)
        mx.async_eval(self._y)

        self._audio_embeds = self._audio_embeds[self.prefix_len :]
        self._n_total_decoded = self.prefix_len
        self._prefilled = True

    def _decodable(self) -> int:
        """How many of the buffered embeddings may be decoded now."""
        safe_total = N_LEFT_PAD_TOKENS + self._n_audio_samples_fed // SAMPLES_PER_TOKEN
        return min(self._audio_embeds.shape[0], safe_total - self._n_total_decoded)

    def _decode_available(self) -> None:
        """Decode what the encoder has produced; end the utterance on EOS."""
        n_decodable = self._decodable()
        if n_decodable <= 0:
            return

        if not self._prefilled:
            if self._n_total_decoded + self._audio_embeds.shape[0] < self.prefix_len:
                return
            self._prefill()
            n_decodable = self._decodable()
            if n_decodable <= 0:
                return

        n_consumed, hit_eos = self._decode_steps(self._audio_embeds, n_decodable)
        self._n_total_decoded += n_consumed

        if self._audio_embeds.shape[0] > n_consumed:
            self._audio_embeds = self._audio_embeds[n_consumed:]
        else:
            self._audio_embeds = None

        if hit_eos:
            self._flush_and_reset()
            if self.notify_on_eos:
                self.on_speaking_finished()

    # ------------------------------------------------------------------
    # Encoder
    # ------------------------------------------------------------------

    def _reset_stream_state(self) -> None:
        # Incremental encoder state
        self._audio_tail = None  # mel STFT overlap (240 samples)
        self._conv1_tail = None  # conv1 kernel overlap (2 frames)
        self._conv2_tail = None  # conv2 kernel overlap (1 frame)
        self._encoder_cache = None  # KV cache for encoder transformer layers
        self._ds_buf = None  # partial downsample group

        # Bounded buffers and counters
        self._pending_audio = np.zeros(0, dtype=np.float32)
        self._audio_embeds = None
        self._n_audio_samples_fed = 0
        self._n_total_decoded = 0
        self._first_cycle = True
        self._prefilled = False

    def _encode_pending(self) -> None:
        """Encode the buffered audio, in whole tokens' worth, if there is one."""
        if len(self._pending_audio) < SAMPLES_PER_TOKEN:
            return
        n_feed = (len(self._pending_audio) // SAMPLES_PER_TOKEN) * SAMPLES_PER_TOKEN
        chunk = self._pending_audio[:n_feed]
        if self._first_cycle:  # an utterance starts with left padding
            left_pad = np.zeros(N_LEFT_PAD_TOKENS * SAMPLES_PER_TOKEN, dtype=np.float32)
            chunk = np.concatenate([left_pad, chunk])
        self._pending_audio = self._pending_audio[n_feed:]
        self._n_audio_samples_fed += n_feed

        mel, self._audio_tail = log_mel_spectrogram_step(chunk, self._audio_tail)
        (
            new_embeds,
            self._conv1_tail,
            self._conv2_tail,
            self._encoder_cache,
            self._ds_buf,
        ) = self.model.encode_step(
            mel, self._conv1_tail, self._conv2_tail, self._encoder_cache, self._ds_buf
        )
        if new_embeds is not None:
            mx.eval(new_embeds)
            if self._audio_embeds is not None:
                self._audio_embeds = mx.concatenate([self._audio_embeds, new_embeds])
            else:
                self._audio_embeds = new_embeds
        self._first_cycle = False

    def _flush_and_reset(self) -> None:
        """Flush remaining audio through Voxtral, decode, then reset all state."""
        if self._cache is not None and self._y is not None:
            right_pad = np.zeros(
                N_RIGHT_PAD_TOKENS * SAMPLES_PER_TOKEN, dtype=np.float32
            )
            flush_chunk = np.concatenate([self._pending_audio, right_pad])
            mel, _ = log_mel_spectrogram_step(flush_chunk, self._audio_tail)
            new_embeds, _, _, _, _ = self.model.encode_step(
                mel,
                self._conv1_tail,
                self._conv2_tail,
                self._encoder_cache,
                self._ds_buf,
            )
            if new_embeds is not None:
                mx.eval(new_embeds)
                final_embeds = (
                    mx.concatenate([self._audio_embeds, new_embeds])
                    if self._audio_embeds is not None
                    else new_embeds
                )
                self._decode_steps(final_embeds, final_embeds.shape[0])

            if self._y is not None:
                token_id = self._y.item()
                if token_id != self.eos_token_id:
                    self._emit(
                        self.sp.decode(
                            [token_id], special_token_policy=SpecialTokenPolicy.IGNORE
                        )
                    )
            self._end_line()
            self._cache = None
            self._y = None

        self._reset_stream_state()
        self._vad_state = VADState.WAITING
        self._speech_frame_count = 0
        self._silence_frame_count = 0
        self._vad_buf = np.zeros(0, dtype=np.float32)
        self._pre_roll.clear()
        self._pre_roll_starts.clear()
        self.vad_model.reset_states()

    # ------------------------------------------------------------------
    # Voice activity
    # ------------------------------------------------------------------

    def _run_vad(self, new_audio: np.ndarray) -> bool:
        """Advance the VAD over *new_audio*. True if speech has just begun.

        An utterance that ends here (``vad_offset`` silent frames) is flushed
        and reported before the remaining frames are looked at.
        """
        transition_to_speaking = False
        self._vad_buf, probs = _run_vad_chunks(self._vad_buf, new_audio, self.vad_model)

        for prob in probs:
            if self._vad_state == VADState.WAITING:
                if prob >= VAD_THRESHOLD:
                    self._speech_frame_count += 1
                    if self._speech_frame_count >= self.vad_onset:
                        self._vad_state = VADState.SPEAKING
                        self._speech_frame_count = 0
                        self._silence_frame_count = 0
                        transition_to_speaking = True
                else:
                    self._speech_frame_count = 0
            else:  # SPEAKING
                if prob < VAD_THRESHOLD:
                    self._silence_frame_count += 1
                    if self._silence_frame_count >= self.vad_offset:
                        self._flush_and_reset()  # resets the VAD state to WAITING
                        self.on_speaking_finished()
                        transition_to_speaking = False
                else:
                    self._silence_frame_count = 0
        return transition_to_speaking

    def _route_audio(
        self, new_audio: np.ndarray, chunk_start: int, transition_to_speaking: bool
    ) -> None:
        """Send *new_audio* to the pre-roll (waiting) or to the encoder (speaking)."""
        if self._vad_state == VADState.WAITING:
            self._pre_roll.append(new_audio)
            self._pre_roll_starts.append(chunk_start)
            return

        if not transition_to_speaking:
            self._pending_audio = np.append(self._pending_audio, new_audio)
            if self.on_audio is not None:
                self.on_audio(new_audio)
            return

        # Speech has just begun: the utterance starts with the pre-roll, the
        # audio from just before the VAD noticed it.
        if len(self._pre_roll) > 0:
            utt_first_idx = self._pre_roll_starts[0]
            pre_roll_audio = np.concatenate(list(self._pre_roll))
            onset_audio = np.concatenate([pre_roll_audio, new_audio])
            self._pre_roll.clear()
            self._pre_roll_starts.clear()
        else:
            utt_first_idx = chunk_start
            onset_audio = new_audio
        self._pending_audio = np.append(self._pending_audio, onset_audio)
        abs_start = self._abs_time(utt_first_idx)
        self.on_speaking_started(abs_start)
        if self.on_audio is not None:
            self.on_audio(onset_audio)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def _step(self) -> None:
        """One pass: microphone → VAD → (while speaking) encode → decode."""
        new_audio = self._drain_microphone()
        chunk_start = self._global_pos
        self._global_pos += len(new_audio)

        if len(new_audio) > 0:
            transition_to_speaking = self._run_vad(new_audio)
            self._route_audio(new_audio, chunk_start, transition_to_speaking)

        if self._vad_state == VADState.WAITING:
            return  # nothing to encode or decode until someone speaks

        self._encode_pending()
        if self._audio_embeds is not None:
            self._decode_available()

    def run(self, stop_event: threading.Event | None, device: int | None) -> None:
        """Capture from *device* until ``stop_event`` is set (or Ctrl-C)."""
        stream = sd.InputStream(
            samplerate=self.SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=SAMPLES_PER_TOKEN,
            device=device,
            callback=self._callback,
        )
        stream.start()

        try:
            while not (stop_event is not None and stop_event.is_set()):
                self._step()
                time.sleep(self.POLL_S)
        except KeyboardInterrupt:
            pass
        finally:
            stream.stop()
            stream.close()
            self._pending_audio = np.append(
                self._pending_audio, self._drain_microphone()
            )
            was_speaking = self._vad_state == VADState.SPEAKING
            self._flush_and_reset()
            if was_speaking:
                self.on_speaking_finished()


def stream_transcribe(
    model_path: str = "mlx-community/Voxtral-Mini-4B-Realtime-6bit",
    temperature: float = 0.0,
    vad_onset: int = 2,
    vad_offset: int = 32,
    notify_on_eos: bool = False,
    on_speaking_started=lambda abs_start: print("\non_speaking_started", flush=True),
    on_speaking_finished=lambda: print("on_speaking_finished", flush=True),
    on_token: Callable[[str], None] | None = None,
    on_ready: Callable[[], None] | None = None,
    on_audio: Callable[[np.ndarray], None] | None = None,
    stop_event: threading.Event | None = None,
    device: int | None = None,
    verbose: bool = True,
    model_cache: dict | None = None,
):
    """Run one listening session until ``stop_event`` is set.

    Tokens go to ``on_token`` as they are decoded, or are printed if it is
    not given. ``on_speaking_started`` receives the wall-clock time the
    utterance began; ``on_audio`` receives the utterance's audio as it is
    captured.

    If ``model_cache`` is given, the Voxtral model and Silero VAD are loaded
    into it once (via ``load_into_cache``) and reused on subsequent calls
    (e.g. across pause/resume), instead of being reloaded from disk every
    session.
    """
    cache = model_cache if model_cache is not None else {}
    load_into_cache(cache, model_path, verbose=verbose)

    session = _StreamSession(
        cache["model"],
        cache["sp"],
        cache["vad_model"],
        temperature=temperature,
        vad_onset=vad_onset,
        vad_offset=vad_offset,
        notify_on_eos=notify_on_eos,
        on_speaking_started=on_speaking_started,
        on_speaking_finished=on_speaking_finished,
        on_token=on_token,
        on_audio=on_audio,
    )

    if on_ready is not None:
        on_ready()

    print("Listening... (Ctrl+C to stop)\n", flush=True)
    session.run(stop_event, device)


def main():
    parser = argparse.ArgumentParser(
        description="Live streaming speech-to-text with Voxtral"
    )
    parser.add_argument(
        "--model",
        default="mlx-community/Voxtral-Mini-4B-Realtime-6bit",
        help="Model path or HF model ID",
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=0.0,
        help="Sampling temperature (0 = greedy)",
    )
    parser.add_argument(
        "--vad-onset",
        type=int,
        default=2,
        help="Consecutive VAD speech frames before starting transcription (default: 2, ~64 ms)",
    )
    parser.add_argument(
        "--vad-offset",
        type=int,
        default=32,
        help="Consecutive VAD silence frames before stopping transcription (default: 32, ~1 s)",
    )
    args = parser.parse_args()

    stream_transcribe(
        model_path=args.model,
        temperature=args.temp,
        vad_onset=args.vad_onset,
        vad_offset=args.vad_offset,
    )

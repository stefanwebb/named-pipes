"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

from named_pipes.interfaces.interface import ArgSpec, CommandSpec, EventSpec, Interface

STT = Interface(
    name="stt",
    description="Speech-to-text — streams transcription tokens from the microphone over a named pipe.",
    commands=[
        CommandSpec(
            name="start",
            reply="state_changed",
            description="Start or resume listening on the microphone.",
        ),
        CommandSpec(
            name="pause",
            reply="state_changed",
            description="Stop listening; finish transcribing audio already received.",
        ),
        CommandSpec(
            name="list_devices",
            reply="devices",
            description="List available audio input devices.",
        ),
        CommandSpec(
            name="get_device",
            reply="device",
            description="Get the audio input device used by the current stream.",
        ),
        CommandSpec(
            name="set_device",
            reply="device",
            description="Set the audio input device used by the current stream.",
            args=[
                ArgSpec(
                    name="device",
                    description="Identifier of the audio input device to use.",
                )
            ],
        ),
        CommandSpec(
            name="get_pipeline",
            reply="pipeline",
            description="Describe the active pipeline (recognizer, VAD, turn detector, denoiser, isolator, echo canceller, endpointing).",
        ),
        CommandSpec(
            name="set_pipeline",
            reply="pipeline",
            description=(
                "Swap pipeline components or parameters; omitted fields are kept. "
                "Reloads models (state 'loading') and resumes if listening."
            ),
            args=[
                ArgSpec(
                    name="asr",
                    required=False,
                    description="Streaming recognizer name (see list_components).",
                ),
                ArgSpec(
                    name="asr_model",
                    required=False,
                    description="Override the recognizer's model id/path.",
                ),
                ArgSpec(
                    name="asr_options",
                    type="dict",
                    required=False,
                    description='Recognizer options, e.g. {"transcription_delay_ms": 160}.',
                ),
                ArgSpec(name="vad", required=False, description="VAD name."),
                ArgSpec(
                    name="turn",
                    required=False,
                    description="End-of-turn detector name.",
                ),
                ArgSpec(
                    name="denoiser",
                    required=False,
                    description="Denoiser name, or 'none'.",
                ),
                ArgSpec(
                    name="denoise_asr",
                    type="bool",
                    required=False,
                    description="Also feed denoised audio to the recognizer.",
                ),
                ArgSpec(
                    name="isolator",
                    required=False,
                    description="Target-speaker isolator name, or 'none'.",
                ),
                ArgSpec(
                    name="aec",
                    required=False,
                    description="Echo canceller name ('kalman'), or 'none'.",
                ),
                ArgSpec(
                    name="aec_options",
                    type="dict",
                    required=False,
                    description='Echo canceller options, e.g. {"reference": "tts", "tail_ms": 192}.',
                ),
                ArgSpec(
                    name="vad_threshold",
                    type="float",
                    required=False,
                    description="Speech probability threshold.",
                ),
                ArgSpec(
                    name="pause_ms",
                    type="int",
                    required=False,
                    description="Silence before the turn detector is consulted.",
                ),
                ArgSpec(
                    name="max_silence_ms",
                    type="int",
                    required=False,
                    description="Silence that always ends the turn.",
                ),
                ArgSpec(
                    name="turn_threshold",
                    type="float",
                    required=False,
                    description="Turn-complete probability threshold.",
                ),
            ],
        ),
        CommandSpec(
            name="list_components",
            reply="components",
            description="List available pipeline components with licence, runtime and default model.",
            args=[
                ArgSpec(
                    name="kind",
                    required=False,
                    description="One of asr, vad, turn, denoiser, isolator, aec.",
                )
            ],
        ),
        CommandSpec(
            name="reset_speaker",
            reply="speaker_reset",
            description="Make the target-speaker isolator forget the enrolled talker.",
        ),
        CommandSpec(
            name="get_stats",
            reply="stats",
            description="Per-stage compute time, real-time factor and per-turn latency metrics.",
        ),
    ],
    events=[
        EventSpec(
            name="speech_end",
            description="Broadcast when the user's turn ends; the transcript for the turn is final.",
            fields=[
                ArgSpec(
                    name="reason",
                    required=False,
                    description="turn_model | silence | asr_eou | max_length | stream_end.",
                ),
                ArgSpec(
                    name="text",
                    required=False,
                    description="Final transcript of the turn.",
                ),
                ArgSpec(
                    name="turn_prob",
                    type="float",
                    required=False,
                    description="Turn-complete probability when a turn model decided.",
                ),
                ArgSpec(
                    name="endpoint_ms",
                    type="int",
                    required=False,
                    description="Silence between the last voiced frame and the decision.",
                ),
                ArgSpec(
                    name="first_token_ms",
                    type="int",
                    required=False,
                    description="Audio time from turn start to first token.",
                ),
                ArgSpec(
                    name="flush_ms",
                    type="float",
                    required=False,
                    description="Wall time to finalise the transcript after the decision.",
                ),
                ArgSpec(
                    name="speech_ms",
                    type="int",
                    required=False,
                    description="Duration of the turn's speech.",
                ),
                ArgSpec(
                    name="abs_start",
                    type="float",
                    required=False,
                    description="Turn start (Unix seconds).",
                ),
                ArgSpec(
                    name="abs_end",
                    type="float",
                    required=False,
                    description="Turn end decision (Unix seconds).",
                ),
            ],
        ),
        EventSpec(
            name="speech_pause",
            description="Silence reached pause_ms inside a turn but the turn detector judged it incomplete.",
            fields=[
                ArgSpec(
                    name="turn_prob",
                    type="float",
                    required=False,
                    description="Turn-complete probability (null if no opinion).",
                ),
                ArgSpec(name="silence_ms", type="int", description="Silence so far."),
            ],
        ),
        EventSpec(
            name="speech_resume",
            description="Speech resumed after a speech_pause in the same turn.",
        ),
        EventSpec(
            name="speech_start", description="Broadcast when speech onset is detected."
        ),
        EventSpec(
            name="speech",
            description="Broadcast when the current speech utterance has an update.",
            fields=[
                ArgSpec(
                    name="text",
                    description="Updated transcription of the current utterance.",
                ),
                ArgSpec(
                    name="revised",
                    type="bool",
                    required=False,
                    description="True when the recognizer replaced (not extended) the transcript.",
                ),
                ArgSpec(
                    name="words",
                    type="list",
                    required=False,
                    description=(
                        "Per-word timestamps when forced alignment is enabled: list of "
                        "{word, start, end} with absolute Unix epoch seconds (ms precision)."
                    ),
                ),
                ArgSpec(
                    name="words_source",
                    required=False,
                    description=(
                        "Where the word timings come from: 'asr' (the recognizer, "
                        "live) or 'aligner' (forced alignment, more accurate)."
                    ),
                ),
            ],
        ),
        EventSpec(
            name="token",
            description="A transcribed token from the current utterance.",
            fields=[ArgSpec(name="text", description="Token text.")],
        ),
        EventSpec(
            name="devices",
            description="Response to list_devices.",
            fields=[
                ArgSpec(
                    name="devices",
                    description="Available audio input devices.",
                    type="list",
                )
            ],
        ),
        EventSpec(
            name="device",
            description="Response to get_device or set_device.",
            fields=[
                ArgSpec(
                    name="device",
                    description="Identifier of the audio input device in use.",
                )
            ],
        ),
        EventSpec(
            name="pipeline",
            description="Response to get_pipeline / set_pipeline.",
            fields=[
                ArgSpec(
                    name="pipeline",
                    type="dict",
                    description="Component descriptions and endpointing parameters.",
                ),
                ArgSpec(
                    name="config", type="dict", description="Pipeline configuration."
                ),
                ArgSpec(
                    name="loaded", type="bool", description="Whether models are loaded."
                ),
            ],
        ),
        EventSpec(
            name="components",
            description="Response to list_components.",
            fields=[
                ArgSpec(
                    name="components", type="dict", description="{kind: {name: spec}}."
                )
            ],
        ),
        EventSpec(name="speaker_reset", description="Response to reset_speaker."),
        EventSpec(
            name="stats",
            description="Response to get_stats.",
            fields=[
                ArgSpec(
                    name="stats",
                    type="dict",
                    description="RTF, per-stage seconds, per-turn metrics.",
                )
            ],
        ),
        EventSpec(
            name="error",
            description="A command or the pipeline failed.",
            fields=[ArgSpec(name="message", description="Error message.")],
        ),
    ],
)

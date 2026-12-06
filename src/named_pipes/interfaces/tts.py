"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

from named_pipes.interfaces.interface import (
    NO_REPLY,
    ArgSpec,
    CommandSpec,
    EventSpec,
    Interface,
)

_UID = ArgSpec(name="utterance_id", description="Id of the utterance.", required=False)

#: How much of a cancelled utterance was heard. Null without speakers.
_HEARD = [
    ArgSpec(
        name="played_s",
        description="Seconds of the cancelled utterance that came out of the "
        "loudspeaker (output latency excluded). Null if the server has no speakers.",
        type="float",
        required=False,
    ),
    ArgSpec(
        name="spoken_text",
        description="The text heard before the cancel, in the client's own words, "
        "cut back to a whole word. Null if the server has no speakers.",
        required=False,
    ),
]

TTS = Interface(
    name="tts",
    description="Text-to-speech — streams text tokens to an audio backend over a named pipe.",
    commands=[
        CommandSpec(
            name="text",
            reply=NO_REPLY,
            description="Append a text token to the speech buffer; speech starts at the first clause.",
            args=[
                ArgSpec(name="data", description="Text token to enqueue for speech.")
            ],
        ),
        CommandSpec(
            name="flush",
            reply=NO_REPLY,
            description="Speak any remaining buffered text and close the utterance.",
        ),
        CommandSpec(
            name="speak",
            reply="speaking",
            description="Speak a whole text as one utterance.",
            args=[
                ArgSpec(name="data", description="Text to speak."),
                ArgSpec(name="id", description="Utterance id.", required=False),
                ArgSpec(
                    name="voice",
                    description="Voice for this utterance.",
                    required=False,
                ),
                ArgSpec(
                    name="lang",
                    description="Language for this utterance.",
                    required=False,
                ),
                ArgSpec(
                    name="speed",
                    description="Speed for this utterance.",
                    type="float",
                    required=False,
                ),
            ],
        ),
        CommandSpec(
            name="cancel",
            reply="cancelled",
            description="Stop speaking now (barge-in): drops buffered text, queued work and audio.",
        ),
        CommandSpec(
            name="set_voice",
            reply="voice",
            description="Change the default voice, language and/or speed.",
            args=[
                ArgSpec(name="voice", description="Voice id.", required=False),
                ArgSpec(
                    name="lang",
                    description="Language code, e.g. en, fr.",
                    required=False,
                ),
                ArgSpec(
                    name="speed",
                    description="Speed factor.",
                    type="float",
                    required=False,
                ),
            ],
        ),
        CommandSpec(
            name="list_voices",
            reply="voices",
            description="List built-in and cloned voices.",
        ),
        CommandSpec(
            name="clone_voice",
            reply="voice_cloned",
            description="Clone a voice from a reference recording (models that support it).",
            args=[
                ArgSpec(name="name", description="Name for the new voice."),
                ArgSpec(name="wav", description="Path to the reference audio file."),
                ArgSpec(
                    name="text",
                    description="Transcript of the reference (needed by some models).",
                    required=False,
                ),
            ],
        ),
        CommandSpec(
            name="set_output",
            reply="output",
            description="Ask for synthesised PCM to be sent to this client as audio events.",
            args=[
                ArgSpec(
                    name="pcm", description="True to receive audio events.", type="bool"
                )
            ],
        ),
        CommandSpec(
            name="is_speaking",
            reply="is_speaking",
            description="Request the current speaking status.",
        ),
        CommandSpec(
            name="get_metrics",
            reply="metrics",
            description="Latency metrics for the last utterance.",
        ),
        CommandSpec(
            name="list_models",
            reply="models",
            description="List the TTS model catalogue.",
        ),
    ],
    events=[
        EventSpec(
            name="is_speaking",
            description="Response to is_speaking.",
            fields=[
                ArgSpec(
                    name="speaking",
                    description="True if audio is currently playing.",
                    type="bool",
                )
            ],
        ),
        EventSpec(
            name="speech_start",
            description="Broadcast when audio playback begins.",
            fields=[_UID],
        ),
        EventSpec(
            name="speech_end",
            description="Broadcast when audio playback ends.",
            fields=[
                _UID,
                ArgSpec(
                    name="interrupted",
                    description="True if ended by cancel.",
                    type="bool",
                    required=False,
                ),
                *_HEARD,
            ],
        ),
        EventSpec(name="speaking", description="Response to speak.", fields=[_UID]),
        EventSpec(
            name="cancelled",
            description="Response to cancel, with how much of the speech was heard.",
            fields=[_UID, *_HEARD],
        ),
        EventSpec(
            name="voice",
            description="Response to set_voice.",
            fields=[
                ArgSpec(name="voice", description="Current voice.", required=False),
                ArgSpec(name="lang", description="Current language.", required=False),
                ArgSpec(name="speed", description="Current speed.", type="float"),
            ],
        ),
        EventSpec(
            name="voices",
            description="Response to list_voices.",
            fields=[
                ArgSpec(
                    name="voices", description="[{id, lang, cloned}].", type="list"
                ),
                ArgSpec(name="current", description="Current voice.", required=False),
            ],
        ),
        EventSpec(
            name="voice_cloned",
            description="Response to clone_voice.",
            fields=[
                ArgSpec(name="voice", description="{id, lang, cloned}.", type="dict")
            ],
        ),
        EventSpec(
            name="output",
            description="Response to set_output.",
            fields=[
                ArgSpec(name="pcm", description="Audio events on.", type="bool"),
                ArgSpec(name="speakers", description="Speakers on.", type="bool"),
            ],
        ),
        EventSpec(
            name="audio",
            description="A chunk of synthesised audio (after set_output pcm=true).",
            fields=[
                _UID,
                ArgSpec(
                    name="sample_rate", description="Sample rate in Hz.", type="int"
                ),
                ArgSpec(
                    name="format", description="Always s16le (16-bit little-endian)."
                ),
                ArgSpec(name="data", description="Base64 PCM, mono."),
            ],
        ),
        EventSpec(
            name="tts_metrics",
            description="Broadcast after each utterance: ttfa_ms, rtfx, audio_s, synth_s.",
            fields=[
                _UID,
                ArgSpec(
                    name="ttfa_ms",
                    description="Time from first text to first audio.",
                    type="float",
                    required=False,
                ),
                ArgSpec(
                    name="rtfx",
                    description="Audio seconds per compute second.",
                    type="float",
                    required=False,
                ),
            ],
        ),
        EventSpec(
            name="metrics",
            description="Response to get_metrics.",
            fields=[
                ArgSpec(name="metrics", description="Last tts_metrics.", type="dict")
            ],
        ),
        EventSpec(
            name="models",
            description="Response to list_models.",
            fields=[
                ArgSpec(name="models", description="Catalogue entries.", type="list"),
                ArgSpec(name="current", description="Loaded model alias."),
            ],
        ),
    ],
)

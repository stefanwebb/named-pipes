"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

from named_pipes.interfaces.interface import ArgSpec, CommandSpec, EventSpec, Interface

PLAYBACK = Interface(
    name="playback",
    description=(
        "Shared-memory playback tap — the server publishes the audio it plays "
        "through the loudspeaker to a ring any process can read (for echo "
        "cancellation, metering or recording)."
    ),
    commands=[
        CommandSpec(
            name="get_playback_ring",
            reply="playback_ring",
            description="Request where the playback ring is and how to read it.",
        ),
    ],
    events=[
        EventSpec(
            name="playback_ring",
            description="Response to get_playback_ring.",
            fields=[
                ArgSpec(
                    name="path",
                    description="File to memory-map; null when the server is not publishing "
                    "(speakers off, still loading, or playback_ring disabled).",
                    required=False,
                ),
                ArgSpec(
                    name="sample_rate",
                    description="Sample rate in Hz.",
                    type="int",
                    required=False,
                ),
                ArgSpec(
                    name="channels",
                    description="Channel count.",
                    type="int",
                    required=False,
                ),
                ArgSpec(
                    name="capacity",
                    description="Frames the ring holds before the oldest are overwritten.",
                    type="int",
                    required=False,
                ),
                ArgSpec(
                    name="format",
                    description="Sample format; always f32le.",
                    required=False,
                ),
            ],
        ),
    ],
)

"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

from named_pipes.interfaces.interface import ArgSpec, CommandSpec, EventSpec, Interface

_JOB_ID = ArgSpec(name="job_id", description="Id of the job.")

AMT = Interface(
    name="amt",
    description=(
        "Automatic music transcription — queues audio files and turns each into a "
        "MIDI file, one job at a time. The queue, its commands and the job events "
        "are the jobs interface's; this one adds transcribe and the tracks and "
        "notes a job sends."
    ),
    commands=[
        CommandSpec(
            name="transcribe",
            reply="job_queued",
            description=(
                "Queue an audio file for transcription. Answered at once with "
                "job_queued; the job's events follow, ending with job_done "
                "(files.midi, result.n_notes), error or cancelled."
            ),
            args=[
                ArgSpec(
                    name="path",
                    description="Absolute path of the audio file: the server's "
                    "working directory is not the client's.",
                ),
                ArgSpec(
                    name="out_dir",
                    description="Absolute folder for the MIDI file; default: the "
                    "server's out_dir, else a folder per job beside its pipe.",
                    required=False,
                ),
                ArgSpec(
                    name="instruments",
                    description="Instruments expected in the piece (see "
                    "list_components); ignored, with a warning, by a backend "
                    "that takes no hint.",
                    type="list",
                    required=False,
                ),
            ],
        ),
        CommandSpec(
            name="list_components",
            reply="components",
            description="List the transcription backends and what each can do.",
        ),
    ],
    events=[
        EventSpec(
            name="tracks",
            description="The tracks of the piece, before any notes.",
            fields=[
                _JOB_ID,
                ArgSpec(
                    name="tracks",
                    description="[{id, name, program, is_drum}].",
                    type="list",
                ),
            ],
        ),
        EventSpec(
            name="notes",
            description=(
                "Notes with an onset in [t0, t1], both ends included, in time "
                "order across events. Each row lists a note's values in the "
                "order of columns."
            ),
            fields=[
                _JOB_ID,
                ArgSpec(name="t0", description="Start of the interval.", type="float"),
                ArgSpec(name="t1", description="End of the interval.", type="float"),
                ArgSpec(
                    name="columns",
                    description='Always ["onset", "offset", "pitch", "velocity", '
                    '"track", "conf"]; velocity and conf are null when the backend '
                    "does not give them.",
                    type="list",
                ),
                ArgSpec(name="rows", description="One list per note.", type="list"),
            ],
        ),
        EventSpec(
            name="components",
            description="Response to list_components.",
            fields=[
                ArgSpec(
                    name="components",
                    type="dict",
                    description="{backend: {name: {description, license, runtime, "
                    "default_model, capabilities, instruments}}}.",
                )
            ],
        ),
    ],
)

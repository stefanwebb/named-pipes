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
        "MIDI file, one job at a time. A job's events go to the client that sent it "
        "and carry its job_id (and the request's req_id, if it had one)."
    ),
    commands=[
        CommandSpec(
            name="transcribe",
            reply="job_queued",
            ends_with=["transcribed", "error", "cancelled"],
            description=(
                "Queue an audio file for transcription. Answered at once; the job's "
                "events follow, ending with transcribed, error or cancelled."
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
            name="cancel",
            reply="cancelled",
            description="Cancel one of your queued or running jobs.",
            args=[_JOB_ID],
        ),
        CommandSpec(
            name="list_jobs",
            reply="jobs",
            description="List every queued and running job, in queue order.",
        ),
        CommandSpec(
            name="list_components",
            reply="components",
            description="List the transcription backends and what each can do.",
        ),
    ],
    events=[
        EventSpec(
            name="job_queued",
            description="Response to transcribe.",
            fields=[
                _JOB_ID,
                ArgSpec(
                    name="position",
                    description="Jobs ahead of this one, the running job included.",
                    type="int",
                ),
                ArgSpec(
                    name="warnings",
                    description="Parts of the request that were ignored.",
                    type="list",
                ),
            ],
        ),
        EventSpec(
            name="job_started",
            description="The job has started.",
            fields=[
                _JOB_ID,
                ArgSpec(name="backend", description="Backend running the job."),
                ArgSpec(
                    name="duration_s",
                    description="Length of the audio in seconds; null if unknown.",
                    type="float",
                    required=False,
                ),
            ],
        ),
        EventSpec(
            name="progress",
            description="How much of the audio has been transcribed.",
            fields=[
                _JOB_ID,
                ArgSpec(
                    name="done_s", description="Seconds transcribed.", type="float"
                ),
                ArgSpec(
                    name="total_s",
                    description="Seconds in all; null if unknown.",
                    type="float",
                    required=False,
                ),
            ],
        ),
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
            name="transcribed",
            description="The job has finished and its MIDI file is written.",
            fields=[
                _JOB_ID,
                ArgSpec(name="midi", description="Absolute path of the MIDI file."),
                ArgSpec(name="n_notes", description="Number of notes.", type="int"),
                ArgSpec(
                    name="seconds",
                    description="Wall time from job start to the file being written.",
                    type="float",
                ),
                ArgSpec(
                    name="rtf",
                    description="seconds / duration_s; null without a duration.",
                    type="float",
                    required=False,
                ),
            ],
        ),
        EventSpec(
            name="cancelled",
            description="Response to cancel; the job's last event.",
            fields=[_JOB_ID],
        ),
        EventSpec(
            name="jobs",
            description="Response to list_jobs.",
            fields=[
                ArgSpec(
                    name="jobs",
                    description="[{job_id, pid, path, state, position}]; state is "
                    "running or queued.",
                    type="list",
                )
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
        EventSpec(
            name="error",
            description=(
                "A command was refused (no job_id), or a job failed after it was "
                "queued (with its job_id)."
            ),
            fields=[
                ArgSpec(name="message", description="Error message."),
                ArgSpec(
                    name="job_id",
                    description="The job that failed.",
                    required=False,
                ),
            ],
        ),
    ],
)

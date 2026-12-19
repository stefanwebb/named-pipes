"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

from named_pipes.interfaces.interface import ArgSpec, CommandSpec, EventSpec, Interface

#: The events that end a job: exactly one of them is a job's last event.
JOB_END_EVENTS = ("job_done", "error", "cancelled")

_JOB_ID = ArgSpec(name="job_id", description="Id of the job.")

JOBS = Interface(
    name="jobs",
    description=(
        "A queue of long jobs, run one at a time in the order they arrive. A "
        "command that starts a job is answered with job_queued; the job's "
        "events go to the client that sent it and carry its job_id (and the "
        "request's req_id, if it had one), ending with job_done, error or "
        "cancelled. A job keeps running when its client leaves; only cancel, "
        "from any client, or stopping the server ends it early. The last 100 "
        "finished jobs are remembered until the server stops."
    ),
    commands=[
        CommandSpec(
            name="cancel",
            reply="cancelled",
            description="Cancel a queued or running job, whoever sent it.",
            args=[_JOB_ID],
        ),
        CommandSpec(
            name="list_jobs",
            reply="jobs",
            description="List the queued and running jobs in queue order, then "
            "the remembered finished jobs, newest first.",
        ),
        CommandSpec(
            name="get_job",
            reply="job",
            description="Describe one queued, running or remembered finished job.",
            args=[_JOB_ID],
        ),
    ],
    events=[
        EventSpec(
            name="job_queued",
            description="Response to a command that starts a job.",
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
                    description="Length of the input in seconds; null if unknown.",
                    type="float",
                    required=False,
                ),
            ],
        ),
        EventSpec(
            name="progress",
            description="How far the job has got.",
            fields=[
                _JOB_ID,
                ArgSpec(name="stage", description="What the job is doing."),
                ArgSpec(
                    name="done_s",
                    description="Seconds of the input done.",
                    type="float",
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
            name="job_done",
            description="The job has finished and its files are written; its "
            "last event.",
            fields=[
                _JOB_ID,
                ArgSpec(
                    name="files",
                    description="Absolute paths of the files written, by kind.",
                    type="dict",
                ),
                ArgSpec(
                    name="result",
                    description="What the server says about the result.",
                    type="dict",
                ),
                ArgSpec(
                    name="seconds",
                    description="Wall time from job start to the files being written.",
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
            description="Response to cancel, and the job's last event. The "
            "client that sent the job gets it too, with its own req_id.",
            fields=[_JOB_ID],
        ),
        EventSpec(
            name="jobs",
            description="Response to list_jobs.",
            fields=[
                ArgSpec(
                    name="jobs",
                    description="One entry per job, with the fields of the job event.",
                    type="list",
                )
            ],
        ),
        EventSpec(
            name="job",
            description="Response to get_job. Every field is always there, null "
            "where it does not apply.",
            fields=[
                _JOB_ID,
                ArgSpec(
                    name="pid",
                    description="Pid of the client that sent it.",
                    type="int",
                ),
                ArgSpec(name="path", description="The input path."),
                ArgSpec(
                    name="state",
                    description="queued, running, done, failed or cancelled.",
                ),
                ArgSpec(
                    name="position",
                    description="Index in the queue; null once finished.",
                    type="int",
                    required=False,
                ),
                ArgSpec(
                    name="stage",
                    description="stage of the latest progress; null before it.",
                    required=False,
                ),
                ArgSpec(
                    name="done_s",
                    description="done_s of the latest progress; null before it.",
                    type="float",
                    required=False,
                ),
                ArgSpec(
                    name="total_s",
                    description="total_s of the latest progress; null before it.",
                    type="float",
                    required=False,
                ),
                ArgSpec(
                    name="files",
                    description="As in job_done; null unless done.",
                    type="dict",
                    required=False,
                ),
                ArgSpec(
                    name="result",
                    description="As in job_done; null unless done.",
                    type="dict",
                    required=False,
                ),
                ArgSpec(
                    name="message",
                    description="Why it failed; null unless failed.",
                    required=False,
                ),
            ],
        ),
        EventSpec(
            name="error",
            description=(
                "A command was refused (no job_id), or a job failed after it was "
                "queued (with its job_id): its last event."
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

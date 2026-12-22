"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

from named_pipes.interfaces.interface import ArgSpec, CommandSpec, EventSpec, Interface

_JOB_ID = ArgSpec(name="job_id", description="Id of the job.")

STT_BATCH = Interface(
    name="stt-batch",
    description=(
        "Speech-to-text for recorded audio and video files — queues files and "
        "turns each into a transcript (our JSON, an Adobe Premiere static "
        "transcript, SRT, WebVTT and plain text), one job at a time. The queue, "
        "its commands and the job events are the jobs interface's; this one adds "
        "transcribe and the segments a job sends, align, which puts times on a "
        "script the caller already has and writes the same files, detect_speech, "
        "which finds where there is speech without transcribing it, and render, "
        "which writes the files again from an edited JSON transcript without "
        "the model."
    ),
    commands=[
        CommandSpec(
            name="transcribe",
            reply="job_queued",
            description=(
                "Queue an audio or video file for transcription. Answered at once "
                "with job_queued; the job's events follow (job_started, progress "
                "with stages decoding, diarizing (only when the server labels "
                "speakers itself), transcribing and writing, then segment "
                "events in time order), ending with job_done, error or cancelled. "
                "job_done carries files.{json,premiere,srt,vtt,txt} (the absolute "
                "path of each file written) and result.{duration_s, n_segments, "
                "language, speakers, failed, warnings}."
            ),
            args=[
                ArgSpec(
                    name="path",
                    description="Absolute path of the audio or video file: the "
                    "server's working directory is not the client's.",
                ),
                ArgSpec(
                    name="language",
                    description="Language code such as 'en' or 'pt-BR'; default: "
                    "detected by the backend. Must be one the backend lists in "
                    "list_components (an empty list means any).",
                    required=False,
                ),
                ArgSpec(
                    name="diarize",
                    description="Label who speaks when. A backend without "
                    "diarization uses the server's diarizer (list_components "
                    "diarizer), run before transcribing; refused only when that "
                    "diarizer is not installed.",
                    type="bool",
                    required=False,
                ),
                ArgSpec(
                    name="num_speakers",
                    description="How many speakers there are, if known; ignored, "
                    "with a warning, without diarize.",
                    type="int",
                    required=False,
                ),
                ArgSpec(
                    name="vocabulary",
                    description="Words and names to expect; ignored, with a "
                    "warning, by a backend that takes no vocabulary.",
                    type="list",
                    required=False,
                ),
                ArgSpec(
                    name="spans",
                    description="[[start, end], ...] in seconds, in time order "
                    "and not overlapping: transcribe only these stretches, each "
                    "on its own, e.g. those detect_speech found. Every segment "
                    "lies inside its span; times are still from the start of "
                    "the file. Default: the whole file.",
                    type="list",
                    required=False,
                ),
                ArgSpec(
                    name="outputs",
                    description="Files to write, of json, premiere, srt, vtt and "
                    "txt; json is always written. Default: all of them.",
                    type="list",
                    required=False,
                ),
                ArgSpec(
                    name="out_dir",
                    description="Absolute folder for the files; default: the "
                    "server's out_dir, else a folder per job beside its pipe.",
                    required=False,
                ),
            ],
        ),
        CommandSpec(
            name="align",
            reply="job_queued",
            description=(
                "Queue an audio or video file with its script, to time the words "
                "the caller already has instead of transcribing again. Answered "
                "at once with job_queued; the job's events follow (job_started "
                "with the aligner's name as backend, progress with stages "
                "decoding, transcribing (only for a file longer than the aligner "
                "takes at once, which is cut in the pauses the backend hears), "
                "aligning and writing, then one segment event per sentence in "
                "time order), ending with job_done, error or cancelled, as for "
                "transcribe. The words are the script's, spelling and "
                "punctuation kept; a piece that fails to align is listed in "
                "result.failed."
            ),
            args=[
                ArgSpec(
                    name="path",
                    description="Absolute path of the audio or video file: the "
                    "server's working directory is not the client's.",
                ),
                ArgSpec(
                    name="text",
                    description="The script; give this or text_path.",
                    required=False,
                ),
                ArgSpec(
                    name="text_path",
                    description="Absolute path of a UTF-8 file of the script, at "
                    "most 10 MB, read when the request arrives; give this or text.",
                    required=False,
                ),
                ArgSpec(
                    name="language",
                    description="Language code such as 'en'; default: the "
                    "aligner's own. Must be one the aligner supports.",
                    required=False,
                ),
                ArgSpec(
                    name="outputs",
                    description="Files to write, of json, premiere, srt, vtt and "
                    "txt; json is always written. Default: all of them.",
                    type="list",
                    required=False,
                ),
                ArgSpec(
                    name="out_dir",
                    description="Absolute folder for the files; default: the "
                    "server's out_dir, else a folder per job beside its pipe.",
                    required=False,
                ),
            ],
        ),
        CommandSpec(
            name="detect_speech",
            reply="job_queued",
            description=(
                "Queue an audio or video file to find where there is speech, "
                "with a voice activity detector and without transcribing. "
                "Answered at once with job_queued; the job's events follow "
                "(job_started with the detector's name as backend, progress with "
                "stages decoding and detecting), ending with job_done, error or "
                "cancelled. No file is written: job_done carries an empty files "
                "and result.{duration_s, spans, speech_s, warnings}, spans being "
                "[[start, end], ...] in seconds, which transcribe takes as its "
                "spans."
            ),
            args=[
                ArgSpec(
                    name="path",
                    description="Absolute path of the audio or video file: the "
                    "server's working directory is not the client's.",
                ),
                ArgSpec(
                    name="threshold",
                    description="Speech probability, 0 to 1, from which a moment "
                    "counts as speech; default 0.5.",
                    type="float",
                    required=False,
                ),
                ArgSpec(
                    name="min_silence_ms",
                    description="The shortest pause that separates two spans; "
                    "default 300.",
                    type="float",
                    required=False,
                ),
                ArgSpec(
                    name="min_speech_ms",
                    description="Spans shorter than this are dropped; default 100.",
                    type="float",
                    required=False,
                ),
                ArgSpec(
                    name="pad_ms",
                    description="Added to both ends of a span, but never past the "
                    "middle of the pause beside it; default 100.",
                    type="float",
                    required=False,
                ),
            ],
        ),
        CommandSpec(
            name="render",
            reply="rendered",
            description=(
                "Write the files again from a JSON transcript this server wrote, "
                "after editing a segment's text or to rename speakers. A segment "
                "whose text was edited gets its words rebuilt from the text, "
                "keeping the times of the words still there. Answered at once, "
                "without the job queue or the model, with rendered or error."
            ),
            args=[
                ArgSpec(
                    name="transcript",
                    description="Absolute path of the JSON transcript.",
                ),
                ArgSpec(
                    name="outputs",
                    description="Files to write, of json, premiere, srt, vtt and "
                    "txt; at least one.",
                    type="list",
                ),
                ArgSpec(
                    name="speaker_names",
                    description='{speaker id: name}, e.g. {"S1": "Ada"}; every '
                    "id must be one of the transcript's speakers.",
                    type="dict",
                    required=False,
                ),
                ArgSpec(
                    name="out_dir",
                    description="Absolute folder for the files; default: the "
                    "transcript's folder.",
                    required=False,
                ),
                ArgSpec(
                    name="overwrite",
                    description="Replace existing files, and save new speaker "
                    "names and rebuilt words in the transcript itself; default "
                    "false, which refuses an existing file.",
                    type="bool",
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
            name="segment",
            description=(
                "One final segment of the transcript. Segments come in time "
                "order; times are seconds from the start of the file."
            ),
            fields=[
                _JOB_ID,
                ArgSpec(
                    name="id",
                    description="Index of the segment, from 0 in time order.",
                    type="int",
                ),
                ArgSpec(name="start", description="Start in seconds.", type="float"),
                ArgSpec(name="end", description="End in seconds.", type="float"),
                ArgSpec(name="text", description="What was said."),
                ArgSpec(
                    name="language",
                    description="Language code of the segment; null if unknown.",
                    required=False,
                ),
                ArgSpec(
                    name="speaker",
                    description="Speaker id such as 'S1' (see result.speakers); "
                    "null without diarize.",
                    required=False,
                ),
                ArgSpec(
                    name="words",
                    description="[{word, start, end, confidence}], times in "
                    "seconds from the start of the file; confidence is null when "
                    "the backend does not give one.",
                    type="list",
                ),
            ],
        ),
        EventSpec(
            name="rendered",
            description="Response to render: the files are written.",
            fields=[
                ArgSpec(
                    name="files",
                    description="The absolute path of each file written, by "
                    "output name.",
                    type="dict",
                ),
                ArgSpec(
                    name="warnings",
                    description="What the request asked for that was not done, "
                    "e.g. speaker names not saved without overwrite.",
                    type="list",
                ),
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
                    "default_model, capabilities, languages}}, diarizer: {name: "
                    "{description, license, runtime, default_model}}}; an empty "
                    "languages list means any language. The diarizer labels "
                    "speakers for a backend without diarization.",
                )
            ],
        ),
    ],
)

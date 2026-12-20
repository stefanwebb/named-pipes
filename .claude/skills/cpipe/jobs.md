# Jobs: the queue shared by amt and stt-batch

`amt transcribe`, `stt-batch transcribe` and `stt-batch align` start jobs. A server runs its jobs one at a time, in the order they arrive. The examples use `stt-batch`; `amt` works the same way.

## How cpipe waits

- The server answers at once with `job_queued`. `cpipe` then waits for the job's last event and prints only that: `job_done` (with `files` and `result`), an error (`job_id` and `message`), or `cancelled`.
- The exit status is 0 only for `job_done`. A refused request, a failed job and a cancelled job all exit with 1.
- There is no time limit once the job is queued. `-t` bounds only the wait for `job_queued`.
- `-v` shows `job_queued`, `job_started`, `progress` and the job's other events on stderr.
- Warnings from `job_queued` (parts of the request that were ignored) go to stderr as `cpipe: warning: ...`.
- `-n` returns at once and the job still runs. Its id is not printed, so find it afterwards with `list_jobs`.

## A job outlives its client

A job keeps running when `cpipe` exits or is interrupted. Ctrl-C leaves it running and prints the command that stops it. Only `cancel`, or stopping the server, ends a job early.

For a long file, run the command in the background and check on it later:

```bash
cpipe stt-batch transcribe -j '{"path": "/abs/talk.mp4", "language": "en", "out_dir": "/abs/captions"}' > /tmp/talk.job 2>&1 &
cpipe stt-batch list_jobs
```

## Commands

```bash
cpipe stt-batch list_jobs                              # queued and running jobs, then finished ones, newest first
cpipe stt-batch get_job -j '{"job_id": "<hex>"}'       # one job, as JSON
cpipe stt-batch cancel  -j '{"job_id": "<hex>"}'       # cancel a queued or running job
```

- `list_jobs` prints a JSON list of job records, and `get_job` one record.
- Any client may cancel any job. A cancelled job leaves no files.
- `cancel` on an unknown or finished job prints `no queued or running job '<hex>'` and exits with 1.

## A job record

`get_job` and each `list_jobs` entry have the same fields:

| Field | Meaning |
|---|---|
| `job_id`, `pid`, `path` | The id, the client that sent it, the input file |
| `state` | `queued`, `running`, `done`, `failed` or `cancelled` |
| `position` | Place in the queue; `null` once finished |
| `stage`, `done_s`, `total_s` | The latest progress; `null` before any |
| `files`, `result` | As in `job_done`, for a `done` job; otherwise `null` |
| `message` | Why a `failed` job failed; otherwise `null` |

The server remembers its last 100 finished jobs, in memory only: they are forgotten when it stops. The files they wrote stay.

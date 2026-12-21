"""
cpipe — send a command to a ToolServer, like curl for pipes.

© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

import argparse
import json
import os
import sys
import threading
import time
from collections.abc import Callable

from named_pipes.errors import NamedPipesError, ServerNotFoundError
from named_pipes.interfaces import NO_REPLY
from named_pipes.interfaces.jobs import JOB_END_EVENTS
from named_pipes.paths import pipe_dir, tool_pipe_path
from named_pipes.tools.client import ToolClient
from named_pipes.utils import (
    get_version,
    install_hint,
    remove_stale_locks,
    scan_pipes,
)

# ---------------------------------------------------------------------------
# Discovery: --list, --pid, --clear
# ---------------------------------------------------------------------------


def _print_scan_result(root: str, result: dict, show_pids: bool) -> None:
    connected = result["connected"]
    orphaned = result["orphaned"]
    total = len(connected) + len(orphaned)

    if total == 0:
        print(f"No tool pipes found in {root!r}.")
        return

    print(f"{total} pipe(s): {len(connected)} connected, {len(orphaned)} orphaned.\n")

    if connected:
        print("Connected (open by a process):")
        for entry in connected:
            if show_pids and entry["pids"]:
                pids_str = ", ".join(str(p) for p in entry["pids"])
                print(f"  {entry['path']}  [pids: {pids_str}]")
            else:
                print(f"  {entry['path']}")
        print()

    if orphaned:
        print("Orphaned (no process has these open):")
        for path in orphaned:
            print(f"  {path}")
    else:
        print("No orphaned pipes found.")


def _list_pipes(root: str) -> None:
    """Print connected/orphaned pipes (fast O_WRONLY probe, no process scan)."""
    _print_scan_result(root, scan_pipes(root), show_pids=False)


def _pid_pipes(root: str) -> None:
    """Print connected pipes with PIDs and orphaned pipes (full process scan)."""
    print(f"Scanning {root!r} for tool pipes (this may take a moment)...", flush=True)
    _print_scan_result(root, scan_pipes(root, with_pids=True), show_pids=True)


def _clear_pipes(root: str) -> None:
    """Delete orphaned named pipes in *root*."""
    orphaned = scan_pipes(root)["orphaned"]
    remove_stale_locks(root)  # left by servers that were killed; never shown

    if not orphaned:
        print(f"No orphaned pipes found in {root!r}.")
        return

    deleted, failed = [], []
    for path in orphaned:
        try:
            os.remove(path)
            deleted.append(path)
        except OSError as exc:
            failed.append((path, exc))

    if deleted:
        print(f"Deleted {len(deleted)} orphaned pipe(s):")
        for path in deleted:
            print(f"  {path}")

    if failed:
        print(f"\nFailed to delete {len(failed)} pipe(s):", file=sys.stderr)
        for path, error in failed:
            print(f"  {path}: {error}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Catalogues: --stt-components, --tts-models
# ---------------------------------------------------------------------------


def _print_stt_components() -> None:
    from named_pipes.stt.pipeline.registry import catalogue

    titles = {
        "asr": "Streaming recognizers (--asr)",
        "vad": "Voice activity detectors (--vad)",
        "turn": "End-of-turn detectors (--turn)",
        "denoiser": "Denoisers, VAD/turn path (--denoiser)",
        "isolator": "Target-speaker isolators (--isolator)",
        "aec": "Echo cancellers (--aec)",
        "aligner": "Forced aligners (--aligner)",
    }
    for kind, entries in catalogue().items():
        print(titles.get(kind, kind))
        for name, spec in entries.items():
            lic = spec["license"] or "-"
            print(f"  {name:<18} {lic:<28} {spec['description']}")
            if spec["caution"]:
                print(f"  {'':<18} ! {spec['caution']}")
        print()


def _list_tts_models() -> None:
    """Print the TTS catalogue: alias, backend, licence, description."""
    from named_pipes.tts.catalog import DEFAULT_MODEL, list_models

    rows = [("MODEL", "BACKEND", "COMMERCIAL", "LICENCE", "DESCRIPTION")]
    for p in list_models():
        alias = p.alias + (" *" if p.alias == DEFAULT_MODEL else "")
        rows.append((alias, p.backend, p.commercial, p.license, p.description))
    widths = [max(len(r[i]) for r in rows) for i in range(4)]
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r[:4], widths)) + "  " + r[4])
    print(
        "\n* default. Any other Hugging Face id needs --allow-unvetted, and then "
        "runs through mlx-audio's loader.\n`cpipe --models tts` shows each "
        "model's pinned revision and whether it is vetted."
    )


def _print_models(server: str) -> int:
    """Print the model registry, or one server's part of it. Exit status."""
    from named_pipes import models
    from named_pipes.installed import installed

    if not _known_registry_server(server):
        return 1
    header = ("SERVER", "SLOT", "NAME", "STATUS", "INSTALLED", "REVISION", "MODEL")
    rows: list[tuple] = [(*header, "LICENCE")]
    for e in models.entries(server or None):
        pins = e.pinned
        revision = e.revision or (next(iter(pins.values())) if pins else "")
        rows.append(
            (
                e.server,
                e.slot,
                e.alias + (" *" if e.default else ""),
                e.status,
                _INSTALLED_WORDS[installed(e).state],
                revision[:10] or "-",
                e.model or "-",
                e.license or "-",
            )
        )
    _print_table(rows)
    print(
        "\n* default. A server loads only what is listed here, unless started "
        "with --allow-unvetted\n(the chat server only warns). vetted: the vetting "
        "suite ran on the pinned revision;\nexperimental: listed, not vetted; "
        "builtin: no weights.\nINSTALLED: yes, the pinned weights are on this "
        "machine; other rev, another revision is and\nthe pinned one would be "
        "downloaded; ?, cannot tell. `cpipe --installed` lists what is here."
    )
    return 0


#: How ``--models`` words each ``named_pipes.installed`` state.
_INSTALLED_WORDS = {
    "yes": "yes",
    "other revision": "other rev",
    "no": "no",
    "unknown": "?",
    "none": "-",
}


def _print_table(rows: list[tuple]) -> None:
    """Print *rows* in columns; the last column is not padded."""
    last = len(rows[0]) - 1
    widths = [max(len(r[i]) for r in rows) for i in range(last)]
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r[:last], widths)) + "  " + r[last])


def _print_installed(server: str) -> int:
    """Print the listed models whose weights are on this machine. Exit status."""
    from named_pipes import installed as on_disk
    from named_pipes import models
    from named_pipes.paths import downloads_dir

    if not _known_registry_server(server):
        return 1
    rows = [("SERVER", "SLOT", "NAME", "STATUS", "SIZE", "IN", "MODEL")]
    found = []
    other_revision = False
    for e in models.entries(server or None):
        state = on_disk.installed(e)
        if not state.on_disk:
            continue
        found.append(state)
        size = on_disk.human_size(state.size)
        if state.state == "other revision":
            size, other_revision = "other rev", True
        model = e.model or "-"
        if state.where == "package":
            model = state.detail  # the packages and their versions
        rows.append((e.server, e.slot, e.alias, e.status, size, state.where, model))
    if not found:
        where = f" for the {server} server" if server else ""
        print(f"No model the registry lists{where} is on this machine.")
    else:
        _print_table(rows)
        here = [f for f in found if f.state == "yes"]
        elsewhere = len(found) - len(here)
        total = on_disk.human_size(on_disk.total_size(here))
        print(
            f"\n{len(here)} installed"
            + (f", {elsewhere} at another revision" if elsewhere else "")
            + f"; {total} on disk (a shared file counted once)."
        )
    if other_revision:
        print(
            "other rev: the repository is cached, but not at the revision the "
            "registry pins; a server\nwould download the pinned one first."
        )
    print(
        f"hub: the Hugging Face cache, {on_disk.hub_cache()}\n"
        f"downloads: {downloads_dir()}\n"
        f"package: inside a pip package of this Python environment ({sys.prefix})"
    )
    return 0


def _known_registry_server(server: str) -> bool:
    """Whether the model registry has *server* (or none was named); say so if not."""
    from named_pipes import models

    known = models.servers()
    if not server or server in known:
        return True
    print(
        f"cpipe: the model registry has no server {server!r} "
        f"(it lists: {', '.join(known)})",
        file=sys.stderr,
    )
    return False


# ---------------------------------------------------------------------------
# Serving: --serve
# ---------------------------------------------------------------------------

_SERVE_CHOICES = ("chat", "tts", "stt", "amt", "stt-batch")
#: STT pipeline components that have a flag of their own with --serve stt.
_STT_COMPONENT_FLAGS = ("asr", "vad", "turn", "denoiser", "isolator", "aec")


def _make_server(
    kind: str,
    *,
    verbose: bool,
    align: bool,
    tts_model: str | None,
    tts_voice: str | None,
    isolate: bool,
    no_speakers: bool,
    stt_overrides: dict | None,
    chat_overrides: dict | None,
    amt_backend: str | None,
    stt_batch_backend: str | None = None,
    allow_unvetted: bool = False,
    stt_batch_model: str | None = None,
    stt_batch_overrides: dict | None = None,
):
    """Build the server of type *kind* from the command line's settings.

    The server's packages are imported here, not at the top: they are
    optional extras, and a missing one is reported as an install hint.
    *allow_unvetted* lets the server load a model the model registry does
    not list; the chat server needs no leave.
    """
    # Only when asked for: a JSON config's own allow_unvetted is left alone.
    unvetted: dict = {"allow_unvetted": True} if allow_unvetted else {}
    if kind == "chat":
        from named_pipes.chat import ChatConfig, ChatServer

        return ChatServer(ChatConfig(**{"verbose": verbose, **(chat_overrides or {})}))
    if kind == "tts":
        from named_pipes.tts import TTSConfig, TTSServer

        tts_kwargs: dict = {"verbose": verbose, "isolate": isolate, **unvetted}
        if tts_model:
            tts_kwargs["model"] = tts_model
        if tts_voice:
            tts_kwargs["voice"] = tts_voice
        if no_speakers:
            tts_kwargs["play_audio"] = False
        return TTSServer(TTSConfig(**tts_kwargs))
    if kind == "stt":
        from named_pipes.stt import STTConfig, STTServer

        return STTServer(
            STTConfig(
                **{
                    "verbose": verbose,
                    "align": align,
                    **(stt_overrides or {}),
                    **unvetted,
                }
            )
        )
    if kind == "amt":
        from named_pipes.amt import AMTConfig, AMTServer

        amt_kwargs: dict = {"verbose": verbose, **unvetted}
        if amt_backend:
            amt_kwargs["backend"] = amt_backend
        return AMTServer(AMTConfig(**amt_kwargs))
    if kind == "stt-batch":
        from named_pipes.stt_batch import STTBatchConfig, STTBatchServer

        stt_batch_kwargs: dict = {
            "verbose": verbose,
            **(stt_batch_overrides or {}),
            **unvetted,
        }
        if stt_batch_backend:
            stt_batch_kwargs["backend"] = stt_batch_backend
        if stt_batch_model:
            stt_batch_kwargs["model"] = stt_batch_model
            if "backend" not in stt_batch_kwargs:
                # A model the registry lists says which backend loads it.
                from named_pipes import models

                listed = models.find("stt-batch", "model", stt_batch_model)
                if listed is not None and listed.backends:
                    stt_batch_kwargs["backend"] = listed.backends[0]
        return STTBatchServer(STTBatchConfig(**stt_batch_kwargs))
    raise ValueError(f"unknown server type {kind!r}")


def _serve(
    kind: str,
    verbose: bool = False,
    align: bool = False,
    tts_model: str | None = None,
    tts_voice: str | None = None,
    isolate: bool = False,
    no_speakers: bool = False,
    stt_overrides: dict | None = None,
    chat_overrides: dict | None = None,
    amt_backend: str | None = None,
    stt_batch_backend: str | None = None,
    allow_unvetted: bool = False,
    stt_batch_model: str | None = None,
    stt_batch_overrides: dict | None = None,
) -> None:
    """Launch a server and block until it stops; exit non-zero if it failed."""
    from named_pipes.tools import launch

    status = launch.start(
        lambda: _make_server(
            kind,
            verbose=verbose,
            align=align,
            tts_model=tts_model,
            tts_voice=tts_voice,
            isolate=isolate,
            no_speakers=no_speakers,
            stt_overrides=stt_overrides,
            chat_overrides=chat_overrides,
            amt_backend=amt_backend,
            stt_batch_backend=stt_batch_backend,
            allow_unvetted=allow_unvetted,
            stt_batch_model=stt_batch_model,
            stt_batch_overrides=stt_batch_overrides,
        ),
        kind.upper(),
    )
    if status:
        sys.exit(status)  # the server has already printed why


def _json_object(text: str | None, flag: str) -> dict:
    """Parse the JSON object given to *flag*; exit with a message if it is not one."""
    if not text:
        return {}
    try:
        value = json.loads(text)
        if not isinstance(value, dict):
            raise TypeError("the value must be a JSON object")
    except (json.JSONDecodeError, TypeError) as exc:
        sys.exit(f"cpipe: invalid {flag} value: {exc}")
    return value


def _run_serve(args: argparse.Namespace) -> None:
    overrides = {
        key: getattr(args, key) for key in _STT_COMPONENT_FLAGS if getattr(args, key)
    }
    if args.aligner:
        overrides["aligner"] = args.aligner
    overrides.update(_json_object(args.stt_json, "--stt-json"))
    try:
        _serve(
            args.serve,
            verbose=args.verbose,
            align=args.align or bool(args.aligner),
            tts_model=args.tts_model,
            tts_voice=args.tts_voice,
            isolate=args.isolate,
            no_speakers=args.no_speakers,
            stt_overrides=overrides,
            chat_overrides=_json_object(args.chat_json, "--chat-json") or None,
            amt_backend=args.amt_backend,
            stt_batch_backend=args.stt_batch_backend,
            allow_unvetted=args.allow_unvetted,
            stt_batch_model=args.stt_batch_model,
            stt_batch_overrides=_json_object(args.stt_batch_json, "--stt-batch-json")
            or None,
        )
    except ModuleNotFoundError as exc:
        # A server's packages are optional extras; say which one is missing.
        hint = install_hint(exc, args.serve)
        if hint is None:
            raise
        sys.exit(f"cpipe: {hint}")


# ---------------------------------------------------------------------------
# Sending one command: cpipe PIPE CMD [DATA]
# ---------------------------------------------------------------------------


def _reply_event(cmd: str) -> str | None:
    """The event that answers *cmd*, from the registered interfaces.

    ``NO_REPLY`` for a command that is not answered; ``None`` when the command
    is not in any registered interface (a custom server) or two interfaces
    disagree about it.
    """
    from named_pipes.registry import INTERFACES

    declared = {
        spec.reply
        for interface in INTERFACES.values()
        for spec in interface.commands
        if spec.name == cmd.lower() and spec.reply is not None
    }
    return declared.pop() if len(declared) == 1 else None


def _job_end_events(cmd: str) -> frozenset[str]:
    """The events that end the job *cmd* starts, from the registered interfaces.

    A command's own ``ends_with`` comes first; a command answered with
    ``job_queued`` otherwise ends with one of the ``jobs`` interface's
    ``JOB_END_EVENTS``. Empty for a command that starts no job, is not in
    any registered interface, or that two interfaces disagree about.
    """
    from named_pipes.registry import INTERFACES

    declared = {
        frozenset(spec.ends_with)
        for interface in INTERFACES.values()
        for spec in interface.commands
        if spec.name == cmd.lower() and spec.ends_with
    }
    if declared:
        return declared.pop() if len(declared) == 1 else frozenset()
    if _reply_event(cmd) == "job_queued":
        return frozenset(JOB_END_EVENTS)
    return frozenset()


def _short(msg: dict) -> str:
    """*msg* in one short line for ``-v``: its name and payload, no note rows."""
    payload = {k: v for k, v in msg.items() if k not in ("event", "req_id")}
    if msg.get("event") == "notes":
        payload.pop("columns", None)
        if isinstance(payload.get("rows"), list):
            payload["rows"] = len(payload["rows"])
    return f"<- {msg.get('event')} {json.dumps(payload)}"


class _CpipeClient(ToolClient):
    """Single-shot client: connects, sends one command, prints the response.

    A server also broadcasts to every subscriber (``state_changed``,
    transcripts, playback), so the first event to arrive need not be the
    answer. *reply* names the event that is; other events are then ignored.
    Without it, any event but ``state_changed`` counts as the answer, and a
    state change is kept in :attr:`last_state` in case nothing else comes.

    A command with *job_ends* starts a job: its reply carries a ``job_id``,
    and the answer printed is the job's last event, one of *job_ends*. The
    job's other events go to *log*, in short form.

    :attr:`failed` says whether the answer was a failure: an ``error`` event,
    or a job that ended ``cancelled``.
    """

    def __init__(
        self,
        pipe_path: str,
        reply: str | None = None,
        job_ends: frozenset[str] = frozenset(),
        log: Callable[[str], None] | None = None,
    ):
        super().__init__(os.path.basename(pipe_path), pipe_path=pipe_path)
        self.reply = reply
        self.job_ends = job_ends
        self._log = log or (lambda msg: None)
        self.last_state: dict | None = None
        self.response_received = threading.Event()
        #: The answer was an ``error``, or the job was cancelled: it did not
        #: do what was asked. Read once ``response_received`` is set.
        self.failed = False
        #: The job's id, once the reply has brought it.
        self.job_id: str | None = None
        #: Set when the job is queued, or the command answered without one.
        self.queued = threading.Event()
        #: When the last streamed chunk arrived (monotonic); None before the first.
        self.last_chunk: float | None = None
        self.on_any(self._on_event)

    def _on_job_event(self, msg: dict) -> None:
        event = msg.get("event")
        if self.job_id is None:
            if event == "error" and "job_id" not in msg:  # refused
                self._print_answer(msg)
            elif event == self.reply:
                job_id = msg.get("job_id")
                if not isinstance(job_id, str):
                    self._print_answer(msg)  # no job to wait for
                    return
                self.job_id = job_id
                self._log(_short(msg))
                for warning in msg.get("warnings") or []:
                    print(f"cpipe: warning: {warning}", file=sys.stderr)
                self.queued.set()
            return
        if msg.get("job_id") != self.job_id:
            return  # another job's event, or a broadcast
        if event in self.job_ends:
            # A job someone cancelled leaves no files, as a failed one.
            self._print_answer(msg, failed=event == "cancelled")
        else:
            self._log(_short(msg))

    def _print_answer(self, msg: dict, failed: bool = False) -> None:
        """Print a one-shot answer and stop waiting.

        An ``error`` event is a failure; *failed* marks any other answer as one.
        """
        if "event" in msg:
            # The payload is every field but the event's name and the
            # request id cpipe never sent.
            payload = {k: v for k, v in msg.items() if k not in ("event", "req_id")}
            if len(payload) == 0:
                print(msg["event"])
            elif len(payload) == 1:
                # Text as it is, to read; anything else as JSON, to parse.
                value = next(iter(payload.values()))
                print(value if isinstance(value, str) else json.dumps(value))
            else:
                print(json.dumps(payload))
        else:
            print(json.dumps(msg))  # unknown format — dump raw JSON

        self.failed = failed or msg.get("event") == "error"
        self.queued.set()
        self.response_received.set()

    def _is_answer(self, msg: dict) -> bool:
        event = msg.get("event")
        if event is None or event == "error":
            return True  # not an event at all, or the command failed
        if self.reply:
            return event == self.reply
        if event == "state_changed":
            self.last_state = msg
            return False
        return True

    def _on_event(self, msg: dict) -> None:
        if self.job_ends:
            self._on_job_event(msg)
            return
        if not self._is_answer(msg):
            return

        # --- streaming (token events with done flag) ---
        # End sentinel: {"event": "token", "text": "", "done": true}
        if msg.get("done") is True:
            print()  # newline after streamed tokens
            self.response_received.set()
            return

        # In-flight chunk: {"event": "token", "text": "<chunk>", "done": false}
        if "done" in msg:
            self.last_chunk = time.monotonic()
            print(msg.get("text", ""), end="", flush=True)
            return

        # --- one-shot event responses ---
        self._print_answer(msg)

    def wait_for_job(self, timeout: float) -> bool:
        """Wait up to *timeout* for the job to be queued, then for its end.

        False if neither the job nor an answer came in time. Once queued,
        the job may take as long as it takes.
        """
        if not self.queued.wait(timeout):
            return False
        while not self.response_received.wait(0.5):  # short: Ctrl-C stays prompt
            pass
        return True

    def wait_for_response(self, timeout: float) -> bool:
        """Wait for the answer; a stream may take as long as it keeps coming.

        False if *timeout* seconds pass with no answer and no new chunk.
        """
        while not self.response_received.wait(timeout):
            last = self.last_chunk
            if last is None or time.monotonic() - last >= timeout:
                return False
        return True


def _resolve_pipe(pipe: str) -> str:
    """The pipe path for *pipe*: a bare tool name (``chat``) or a path."""
    return pipe if "/" in pipe else tool_pipe_path(pipe)


def _request_fields(args: argparse.Namespace) -> dict:
    """The fields of the command to send, beyond ``pid`` and ``cmd``."""
    fields: dict = {}
    raw_data = args.data or args.data_opt  # positional wins over -d
    if raw_data is not None:
        try:
            fields["data"] = json.loads(raw_data)
        except json.JSONDecodeError:
            fields["data"] = raw_data
    fields.update(_json_object(args.json, "--json"))
    return fields


def _run_command(args: argparse.Namespace) -> int:
    """Send ``args.cmd`` to ``args.pipe`` and print the answer. Exit status.

    0 when the command was answered, 1 when the answer was a failure (an
    ``error`` event, a cancelled job), the server was not found or nothing
    answered in time.
    """
    pipe = _resolve_pipe(args.pipe)
    fields = _request_fields(args)
    reply = _reply_event(args.cmd)
    job_ends = _job_end_events(args.cmd)

    def log(msg: str) -> None:
        if args.verbose:
            print(f"[cpipe] {msg}", file=sys.stderr)

    try:
        client = _CpipeClient(pipe, reply, job_ends, log)
    except ServerNotFoundError:
        print(f"cpipe: pipe not found: {pipe}", file=sys.stderr)
        print(
            f"cpipe: is the server running?  (expected FIFO at {pipe})",
            file=sys.stderr,
        )
        return 1

    subscribed = False
    try:
        client.listen()
        if not args.no_subscribe:
            log("-> subscribe")
            if not client.subscribe(timeout=args.timeout):
                print(
                    "cpipe: timed out waiting for subscribe acknowledgement",
                    file=sys.stderr,
                )
                return 1
            subscribed = True
            log("subscribed")

        log(f"-> {json.dumps({'cmd': args.cmd, **fields})}")
        client.send_command(args.cmd, **fields)

        # A command its interface declares unanswered has nothing to wait for.
        if args.no_wait or reply == NO_REPLY:
            return 0
        if job_ends:
            # -t bounds the wait for the job to be queued, not the job.
            try:
                ended = client.wait_for_job(args.timeout)
            except KeyboardInterrupt:
                # The job outlives cpipe: say how to stop it.
                job_id = client.job_id
                if job_id is not None and not client.response_received.is_set():
                    cancel = json.dumps({"job_id": job_id})
                    print(
                        f"\ncpipe: job {job_id} is still running; to stop it: "
                        f"cpipe {args.pipe} cancel -j '{cancel}'",
                        file=sys.stderr,
                    )
                raise
            if ended:
                return 1 if client.failed else 0
            print("\ncpipe: timed out waiting for response", file=sys.stderr)
            return 1
        if client.wait_for_response(args.timeout):
            return 1 if client.failed else 0
        if client.last_state is not None and client.last_chunk is None:
            # An undeclared command answered only by a state change.
            print(client.last_state.get("state", ""))
            return 0
        print("\ncpipe: timed out waiting for response", file=sys.stderr)
        return 1
    finally:
        if subscribed:
            try:
                client.unsubscribe()
            except OSError:
                pass  # the server may have exited already (e.g. after "stop")
        client.close()


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

_EPILOG = """\
Examples:
  cpipe --serve chat                           start the chat server with defaults
  cpipe --serve tts                            start the TTS server with defaults
  cpipe --serve tts --tts-model phonon         TTS with another model (see --tts-models)
  cpipe --tts-models                           list TTS models and their licences
  cpipe --models                               list the model registry: what each server
                                               may load, pinned revisions, vetted or not
  cpipe --models stt-batch                     ... for one server
  cpipe --installed                            list the models that are on this machine,
                                               with their size and where they are kept
  cpipe --serve tts --tts-model ORG/NAME --allow-unvetted
                                               load a model the registry does not list
  cpipe tts speak -d "Hello there."            speak a sentence
  cpipe tts cancel --no-wait                   stop speaking (barge-in)
  cpipe --serve stt                            start the STT server with defaults
  cpipe --serve stt --align                    start STT with per-word timestamps
  cpipe --serve stt --aligner ctc-en           ... aligned by wav2vec2 CTC (CPU)
  cpipe --serve stt --asr nemotron-en --turn smart-turn --denoiser gtcrn
                                               STT with a custom voice pipeline
  cpipe --serve stt --aec kalman               STT that cancels the TTS server's echo
  cpipe --stt-components                       list STT pipeline components
  cpipe stt set_pipeline -j '{"vad":"ten"}'    swap a component on a running server
  cpipe --serve amt                            start the audio-to-MIDI server (Dettato backend)
  cpipe --serve amt --amt-backend stub         ... with the stub backend (no model)
  cpipe amt transcribe -j '{"path": "/abs/song.wav"}'
                                               transcribe a file; waits, prints job_done
                                               (files.midi); the job outlives Ctrl-C
  cpipe amt list_jobs                          list queued, running and finished jobs
  cpipe amt get_job -j '{"job_id": "ID"}'      one job: its state, files and result
  cpipe --serve stt-batch                      start the file transcription server
                                               (Cohere Transcribe on macOS, stub elsewhere)
  cpipe --serve stt-batch --stt-batch-model qwen3-asr-0.6b
                                               ... with another listed model
                                               (see --models stt-batch)
  cpipe stt-batch transcribe -j '{"path": "/abs/talk.mp4", "outputs": ["premiere", "srt"]}'
                                               transcribe a file; waits, prints job_done
                                               (files.json, files.premiere, files.srt)
  cpipe --list                                 list tool pipes (tool-*) under /tmp
  cpipe --list /var/tmp                        list tool pipes under /var/tmp
  cpipe --pid                                  list tool pipes with PIDs under /tmp
  cpipe --pid /var/tmp                         list tool pipes with PIDs under /var/tmp
  cpipe --clear                                delete orphaned tool pipes under /tmp
  cpipe --clear /var/tmp                       delete orphaned tool pipes under /var/tmp
  cpipe chat get_description                   get tool description
  cpipe /tmp/tool-chat get_help                get help text
  cpipe chat get_state                         get current state
  cpipe chat stop                              shut down the server
  cpipe chat ping                              send a custom command
  cpipe chat greet -d Alice                    send data with a command
  cpipe chat chat -j '{"messages":[...]}'      merge extra JSON fields

Output: an answer with no fields prints the event's name, one text field
prints the text, and anything else prints as JSON.

Exit status: 0 when the command was answered; 1 when the server answered
with an error, a job failed or was cancelled, the server was not found or
nothing answered in time; 130 on Ctrl-C.
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cpipe",
        description="Send a command to a ToolServer (like curl for pipes).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_EPILOG,
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {get_version()}"
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="print sent messages and status to stderr; with --serve, log the "
        "server's commands and events",
    )

    send = parser.add_argument_group("sending a command")
    send.add_argument(
        "pipe",
        metavar="PIPE",
        nargs="?",
        help="bare tool name (chat) or pipe path (/tmp/tool-chat)",
    )
    send.add_argument(
        "cmd",
        metavar="CMD",
        nargs="?",
        help="command to send (e.g. get_description, get_help, ping)",
    )
    send.add_argument(
        "data",
        metavar="DATA",
        nargs="?",
        help="optional data payload (JSON value or plain text)",
    )
    send.add_argument(
        "-d",
        "--data",
        dest="data_opt",
        metavar="DATA",
        help="data payload (alternative to positional DATA)",
    )
    send.add_argument(
        "-j",
        "--json",
        metavar="JSON",
        help="extra JSON object fields to merge into the request",
    )
    send.add_argument(
        "-t",
        "--timeout",
        type=float,
        default=5.0,
        metavar="SECS",
        help="response timeout in seconds (default: 5.0)",
    )
    send.add_argument(
        "-n",
        "--no-wait",
        action="store_true",
        help="fire-and-forget: send without waiting for a response",
    )
    send.add_argument(
        "--no-subscribe",
        action="store_true",
        help="skip the subscribe/unsubscribe handshake",
    )
    # Accepted and ignored: every pipe speaks the tool protocol now.
    send.add_argument("--tool", action="store_true", help=argparse.SUPPRESS)

    serve = parser.add_argument_group("serving")
    serve.add_argument(
        "--serve",
        metavar="TYPE",
        choices=_SERVE_CHOICES,
        help="start a server with default config: chat, tts, stt, amt, or stt-batch",
    )
    serve.add_argument(
        "--allow-unvetted",
        action="store_true",
        help="with --serve: let the server load a model the model registry "
        "does not list (see --models); the chat server needs no leave",
    )
    serve.add_argument(
        "--chat-json",
        metavar="JSON",
        help="with --serve chat: extra ChatConfig fields as a JSON object, e.g. "
        '\'{"template_kwargs": {"enable_thinking": false}}\'',
    )
    serve.add_argument(
        "--tts-model",
        metavar="MODEL",
        help="with --serve tts: catalogue alias (kokoro, phonon, pocket, qwen3-tts, …) or Hugging Face id",
    )
    serve.add_argument(
        "--tts-voice", metavar="VOICE", help="with --serve tts: default voice"
    )
    serve.add_argument(
        "--isolate",
        action="store_true",
        help="with --serve tts: run the model in a child process",
    )
    serve.add_argument(
        "--no-speakers",
        action="store_true",
        help="with --serve tts: do not play audio locally (clients can take PCM via set_output)",
    )
    serve.add_argument(
        "--align",
        action="store_true",
        help="with --serve stt: attach per-word forced-alignment timestamps to speech events",
    )
    serve.add_argument(
        "--aligner",
        metavar="NAME",
        help="with --serve stt: forced aligner for --align (qwen3, qwen3-8bit, ctc-en, "
        "mms; see --stt-components); implies --align",
    )
    for flag, kind in (
        ("--asr", "streaming recognizer"),
        ("--vad", "voice activity detector"),
        ("--turn", "end-of-turn detector"),
        ("--denoiser", "denoiser for the VAD/turn path"),
        ("--isolator", "target-speaker isolator"),
        ("--aec", "echo canceller, removes the TTS server's voice from the microphone"),
    ):
        serve.add_argument(
            flag,
            metavar="NAME",
            help=f"with --serve stt: {kind} (see --stt-components)",
        )
    serve.add_argument(
        "--stt-json",
        metavar="JSON",
        help="with --serve stt: extra STTConfig fields as a JSON object",
    )
    serve.add_argument(
        "--amt-backend",
        metavar="NAME",
        help="with --serve amt: transcription backend (default dettato)",
    )
    serve.add_argument(
        "--stt-batch-backend",
        metavar="NAME",
        help=(
            "with --serve stt-batch: transcription backend: parakeet, mlx_audio "
            "or stub (default: mlx_audio on macOS, stub elsewhere)"
        ),
    )
    serve.add_argument(
        "--stt-batch-model",
        metavar="NAME",
        help=(
            "with --serve stt-batch: the model, by its name in the model "
            "registry (see --models stt-batch) or its repository; its backend "
            "is chosen for it unless --stt-batch-backend says"
        ),
    )
    serve.add_argument(
        "--stt-batch-json",
        metavar="JSON",
        help=(
            "with --serve stt-batch: extra STTBatchConfig fields as a JSON "
            'object, e.g. \'{"aligner": "mms", "out_dir": "/abs/captions"}\''
        ),
    )

    find = parser.add_argument_group("discovery and catalogues")
    find.add_argument(
        "--list",
        metavar="DIR",
        nargs="?",
        const="",
        help="list tool pipes (tool-*) in DIR (default: the pipe directory); fast, no process scan",
    )
    find.add_argument(
        "--pid",
        metavar="DIR",
        nargs="?",
        const="",
        help="list tool pipes with PIDs in DIR; slower, full process scan",
    )
    find.add_argument(
        "--clear",
        metavar="DIR",
        nargs="?",
        const="",
        help="delete orphaned tool pipes (tool-*) in DIR",
    )
    find.add_argument(
        "--installed",
        metavar="SERVER",
        nargs="?",
        const="",
        help="list the models of the registry whose weights are on this "
        "machine, with their size and where they are kept; SERVER lists one "
        "server's",
    )
    find.add_argument(
        "--stt-components",
        action="store_true",
        help="list STT pipeline components (recognizers, VADs, turn detectors, denoisers, isolators, echo cancellers)",
    )
    find.add_argument(
        "--tts-models",
        action="store_true",
        help="list the TTS model catalogue and exit",
    )
    find.add_argument(
        "--models",
        metavar="SERVER",
        nargs="?",
        const="",
        help="list the model registry: every model and component a server may "
        "load, with its pinned revision, licence, whether it is vetted and "
        "whether it is installed; "
        "SERVER (chat, tts, stt, stt-batch, amt, ardy) lists one server's",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    # Standalone modes — PIPE and CMD are not required.
    if args.stt_components:
        _print_stt_components()
    elif args.serve is not None:
        _run_serve(args)
    elif args.tts_models:
        _list_tts_models()
    elif args.models is not None:
        status = _print_models(args.models)
        if status:
            sys.exit(status)
    elif args.installed is not None:
        status = _print_installed(args.installed)
        if status:
            sys.exit(status)
    elif args.list is not None:
        _list_pipes(args.list or pipe_dir())
    elif args.pid is not None:
        _pid_pipes(args.pid or pipe_dir())
    elif args.clear is not None:
        _clear_pipes(args.clear or pipe_dir())
    elif not args.pipe or not args.cmd:
        from named_pipes.app.tui import TuiApp

        TuiApp().run()
    else:
        try:
            status = _run_command(args)
        except (NamedPipesError, OSError) as exc:
            print(f"cpipe: {exc}", file=sys.stderr)
            status = 1
        except KeyboardInterrupt:
            print("\ncpipe: interrupted", file=sys.stderr)
            status = 130
        if status:
            sys.exit(status)


if __name__ == "__main__":
    main()

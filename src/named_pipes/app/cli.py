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

from named_pipes.interfaces import NO_REPLY
from named_pipes.pipes.text import Role, TextNamedPipe
from named_pipes.utils import get_version, install_hint, scan_pipes


def _filter_tool_pipes(result: dict) -> dict:
    """Keep only pipes whose basename starts with 'tool-' (tool-* convention)."""
    return {
        "connected": [
            e
            for e in result["connected"]
            if os.path.basename(e["path"]).startswith("tool-")
        ],
        "orphaned": [
            p for p in result["orphaned"] if os.path.basename(p).startswith("tool-")
        ],
    }


def _print_scan_result(root: str, result: dict, show_pids: bool) -> None:
    connected = result["connected"]
    orphaned = result["orphaned"]
    total = len(connected) + len(orphaned)

    if total == 0:
        print(f"No tool pipes found under {root!r}.")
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


def _list_pipes(root: str = "/tmp") -> None:
    """Print connected/orphaned pipes (fast O_WRONLY probe, no process scan)."""
    _print_scan_result(root, _filter_tool_pipes(scan_pipes(root)), show_pids=False)


def _pid_pipes(root: str = "/tmp") -> None:
    """Print connected pipes with PIDs and orphaned pipes (full process scan)."""
    print(f"Scanning {root!r} for tool pipes (this may take a moment)...", flush=True)
    _print_scan_result(
        root, _filter_tool_pipes(scan_pipes(root, with_pids=True)), show_pids=True
    )


def _clear_pipes(root: str = "/tmp") -> None:
    """Delete orphaned named pipes under *root*."""
    result = _filter_tool_pipes(scan_pipes(root))
    orphaned = result["orphaned"]

    if not orphaned:
        print(f"No orphaned pipes found under {root!r}.")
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
        for path, exc in failed:
            print(f"  {path}: {exc}", file=sys.stderr)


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


class _CpipeClient(TextNamedPipe):
    """Single-shot client: connects, sends one command, prints the response.

    A server also broadcasts to every subscriber (``state_changed``,
    transcripts, playback), so the first event to arrive need not be the
    answer. *reply* names the event that is; other events are then ignored.
    Without it, any event but ``state_changed`` counts as the answer, and a
    state change is kept in :attr:`last_state` in case nothing else comes.
    """

    def __init__(self, pipe_name: str, reply: str | None = None):
        super().__init__(pipe_name, Role.CLIENT)
        self.reply = reply
        self.last_state: dict | None = None
        self.subscribed = threading.Event()
        self.response_received = threading.Event()
        self.streaming = threading.Event()  # set on first streamed chunk

    def _is_answer(self, msg: dict) -> bool:
        event = msg.get("event")
        if event is None or event == "error":
            return True  # basic protocol, or the command failed
        if self.reply:
            return event == self.reply
        if event == "state_changed":
            self.last_state = msg
            return False
        return True

    def msg_handler_fn(self, msg: dict, pid: int | None):
        # --- subscribe acknowledgements ---
        # Tool protocol: {"event": "subscribed"}
        if msg.get("event") == "subscribed":
            self.subscribed.set()
            return

        # Basic protocol: {"cmd": "SUBSCRIBED", ...}
        if msg.get("cmd", "").upper() == "SUBSCRIBED":
            self.subscribed.set()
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
            self.streaming.set()
            print(msg.get("text", ""), end="", flush=True)
            return

        # --- one-shot event responses ---
        if "event" in msg:
            # Extract payload: all fields except "event"
            payload = {k: v for k, v in msg.items() if k != "event"}
            if len(payload) == 0:
                print(msg["event"])
            elif len(payload) == 1:
                print(next(iter(payload.values())))
            else:
                print(json.dumps(payload))
        elif "cmd" in msg:
            # Basic protocol response: {"cmd": "PONG", "data": "...", "pid": ...}
            cmd = msg["cmd"]
            data = msg.get("data", "")
            print(f"{cmd}: {data}" if data else cmd)
        else:
            # Unknown format — dump raw JSON
            print(json.dumps(msg))

        self.response_received.set()


def _resolve_pipe(pipe: str) -> tuple[str, bool]:
    """Return (absolute_pipe_path, is_tool_protocol).

    Rules:
    - Bare name (no slash), e.g. "chat"   → /tmp/tool-chat  (tool protocol)
    - Path starting with /tmp/tool-        → tool protocol
    - Any other absolute path              → basic protocol
    """
    if "/" not in pipe:
        return f"/tmp/tool-{pipe}", True
    last_component = pipe.rstrip("/").rsplit("/", 1)[-1]
    return pipe, last_component.startswith("tool-")


_SERVE_CHOICES = ("chat", "tts", "stt")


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
) -> None:
    """Launch a server with default config and block until interrupted."""
    if kind == "chat":
        from named_pipes.chat import ChatConfig, ChatServer

        cls = lambda: ChatServer(ChatConfig(verbose=verbose, **(chat_overrides or {})))
        pipe_path = "/tmp/tool-chat"
    elif kind == "tts":
        from named_pipes.tts import TTSConfig, TTSServer

        tts_kwargs = {"verbose": verbose, "isolate": isolate}
        if tts_model:
            tts_kwargs["model"] = tts_model
        if tts_voice:
            tts_kwargs["voice"] = tts_voice
        if no_speakers:
            tts_kwargs["play_audio"] = False
        cls = lambda: TTSServer(TTSConfig(**tts_kwargs))
        pipe_path = "/tmp/tool-tts"
    elif kind == "stt":
        from named_pipes.stt import STTConfig, STTServer

        cls = lambda: STTServer(
            STTConfig(verbose=verbose, align=align, **(stt_overrides or {}))
        )
        pipe_path = "/tmp/tool-stt"
    else:
        print(f"cpipe: unknown server type {kind!r}", file=sys.stderr)
        sys.exit(1)

    failed = None
    try:
        with cls() as ch:
            done = ch.listen()
            if not done.is_set():  # a server that has already stopped is not listening
                print(f"{kind.upper()} server listening on {pipe_path} ...")
            done.wait()
            # A chat server stops by itself when its model cannot be loaded.
            failed = getattr(ch, "load_error", None)
    except KeyboardInterrupt:
        print(f"\n{kind.upper()} server shutting down.")
    if failed:
        sys.exit(1)  # the server has already printed why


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
    print("\n* default. Any other Hugging Face id runs through mlx-audio's loader.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="cpipe",
        description="Send a command to a ToolServer (like curl for pipes).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  cpipe --serve chat                           start the chat server with defaults
  cpipe --serve tts                            start the TTS server with defaults
  cpipe --serve tts --tts-model phonon         TTS with another model (see --tts-models)
  cpipe --tts-models                           list TTS models and their licences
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
""",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {get_version()}",
    )
    parser.add_argument(
        "pipe",
        metavar="PIPE",
        nargs="?",
        help="pipe path (/tmp/tool-chat) or bare tool name (chat)",
    )
    parser.add_argument(
        "cmd",
        metavar="CMD",
        nargs="?",
        help="command to send (e.g. description, help, ping)",
    )
    parser.add_argument(
        "data",
        metavar="DATA",
        nargs="?",
        help="optional data payload (JSON value or plain text)",
    )
    parser.add_argument(
        "-d",
        "--data",
        dest="data_opt",
        metavar="DATA",
        help="data payload (alternative to positional DATA)",
    )
    parser.add_argument(
        "-j",
        "--json",
        metavar="JSON",
        help="extra JSON object fields to merge into the request",
    )
    parser.add_argument(
        "-t",
        "--timeout",
        type=float,
        default=5.0,
        metavar="SECS",
        help="response timeout in seconds (default: 5.0)",
    )
    parser.add_argument(
        "-n",
        "--no-wait",
        action="store_true",
        help="fire-and-forget: send without waiting for a response",
    )
    parser.add_argument(
        "--no-subscribe",
        action="store_true",
        help="skip the subscribe/unsubscribe handshake",
    )
    parser.add_argument(
        "--basic",
        action="store_true",
        help="force basic pipe protocol (SUBSCRIBE/SUBSCRIBED handshake)",
    )
    parser.add_argument(
        "--tool",
        action="store_true",
        help="force tool protocol (subscribe/unsubscribe handshake)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="print sent messages and status to stderr",
    )
    parser.add_argument(
        "--serve",
        metavar="TYPE",
        choices=_SERVE_CHOICES,
        help="start a server with default config: chat, tts, or stt",
    )
    parser.add_argument(
        "--align",
        action="store_true",
        help="with --serve stt: attach per-word forced-alignment timestamps to speech events",
    )
    parser.add_argument(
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
        parser.add_argument(
            flag,
            metavar="NAME",
            help=f"with --serve stt: {kind} (see --stt-components)",
        )
    parser.add_argument(
        "--chat-json",
        metavar="JSON",
        help="with --serve chat: extra ChatConfig fields as a JSON object, e.g. "
        '\'{"template_kwargs": {"enable_thinking": false}}\'',
    )
    parser.add_argument(
        "--stt-json",
        metavar="JSON",
        help="with --serve stt: extra STTConfig fields as a JSON object",
    )
    parser.add_argument(
        "--stt-components",
        action="store_true",
        help="list STT pipeline components (recognizers, VADs, turn detectors, denoisers, isolators, echo cancellers)",
    )
    parser.add_argument(
        "--tts-model",
        metavar="MODEL",
        help="with --serve tts: catalogue alias (kokoro, phonon, pocket, qwen3-tts, …) or Hugging Face id",
    )
    parser.add_argument(
        "--tts-voice",
        metavar="VOICE",
        help="with --serve tts: default voice",
    )
    parser.add_argument(
        "--isolate",
        action="store_true",
        help="with --serve tts: run the model in a child process",
    )
    parser.add_argument(
        "--no-speakers",
        action="store_true",
        help="with --serve tts: do not play audio locally (clients can take PCM via set_output)",
    )
    parser.add_argument(
        "--tts-models",
        action="store_true",
        help="list the TTS model catalogue and exit",
    )
    parser.add_argument(
        "--list",
        metavar="DIR",
        nargs="?",
        const="/tmp",
        help="list tool pipes (tool-* convention) under DIR (default: /tmp); fast, no process scan",
    )
    parser.add_argument(
        "--pid",
        metavar="DIR",
        nargs="?",
        const="/tmp",
        help="list tool pipes with PIDs under DIR (default: /tmp); slower, full scan",
    )
    parser.add_argument(
        "--clear",
        metavar="DIR",
        nargs="?",
        const="/tmp",
        help="delete orphaned tool pipes (tool-* convention) under DIR (default: /tmp)",
    )
    args = parser.parse_args(argv)

    # Standalone modes — PIPE and CMD are not required.
    if args.stt_components:
        _print_stt_components()
        return
    if args.serve is not None:
        overrides = {}
        for key in ("asr", "vad", "turn", "denoiser", "isolator", "aec"):
            value = getattr(args, key)
            if value:
                overrides[key] = value
        if args.aligner:
            overrides["aligner"] = args.aligner
        if args.stt_json:
            overrides.update(json.loads(args.stt_json))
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
                chat_overrides=json.loads(args.chat_json) if args.chat_json else None,
            )
        except ModuleNotFoundError as exc:
            # A server's packages are optional extras; say which one is missing.
            hint = install_hint(exc, args.serve)
            if hint is None:
                raise
            sys.exit(f"cpipe: {hint}")
        return

    if args.tts_models:
        _list_tts_models()
        return

    if args.list is not None:
        _list_pipes(args.list)
        return

    if args.pid is not None:
        _pid_pipes(args.pid)
        return

    if args.clear is not None:
        _clear_pipes(args.clear)
        return

    if not args.pipe or not args.cmd:
        from named_pipes.app.tui import TuiApp

        TuiApp().run()
        return

    pipe, auto_tool = _resolve_pipe(args.pipe)

    # Explicit flags override auto-detection
    if args.tool:
        use_tool_protocol = True
    elif args.basic:
        use_tool_protocol = False
    else:
        use_tool_protocol = auto_tool

    do_subscribe = not args.no_subscribe

    # Validate pipe exists
    if not os.path.exists(pipe):
        print(f"cpipe: pipe not found: {pipe}", file=sys.stderr)
        print(
            f"cpipe: is the server running?  (expected FIFO at {pipe})",
            file=sys.stderr,
        )
        sys.exit(1)

    # Resolve data payload (positional wins over -d)
    raw_data = args.data or args.data_opt

    # Parse --json extra fields
    extra: dict = {}
    if args.json:
        try:
            extra = json.loads(args.json)
            if not isinstance(extra, dict):
                raise TypeError("--json value must be a JSON object (dict)")
        except (json.JSONDecodeError, TypeError) as exc:
            print(f"cpipe: invalid --json value: {exc}", file=sys.stderr)
            sys.exit(1)

    def _log(msg: str):
        if args.verbose:
            print(f"[cpipe] {msg}", file=sys.stderr)

    try:
        reply = _reply_event(args.cmd) if use_tool_protocol else None
        with _CpipeClient(pipe, reply) as client:
            pid = client._pid
            client.listen()

            # ----------------------------------------------------------------
            # Subscribe handshake
            # ----------------------------------------------------------------
            if do_subscribe:
                if use_tool_protocol:
                    sub_msg = json.dumps({"pid": pid, "cmd": "subscribe"})
                else:
                    sub_msg = json.dumps({"cmd": "SUBSCRIBE", "data": "", "pid": pid})

                _log(f"-> {sub_msg}")
                client.send_message(sub_msg)

                if not client.subscribed.wait(timeout=args.timeout):
                    print(
                        "cpipe: timed out waiting for subscribe acknowledgement",
                        file=sys.stderr,
                    )
                    sys.exit(1)
                _log("subscribed")

            # ----------------------------------------------------------------
            # Build and send command message
            # ----------------------------------------------------------------
            if use_tool_protocol:
                msg: dict = {"pid": pid, "cmd": args.cmd}
            else:
                msg = {"cmd": args.cmd.upper(), "data": "", "pid": pid}

            if raw_data is not None:
                try:
                    parsed_data = json.loads(raw_data)
                except json.JSONDecodeError:
                    parsed_data = raw_data
                msg["data"] = parsed_data

            msg.update(extra)

            request = json.dumps(msg)
            _log(f"-> {request}")
            client.send_message(request)

            # ----------------------------------------------------------------
            # Wait for response
            # ----------------------------------------------------------------
            # A command its interface declares unanswered has nothing to wait for.
            if not args.no_wait and reply != NO_REPLY:
                received = client.response_received.wait(timeout=args.timeout)
                if not received:
                    if client.streaming.is_set():
                        # Streaming already started — wait indefinitely for done.
                        client.response_received.wait()
                    elif client.last_state is not None:
                        # An undeclared command answered only by a state change.
                        print(client.last_state.get("state", ""))
                    else:
                        print(
                            "\ncpipe: timed out waiting for response", file=sys.stderr
                        )
                        # Best-effort unsubscribe before exiting
                        if do_subscribe:
                            try:
                                unsub = json.dumps({"pid": pid, "cmd": "unsubscribe"})
                                client.send_message(unsub)
                            except OSError:
                                pass
                        sys.exit(1)

            # ----------------------------------------------------------------
            # Unsubscribe
            # ----------------------------------------------------------------
            if do_subscribe:
                if use_tool_protocol:
                    unsub_msg = json.dumps({"pid": pid, "cmd": "unsubscribe"})
                else:
                    unsub_msg = json.dumps(
                        {"cmd": "UNSUBSCRIBE", "data": "", "pid": pid}
                    )
                _log(f"-> {unsub_msg}")
                try:
                    client.send_message(unsub_msg)
                except OSError:
                    # Server may have already exited (e.g. after "exit" command)
                    pass

            client.stop()

    except OSError as exc:
        print(f"cpipe: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\ncpipe: interrupted", file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()

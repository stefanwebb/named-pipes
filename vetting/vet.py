"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Vet one entry of the model registry: load the real weights at the pinned
revision, run a small fixed workload through the real server, and hold the
result to a bar. A run that passes can be recorded in ``models.toml`` as the
entry's ``vetted`` block, which is what makes its status ``vetted``.

    python vetting/vet.py                              # every entry and its status
    python vetting/vet.py tts.model.kokoro             # run the check, print the result
    python vetting/vet.py tts.model.kokoro --write     # ... and record it in models.toml

This needs the weights, the server's packages and, for most checks, a Mac
with Apple silicon, so it runs by hand, one model at a time. It is not part
of the test suite and never runs in CI. See README.md beside this file.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import psutil

from named_pipes import catalog, models
from named_pipes.stt.bench import wer
from named_pipes.tools.client import ToolClient
from named_pipes.utils import get_version

#: Two sentences with a pause between them: one clip checks the words a
#: recognizer hears and the turns a VAD or a turn detector cuts. Plain words
#: only: no numbers, names with two spellings, or words that may be written
#: joined or apart ("sea shells"), which a correct transcript can spell
#: otherwise and so be counted wrong.
REFERENCE_SENTENCES = (
    "The quick brown fox jumps over the lazy dog.",
    "Please ask her to bring these things with her from the store.",
)
REFERENCE_TEXT = " ".join(REFERENCE_SENTENCES)
PAUSE_MS = 2500

#: Word error rate a recognizer may have on the reference clip, and a
#: synthesizer's speech when a vetted recognizer reads it back.
MAX_WER = 0.15
#: Free memory needed before a model is loaded, in percent of the machine's.
MIN_FREE_PERCENT = 35
#: Entries whose loader takes no revision: the pin is checked after the
#: download, not asked for.
UNSTEERED_BACKENDS = {"dettato", "muscriptor", "pocket_tts"}
UNSTEERED_COMPONENTS = {"stt.asr.kyutai", "stt.asr.moonshine-v2"}


class Failed(Exception):
    """The entry did not meet the bar, or the check could not run."""


@dataclass
class Result:
    """What a check measured: the evidence, and the lines to show."""

    check: str
    metrics: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# The machine
# ---------------------------------------------------------------------------


def machine() -> str:
    """The machine a run was made on: chip, memory and system."""
    memory = f"{round(psutil.virtual_memory().total / 2**30)} GB"
    if sys.platform == "darwin":
        chip = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        return f"{chip}, {memory}, macOS {platform.mac_ver()[0]}"
    return (
        f"{platform.processor() or platform.machine()}, {memory}, {platform.system()}"
    )


def free_memory_percent() -> float:
    """How much of the machine's memory is free, as the system reports it."""
    if sys.platform == "darwin":
        out = subprocess.run(
            ["memory_pressure"], capture_output=True, text=True, check=False
        ).stdout
        for line in out.splitlines():
            if "free percentage" in line:
                return float(line.rsplit(":", 1)[1].strip().rstrip("%"))
    memory = psutil.virtual_memory()
    return 100.0 * memory.available / memory.total


class PeakMemory:
    """Watch a process and its children; remember the most memory they held."""

    def __init__(self, pid: int):
        self._root = psutil.Process(pid)
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(0.25):
            try:
                family = [self._root, *self._root.children(recursive=True)]
                self.peak = max(self.peak, sum(p.memory_info().rss for p in family))
            except psutil.Error:
                return

    def stop(self) -> float:
        """Stop watching. The peak, in GB."""
        self._stop.set()
        self._thread.join(2)
        return round(self.peak / 2**30, 2)


# ---------------------------------------------------------------------------
# The reference clip
# ---------------------------------------------------------------------------


def reference_clip(folder: Path, clip: str | None) -> Path:
    """A 16 kHz mono WAV of the reference text: *clip*, else spoken by macOS ``say``."""
    if clip:
        return Path(clip).resolve()
    if shutil.which("say") is None:
        raise Failed(
            "no reference clip: macOS `say` is not available. Record the text "
            f"below and pass it with --clip (and --text if it differs):\n  {REFERENCE_TEXT}"
        )
    path = folder / "reference.wav"
    spoken = f" [[slnc {PAUSE_MS}]] ".join(REFERENCE_SENTENCES)
    subprocess.run(
        [
            "say",
            "--file-format=WAVE",
            "--data-format=LEI16@16000",
            "-o",
            str(path),
            spoken,
        ],
        check=True,
    )
    return path


# ---------------------------------------------------------------------------
# Running a server
# ---------------------------------------------------------------------------


class Server:
    """A bundled server in a child process, in a pipe folder of its own.

    The folder is the run's alone, so the server's name need not be unique.
    """

    def __init__(self, module: str, config: dict, folder: Path, ready: str = "idle"):
        self.name = config["name"]
        self._ready = ready
        self._log = folder / f"{self.name}.log"
        env = {**os.environ, "NAMED_PIPES_DIR": str(folder / "pipes")}
        (folder / "pipes").mkdir(exist_ok=True)
        os.environ["NAMED_PIPES_DIR"] = env["NAMED_PIPES_DIR"]  # for our client
        self._started = time.monotonic()
        with open(self._log, "w") as log:
            self._process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    f"named_pipes.{module}.launch",
                    json.dumps(config),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
            )
        self.memory = PeakMemory(self._process.pid)
        self.load_s: float | None = None
        self.peak_gb: float | None = None

    def log_tail(self, lines: int = 12) -> str:
        return "\n".join(self._log.read_text(errors="replace").splitlines()[-lines:])

    def wait_ready(self, timeout: float = 900) -> ToolClient:
        """Wait for the model to load; a subscribed client of the server."""
        deadline = time.monotonic() + timeout
        client = None
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise Failed(f"the server stopped while loading:\n{self.log_tail()}")
            try:
                if client is None:
                    client = ToolClient(self.name)
                    client.__enter__()
                state = (client.request("get_state", timeout=5) or {}).get("state")
            except Exception:
                client = None
                time.sleep(0.5)
                continue
            if state == self._ready:
                self.load_s = round(time.monotonic() - self._started, 1)
                return client
            if state == "error":
                raise Failed(f"the model failed to load:\n{self.log_tail()}")
            time.sleep(0.5)
        raise Failed(
            f"the server was not ready after {timeout:.0f} s:\n{self.log_tail()}"
        )

    def stop(self) -> None:
        self.peak_gb = self.memory.stop()
        if self._process.poll() is None:
            self._process.terminate()  # SIGTERM stops a server cleanly
            try:
                self._process.wait(20)
            except subprocess.TimeoutExpired:
                self._process.kill()


def run_job(client: ToolClient, cmd: str, timeout: float = 900, **fields) -> dict:
    """Send a job command and wait for the job's last event; ``job_done``'s fields."""
    done = threading.Event()
    last: dict = {}
    job: dict = {}

    def on_event(msg: dict) -> None:
        if msg.get("job_id") != job.get("id"):
            return
        if msg.get("event") in ("job_done", "error", "cancelled"):
            last.update(msg)
            done.set()

    client.on_any(on_event)
    queued = client.request(cmd, timeout=30, **fields)
    if queued is None or queued.get("event") != "job_queued":
        raise Failed(f"{cmd} was refused: {(queued or {}).get('message', 'no answer')}")
    job["id"] = queued["job_id"]
    # The job may have ended before its id was known: ask, do not assume.
    while not done.wait(1.0):
        state = client.request("get_job", timeout=10, job_id=job["id"]) or {}
        if state.get("state") == "done":
            return {"files": state["files"], "result": state["result"]}
        if state.get("state") in ("failed", "cancelled"):
            raise Failed(f"the {cmd} job {state['state']}: {state.get('message')}")
        timeout -= 1.0
        if timeout <= 0:
            raise Failed(f"the {cmd} job did not finish in time")
    if last.get("event") != "job_done":
        raise Failed(
            f"the {cmd} job ended with {last.get('event')}: {last.get('message')}"
        )
    return last


def transcribe(folder: Path, clip: Path, model: models.Entry | None = None) -> dict:
    """Transcribe *clip* with the stt-batch server; its transcript document.

    *model* ``None`` is the server's default, which must itself be vetted
    when it is used to judge something else.
    """
    if model is None:
        from named_pipes.stt_batch import STTBatchConfig

        # The server's own default on this machine.
        model = STTBatchConfig().registry_entries()["model"]
        if model is None or model.status != "vetted":
            raise Failed(
                "reading speech back needs the stt-batch server's default "
                f"model to be vetted; vet {model.key if model else 'it'} first"
            )
    out = folder / f"out-{model.alias}"
    server = Server(
        "stt_batch",
        {
            "name": "vet-batch",
            "backend": model.backends[0],
            # By alias: an entry may be one build of a repository of several.
            "model": model.alias,
            "verbose": False,
        },
        folder,
    )
    try:
        client = server.wait_ready()
        started = time.monotonic()
        done = run_job(
            client,
            "transcribe",
            path=str(clip),
            language="en",
            outputs=["json", "srt"],
            out_dir=str(out),
        )
        seconds = time.monotonic() - started
        client.__exit__(None, None, None)
    finally:
        server.stop()
    document = json.loads(Path(done["files"]["json"]).read_text())
    document["_seconds"] = seconds
    document["_load_s"] = server.load_s
    document["_peak_gb"] = server.peak_gb
    document["_srt"] = done["files"].get("srt")
    return document


def words_in_order(document: dict) -> list[dict]:
    return [w for s in document["segments"] for w in s["words"]]


def check_timings(words: list[dict], duration_s: float) -> None:
    """Every word inside the file, none ending before it starts, in time order."""
    previous = 0.0
    for w in words:
        if not (0.0 <= w["start"] <= w["end"] <= duration_s + 0.5):
            raise Failed(f"the word {w['word']!r} has times outside the file: {w}")
        if w["start"] + 0.05 < previous:
            raise Failed(f"the word {w['word']!r} starts before the one before it")
        previous = w["start"]


# ---------------------------------------------------------------------------
# The checks, one per kind of entry
# ---------------------------------------------------------------------------


def check_stt_batch(entry: models.Entry, folder: Path, clip: Path, text: str) -> Result:
    document = transcribe(folder, clip, entry)
    heard = " ".join(s["text"] for s in document["segments"])
    rate, edits, n = wer(text, heard)
    words = words_in_order(document)
    check_timings(words, document["duration_s"])
    if rate > MAX_WER:
        raise Failed(f"word error rate {rate:.2f} is over {MAX_WER} (heard: {heard!r})")
    if not document["_srt"] or not Path(document["_srt"]).read_text().strip():
        raise Failed("no captions were written")
    return Result(
        "transcribe the reference clip: words, word timings and captions",
        {
            "wer": round(rate, 3),
            "rtf": round(document["_seconds"] / document["duration_s"], 3),
            "load_s": document["_load_s"],
            "peak_rss_gb": document["_peak_gb"],
        },
        [f"heard: {heard!r}", f"{edits} of {n} words wrong, {len(words)} words timed"],
    )


def check_aligner(entry: models.Entry, folder: Path, clip: Path, text: str) -> Result:
    """Time the reference text against the clip, through stt-batch's ``align``."""
    server = Server(
        "stt_batch",
        {
            "name": "vet-align",
            "backend": "stub",  # a clip this short is aligned in one piece
            "aligner": entry.alias,
            "verbose": False,
        },
        folder,
    )
    try:
        client = server.wait_ready()
        started = time.monotonic()
        done = run_job(
            client,
            "align",
            path=str(clip),
            text=text,
            language="en",
            outputs=["json"],
            out_dir=str(folder / f"aligned-{entry.alias}"),
        )
        seconds = time.monotonic() - started
        client.__exit__(None, None, None)
    finally:
        server.stop()
    document = json.loads(Path(done["files"]["json"]).read_text())
    if document["failed"]:
        raise Failed(f"the aligner failed on part of the clip: {document['failed']}")
    words = words_in_order(document)
    if [w["word"] for w in words] != text.split():
        raise Failed("the aligned words are not the words of the text")
    duration = document["duration_s"]
    check_timings(words, duration)
    # The clip is speech, a pause, speech: the words must straddle the pause
    # and reach both ends of the file.
    first, last = words[0], words[-1]
    split = len(REFERENCE_SENTENCES[0].split())
    gap = (
        words[split]["start"] - words[split - 1]["end"]
        if text == REFERENCE_TEXT
        else None
    )
    if first["start"] > 1.0 or last["end"] < duration - 1.5:
        raise Failed(
            f"the words do not span the clip: {first['start']:.2f} s to "
            f"{last['end']:.2f} s of {duration:.2f} s"
        )
    if gap is not None and not (PAUSE_MS / 1000 - 1.0 <= gap <= PAUSE_MS / 1000 + 1.0):
        raise Failed(f"the pause between the sentences came out as {gap:.2f} s")
    metrics = {
        "rtf": round(seconds / duration, 3),
        "peak_rss_gb": server.peak_gb,
    }
    if gap is not None:
        metrics["pause_error_s"] = round(abs(gap - PAUSE_MS / 1000), 2)
    return Result(
        "align the reference text to the clip: every word timed, the pause found",
        metrics,
        [f"{len(words)} words from {first['start']:.2f} s to {last['end']:.2f} s"],
    )


def check_tts(entry: models.Entry, folder: Path, clip: Path, text: str) -> Result:
    """Speak a sentence, then have a vetted recognizer read it back."""
    import numpy as np
    import soundfile as sf

    sentence = REFERENCE_SENTENCES[0]
    server = Server(
        "tts",
        {
            "name": "vet-tts",
            "model": entry.alias,
            "play_audio": False,
            "verbose": False,
        },
        folder,
    )
    chunks: list[bytes] = []
    metrics: dict = {}
    finished = threading.Event()
    rate = {"hz": 24000}
    try:
        client = server.wait_ready()

        def on_event(msg: dict) -> None:
            if msg.get("event") == "audio":
                rate["hz"] = msg["sample_rate"]
                chunks.append(base64.b64decode(msg["data"]))
            elif msg.get("event") == "tts_metrics":
                metrics.update(msg)
                finished.set()
            elif msg.get("event") == "error":
                metrics["error"] = msg.get("message")
                finished.set()

        client.on_any(on_event)
        client.request("set_output", pcm=True)
        client.request("speak", data=sentence, id="vet", timeout=30)
        if not finished.wait(300):
            raise Failed("no speech came within 300 s")
        time.sleep(0.5)  # the last audio events follow the metrics
        client.__exit__(None, None, None)
    finally:
        server.stop()
    if "error" in metrics:
        raise Failed(f"synthesis failed: {metrics['error']}")
    audio = np.frombuffer(b"".join(chunks), dtype="<i2").astype(np.float32) / 32768
    seconds = len(audio) / rate["hz"]
    n_words = len(sentence.split())
    if not (0.15 * n_words <= seconds <= 1.2 * n_words):
        raise Failed(f"{seconds:.1f} s of audio for {n_words} words is not plausible")
    loudness = float(np.sqrt(np.mean(audio**2)))
    if loudness < 0.01:
        raise Failed(f"the audio is all but silent (rms {loudness:.4f})")
    if float(np.mean(np.abs(audio) > 0.999)) > 0.001:
        raise Failed("the audio clips")
    spoken = folder / f"spoken-{entry.alias}.wav"
    sf.write(spoken, audio, rate["hz"])

    document = transcribe(folder, spoken)
    heard = " ".join(s["text"] for s in document["segments"])
    error = wer(sentence, heard)[0]
    if error > MAX_WER:
        raise Failed(f"read back with word error rate {error:.2f} (heard: {heard!r})")
    return Result(
        "speak a sentence, then read it back with the vetted stt-batch model",
        {
            "wer": round(error, 3),
            "ttfa_ms": round(metrics.get("ttfa_ms") or 0),
            "rtfx": round(metrics.get("rtfx") or 0, 1),
            "load_s": server.load_s,
            "peak_rss_gb": server.peak_gb,
        },
        [f"{seconds:.1f} s of audio at {rate['hz']} Hz", f"read back as: {heard!r}"],
    )


def check_chat(entry: models.Entry, folder: Path, clip: Path, text: str) -> Result:
    """One blocking answer that must be right, and one streamed answer."""
    # On a Mac the server's own choice, MLX, if the entry lists it.
    backend = entry.backends[0]
    if sys.platform == "darwin" and "mlx_lm" in entry.backends:
        backend = "mlx_lm"
    server = Server(
        "chat",
        {
            "name": "vet-chat",
            "model": entry.model,
            "backend": backend,
            "backend_kwargs": {"max_tokens": 64},
            "template_kwargs": {"enable_thinking": False},
            "verbose": False,
        },
        folder,
    )
    question = [
        {
            "role": "user",
            "content": "What is the capital of France? Answer with the city's name only.",
        }
    ]
    try:
        client = server.wait_ready()
        reply = client.request("chat_blocking", timeout=180, messages=question) or {}
        tokens: list[str] = []
        done = threading.Event()
        first: list[float] = []

        def on_token(msg: dict) -> None:
            if msg.get("done"):
                done.set()
            else:
                if not first:
                    first.append(time.monotonic())
                tokens.append(msg.get("text", ""))

        client.on("token")(on_token)
        started = time.monotonic()
        client.send_command("chat", messages=question)
        if not done.wait(180):
            raise Failed("the streamed answer did not finish in 180 s")
        streamed_s = time.monotonic() - started
        client.__exit__(None, None, None)
    finally:
        server.stop()
    if reply.get("event") != "reply":
        raise Failed(
            f"chat_blocking answered {reply.get('event')}: {reply.get('message')}"
        )
    answer, streamed = reply["text"], "".join(tokens)
    for label, said in (("blocking", answer), ("streamed", streamed)):
        if "paris" not in said.lower():
            raise Failed(f"the {label} answer is not Paris: {said!r}")
    return Result(
        f"answer a question, blocking and streamed ({backend})",
        {
            "first_token_ms": round(1000 * (first[0] - started)),
            "chunks_per_s": round(len(tokens) / max(streamed_s, 1e-6), 1),
            "load_s": server.load_s,
            "peak_rss_gb": server.peak_gb,
        },
        [f"blocking: {answer.strip()!r}", f"streamed: {streamed.strip()!r}"],
    )


def check_stt_component(
    entry: models.Entry, folder: Path, clip: Path, text: str
) -> Result:
    """Stream the clip through the voice pipeline with this component in it."""
    if entry.slot not in ("asr", "vad", "turn", "denoiser", "isolator"):
        raise Failed(f"there is no check for a {entry.slot} yet")
    # What runs beside it must be trusted already: the default of each other
    # kind if that is vetted, else a component without weights (the energy
    # VAD, silence endpointing). That lets the default recognizer and the
    # default VAD be vetted one after the other, not each needing the other.
    others: dict[str, models.Entry] = {}
    for kind in ("asr", "vad", "turn"):
        if kind == entry.slot:
            continue
        trusted = [
            e
            for e in (models.default("stt", kind), *models.entries("stt", kind))
            if e is not None and e.status in ("vetted", "builtin")
        ]
        if not trusted:
            raise Failed(
                f"this check runs the {entry.slot} beside a vetted {kind}, and "
                f"there is none yet: vet {models.default('stt', kind).key} first"
            )
        others[kind] = trusted[0]
    report = folder / f"bench-{entry.slot}-{entry.alias}.json"
    command = [sys.executable, "-m", "named_pipes.stt.bench", str(clip), "--ref", text]
    command += [f"--{entry.slot}", entry.alias, "--json", str(report)]
    for kind, other in others.items():
        command += [f"--{kind}", other.alias]
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    memory = PeakMemory(process.pid)
    output = process.communicate()[0].decode(errors="replace")
    peak = memory.stop()
    if process.returncode or not report.exists():
        raise Failed(f"the pipeline did not run:\n{output[-1500:]}")
    summary = json.loads(report.read_text())[0]
    if "error" in summary:
        raise Failed(f"the pipeline did not load: {summary['error']}")
    heard = " ".join(f["hyp"] for f in summary["files"])
    expected_turns = len(REFERENCE_SENTENCES) if text == REFERENCE_TEXT else None
    if summary["wer"] is None or summary["wer"] > MAX_WER:
        raise Failed(
            f"word error rate {summary['wer']} is over {MAX_WER} (heard: {heard!r})"
        )
    if expected_turns is not None and summary["turns"] != expected_turns:
        raise Failed(
            f"{summary['turns']} turns for {expected_turns} sentences {PAUSE_MS} ms apart"
        )
    metrics = {
        "wer": summary["wer"],
        "rtf": summary["rtf"],
        "turns": summary["turns"],
        "load_s": summary["load_s"],
        "peak_rss_gb": peak,
    }
    for key in ("median_first_token_ms", "median_endpoint_ms"):
        if summary.get(key) is not None:
            metrics[key.removeprefix("median_")] = round(summary[key])
    beside = ", ".join(f"{k}={v.alias}" for k, v in others.items())
    return Result(
        f"stream the reference clip through the voice pipeline ({beside})",
        metrics,
        [f"heard: {heard!r}"],
    )


def check_for(entry: models.Entry):
    if entry.server == "stt-batch" and entry.slot == "model":
        return check_stt_batch
    if entry.server == "stt" and entry.slot == "aligner":
        return check_aligner
    if entry.server == "stt":
        return check_stt_component
    if entry.server == "tts":
        return check_tts
    if entry.server == "chat":
        return check_chat
    return None


# ---------------------------------------------------------------------------
# The pin
# ---------------------------------------------------------------------------


def hub_cache() -> Path:
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE)


def check_pin(entry: models.Entry) -> list[str]:
    """Confirm the weights in the cache are the pinned revision. What was found."""
    if entry.source == "url" and entry.downloads:
        # Each file was checked against its SHA-256 when the server loaded it.
        return [
            f"{d.path} is sha256 {d.sha256[:10]}"
            for d in entry.downloads
            if d.applies()
        ]
    if entry.source != "hub":
        return [f"source is {entry.source}: nothing to pin"]
    found = []
    unsteered = entry.key in UNSTEERED_COMPONENTS or bool(
        UNSTEERED_BACKENDS.intersection(entry.backends)
    )
    for repo, sha in entry.pinned.items():
        repo_dir = hub_cache() / ("models--" + repo.replace("/", "--"))
        snapshot = repo_dir / "snapshots" / sha
        if not snapshot.is_dir() or not any(snapshot.iterdir()):
            continue  # a variant this run did not use
        if unsteered:
            # Its loader fetched `main`: that must be the pinned commit.
            ref = repo_dir / "refs" / "main"
            if not ref.exists() or ref.read_text().strip() != sha:
                raise Failed(
                    f"{repo} was downloaded at {ref.read_text().strip()[:10] if ref.exists() else '?'}, "
                    f"not the pinned {sha[:10]}: the repository has moved on. "
                    "Vet the new revision and pin it."
                )
        found.append(f"{repo} at {sha[:10]}")
    if not found:
        raise Failed(
            "none of the entry's pinned revisions is in the Hugging Face cache: "
            "the weights that ran are not the pinned ones"
        )
    return found


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def list_entries() -> None:
    rows = [("ENTRY", "STATUS", "CHECK")]
    for e in models.registry().values():
        check = check_for(e)
        rows.append(
            (
                e.key,
                e.status,
                "-" if e.status == "builtin" else ("yes" if check else "none yet"),
            )
        )
    widths = [max(len(r[i]) for r in rows) for i in range(2)]
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r[:2], widths)) + "  " + r[2])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Vet an entry of the model registry on real weights.",
        epilog="With no ENTRY: list every entry, its status and whether it has a check.",
    )
    parser.add_argument("entry", nargs="?", metavar="ENTRY", help="server.slot.alias")
    parser.add_argument(
        "--write",
        action="store_true",
        help="record a passing run as the entry's vetted block in models.toml",
    )
    parser.add_argument(
        "--clip", help="a recording to use in place of the spoken reference"
    )
    parser.add_argument("--text", help="what --clip says, if not the reference text")
    parser.add_argument(
        "--min-free",
        type=float,
        default=MIN_FREE_PERCENT,
        metavar="PERCENT",
        help=f"free memory needed before loading (default {MIN_FREE_PERCENT})",
    )
    parser.add_argument("--keep", action="store_true", help="keep the working folder")
    args = parser.parse_args(argv)

    if not args.entry:
        list_entries()
        return 0
    entry = models.registry().get(args.entry)
    if entry is None:
        print(f"vet: the registry has no entry {args.entry!r}", file=sys.stderr)
        return 2
    if entry.source == "none":
        print(
            f"vet: {entry.key} has no weights: there is nothing to vet", file=sys.stderr
        )
        return 2
    check = check_for(entry)
    if check is None:
        print(
            f"vet: there is no check for {entry.server} {entry.slot} entries yet",
            file=sys.stderr,
        )
        return 2
    free = free_memory_percent()
    if free < args.min_free:
        print(
            f"vet: {free:.0f}% of memory is free and a load wants {args.min_free:.0f}%: "
            "close something, or pass --min-free",
            file=sys.stderr,
        )
        return 2

    folder = Path(tempfile.mkdtemp(prefix="vet-"))
    print(f"vetting {entry.key} ({entry.model}); {free:.0f}% of memory free")
    try:
        clip = reference_clip(folder, args.clip)
        result = check(entry, folder, clip, args.text or REFERENCE_TEXT)
        pinned = check_pin(entry)
    except Failed as exc:
        print(f"\nFAILED: {exc}")
        print(f"(working folder kept: {folder})")
        return 1
    finally:
        os.environ.pop("NAMED_PIPES_DIR", None)

    evidence: dict = {}
    if entry.revision:
        evidence["revision"] = entry.revision
    if entry.repos:
        evidence["repos"] = dict(entry.repos)
    evidence.update(
        date=datetime.date.today().isoformat(),
        version=get_version(),
        machine=machine(),
        check=result.check,
        **{k: v for k, v in result.metrics.items() if v is not None},
    )
    print(f"\nPASSED: {result.check}")
    for note in [*result.notes, *(f"pinned: {p}" for p in pinned)]:
        print(f"  {note}")
    for key, value in result.metrics.items():
        print(f"  {key} = {value}")
    if args.write:
        models.record_vetted(models.registry_path(), entry.key, evidence)
        print(f"\nrecorded in {models.registry_path()}: {entry.key} is now vetted")
        # The docs' catalogue shows each model's status: keep it current.
        pages = Path(__file__).resolve().parent.parent / "docs" / "catalog"
        if pages.is_dir():
            for path in catalog.write(pages):
                print(f"updated {path}")
    else:
        print("\nnot recorded: run again with --write to mark the entry vetted")
    if args.keep:
        print(f"working folder: {folder}")
    else:
        shutil.rmtree(folder, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

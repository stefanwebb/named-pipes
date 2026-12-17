"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

The MIDI writer every AMT backend shares.

A type-1 file, one MIDI track per transcribed track, 480 ticks per beat at
MIDI's default tempo of 120 bpm (no tempo message is written), so one second
is 960 ticks. Drums go on channel 10 (``channel=9`` in mido).
"""

import itertools
import os
from collections.abc import Sequence

from named_pipes.amt.backends import Note, Track

TICKS_PER_BEAT = 480
TEMPO = 500000  # microseconds per beat: 120 bpm
DRUM_CHANNEL = 9
#: Written for a note whose backend gives no velocity.
DEFAULT_VELOCITY = 80


def _channels(tracks: Sequence[Track]) -> list[int]:
    """Drums on channel 9; the others on 0, 1, 2, … skipping 9, cycling after 15."""
    melodic = (c for c in itertools.cycle(range(16)) if c != DRUM_CHANNEL)
    return [DRUM_CHANNEL if t.is_drum else next(melodic) for t in tracks]


def write_midi(path: str, tracks: Sequence[Track], notes: Sequence[Note]) -> None:
    """Write *notes* on *tracks* to a new MIDI file at *path*.

    Raises ``FileExistsError`` if *path* exists, which is left as it was. A
    file that fails half-way through writing is removed.
    """
    import mido

    def tick(seconds: float) -> int:
        return max(0, round(mido.second2tick(seconds, TICKS_PER_BEAT, TEMPO)))

    midi = mido.MidiFile(type=1, ticks_per_beat=TICKS_PER_BEAT)
    for track, channel in zip(tracks, _channels(tracks), strict=True):
        # (absolute tick, 0 for note_off and 1 for note_on, message); a stable
        # sort on the first two keeps the backend's order otherwise.
        timed = []
        for note in notes:
            if note.track != track.id:
                continue
            on = tick(note.onset)
            off = max(on + 1, tick(note.offset))
            velocity = DEFAULT_VELOCITY if note.velocity is None else note.velocity
            timed.append(
                (
                    on,
                    1,
                    mido.Message(
                        "note_on", channel=channel, note=note.pitch, velocity=velocity
                    ),
                )
            )
            timed.append(
                (
                    off,
                    0,
                    mido.Message(
                        "note_off", channel=channel, note=note.pitch, velocity=0
                    ),
                )
            )
        timed.sort(key=lambda item: (item[0], item[1]))

        midi_track = mido.MidiTrack()
        midi_track.append(mido.MetaMessage("track_name", name=track.name, time=0))
        midi_track.append(
            mido.Message(
                "program_change", channel=channel, program=track.program, time=0
            )
        )
        previous = 0
        for at, _, message in timed:
            midi_track.append(message.copy(time=at - previous))
            previous = at
        midi.tracks.append(midi_track)

    with open(path, "xb") as file:
        try:
            midi.save(file=file)
        except BaseException:
            file.close()
            os.remove(path)
            raise

"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tests for the MIDI writer every AMT backend shares.
"""

import pytest

from named_pipes.amt.backends import Note, Track
from named_pipes.amt.midi import write_midi

mido = pytest.importorskip("mido")


def _note_ons(track) -> list:
    return [m for m in track if m.type == "note_on"]


def test_a_note_without_velocity_is_written_at_80(tmp_path):
    path = str(tmp_path / "out.mid")
    write_midi(
        path,
        [Track(0, "Piano", 0, False)],
        [Note(0.0, 0.5, 60, None, 0, None), Note(0.5, 1.0, 62, 33, 0, None)],
    )
    midi = mido.MidiFile(path)
    assert [m.velocity for m in _note_ons(midi.tracks[0])] == [80, 33]


def test_drums_go_on_channel_9_and_the_other_tracks_skip_it(tmp_path):
    path = str(tmp_path / "out.mid")
    tracks = [Track(i, f"t{i}", i, False) for i in range(17)]
    tracks.insert(3, Track(99, "Drums", 0, True))
    notes = [Note(0.0, 0.1, 60, 90, t.id, None) for t in tracks]
    write_midi(path, tracks, notes)
    midi = mido.MidiFile(path)
    channels = [_note_ons(track)[0].channel for track in midi.tracks]
    # 15 channels for the others: they cycle back to 0 after 15.
    assert channels == [0, 1, 2, 9, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 0, 1]
    programs = [m.program for t in midi.tracks for m in t if m.type == "program_change"]
    assert programs == [t.program for t in tracks]
    names = [m.name for t in midi.tracks for m in t if m.type == "track_name"]
    assert names == [t.name for t in tracks]


def test_one_midi_track_per_track_given(tmp_path):
    path = str(tmp_path / "out.mid")
    tracks = [Track(0, "A", 0, False), Track(1, "B", 33, False), Track(2, "C", 0, True)]
    write_midi(path, tracks, [Note(0.0, 1.0, 40, 70, 1, None)])
    midi = mido.MidiFile(path)
    assert midi.type == 1
    assert midi.ticks_per_beat == 480
    assert len(midi.tracks) == 3


def test_times_are_at_120_bpm_and_notes_last_at_least_a_tick(tmp_path):
    path = str(tmp_path / "out.mid")
    write_midi(
        path,
        [Track(0, "Piano", 0, False)],
        [Note(1.0, 1.0, 60, 90, 0, None), Note(1.0, 1.5, 64, 90, 0, None)],
    )
    ticks, events = 0, []
    for message in mido.MidiFile(path).tracks[0]:
        ticks += message.time
        if message.type in ("note_on", "note_off"):
            events.append((ticks, message.type, message.note))
    assert events == [
        (960, "note_on", 60),
        (960, "note_on", 64),
        (961, "note_off", 60),
        (1440, "note_off", 64),
    ]


def test_an_existing_file_is_never_overwritten(tmp_path):
    path = tmp_path / "out.mid"
    path.write_bytes(b"not mine")
    with pytest.raises(FileExistsError):
        write_midi(str(path), [Track(0, "Piano", 0, False)], [])
    assert path.read_bytes() == b"not mine"

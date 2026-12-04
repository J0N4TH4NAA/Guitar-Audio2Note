"""Minimal, dependency-free Standard MIDI File reader/writer.

Only what the pipeline needs: note on/off pairs and the tempo map are read;
notes are written back on a fixed tempo. Times are in seconds.
"""
from __future__ import annotations

import bisect
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


class MidiError(ValueError):
    """Raised for MIDI data this module cannot read or write."""


@dataclass(frozen=True)
class Note:
    start: float  # seconds
    end: float  # seconds
    pitch: int  # MIDI note number
    velocity: int = 80

    @property
    def duration(self) -> float:
        return self.end - self.start


def _read_vlq(data: bytes, pos: int) -> tuple[int, int]:
    value = 0
    for _ in range(4):
        if pos >= len(data):
            raise MidiError("truncated MIDI data")
        b = data[pos]
        pos += 1
        value = (value << 7) | (b & 0x7F)
        if not b & 0x80:
            return value, pos
    raise MidiError("bad variable-length quantity")


def _encode_vlq(value: int) -> bytes:
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(out))


def _parse_track(chunk: bytes):
    """Return (note_events, tempo_events, last_tick) for one MTrk body."""
    pos = 0
    tick = 0
    running = None
    note_events = []  # (tick, is_on, channel, pitch, velocity)
    tempo_events = []  # (tick, microseconds_per_quarter)
    while pos < len(chunk):
        delta, pos = _read_vlq(chunk, pos)
        tick += delta
        if pos >= len(chunk):
            raise MidiError("truncated MIDI track")
        status = chunk[pos]
        if status < 0x80:
            if running is None:
                raise MidiError("running status with no previous status")
            status = running
        else:
            pos += 1
            running = status if status < 0xF0 else None

        if status == 0xFF:  # meta event
            if pos >= len(chunk):
                raise MidiError("truncated meta event")
            meta_type = chunk[pos]
            pos += 1
            length, pos = _read_vlq(chunk, pos)
            payload = chunk[pos:pos + length]
            pos += length
            if meta_type == 0x51 and length == 3:
                tempo_events.append((tick, int.from_bytes(payload, "big")))
            elif meta_type == 0x2F:
                break
        elif status in (0xF0, 0xF7):  # sysex
            length, pos = _read_vlq(chunk, pos)
            pos += length
        else:
            kind = status & 0xF0
            channel = status & 0x0F
            nbytes = 1 if kind in (0xC0, 0xD0) else 2
            if pos + nbytes > len(chunk):
                raise MidiError("truncated channel message")
            d1 = chunk[pos]
            d2 = chunk[pos + 1] if nbytes == 2 else 0
            pos += nbytes
            if kind == 0x90 and d2 > 0:
                note_events.append((tick, True, channel, d1, d2))
            elif kind in (0x80, 0x90):  # note off, or note on with velocity 0
                note_events.append((tick, False, channel, d1, 0))
    return note_events, tempo_events, tick


def _tempo_segments(tempo_events, ticks_per_quarter: int):
    """List of (start_tick, start_seconds, usec_per_quarter)."""
    segments: list[tuple[int, float, int]] = []
    for tick, usec in sorted(tempo_events, key=lambda t: t[0]):
        if segments and segments[-1][0] == tick:
            segments[-1] = (tick, segments[-1][1], usec)
            continue
        if not segments:
            if tick > 0:
                segments.append((0, 0.0, 500000))
            else:
                segments.append((0, 0.0, usec))
                continue
        t0, s0, u0 = segments[-1]
        seconds = s0 + (tick - t0) * u0 / 1e6 / ticks_per_quarter
        segments.append((tick, seconds, usec))
    if not segments:
        segments.append((0, 0.0, 500000))
    return segments


def read_notes(path: str | Path) -> list[Note]:
    """Read every note in a MIDI file (all tracks/channels) as seconds."""
    data = Path(path).read_bytes()
    if data[:4] != b"MThd":
        raise MidiError(f"{path}: not a Standard MIDI File")
    header_len = struct.unpack(">I", data[4:8])[0]
    _fmt, _ntracks, division = struct.unpack(">HHH", data[8:14])
    if division & 0x8000:
        raise MidiError("SMPTE time division is not supported")
    tpq = division
    if tpq <= 0:
        raise MidiError("invalid ticks-per-quarter value")

    pos = 8 + header_len
    note_events: list = []
    tempo_events: list = []
    end_tick = 0
    while pos + 8 <= len(data):
        chunk_id = data[pos:pos + 4]
        chunk_len = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + chunk_len]
        pos += 8 + chunk_len
        if chunk_id != b"MTrk":
            continue
        n, t, last = _parse_track(body)
        note_events.extend(n)
        tempo_events.extend(t)
        end_tick = max(end_tick, last)

    segments = _tempo_segments(tempo_events, tpq)
    seg_starts = [s[0] for s in segments]

    def to_seconds(tick: int) -> float:
        i = bisect.bisect_right(seg_starts, tick) - 1
        t0, s0, usec = segments[i]
        return s0 + (tick - t0) * usec / 1e6 / tpq

    # note-offs sort before note-ons at the same tick so repeated pitches pair correctly
    note_events.sort(key=lambda e: (e[0], 1 if e[1] else 0))
    open_notes: dict[tuple[int, int], list[tuple[int, int]]] = {}
    paired: list[tuple[int, int, int, int]] = []  # start_tick, end_tick, pitch, velocity
    for tick, is_on, channel, pitch, velocity in note_events:
        key = (channel, pitch)
        if is_on:
            open_notes.setdefault(key, []).append((tick, velocity))
        elif open_notes.get(key):
            start_tick, vel = open_notes[key].pop(0)
            paired.append((start_tick, tick, pitch, vel))
    for (channel, pitch), pending in open_notes.items():
        for start_tick, vel in pending:
            paired.append((start_tick, max(end_tick, start_tick), pitch, vel))

    notes = [
        Note(to_seconds(s), to_seconds(e), p, v)
        for s, e, p, v in paired
        if e > s
    ]
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


def write_notes(
    notes: Iterable[Note],
    path: str | Path,
    bpm: float = 120.0,
    ticks_per_quarter: int = 480,
    program: int | None = 24,
) -> None:
    """Write notes (seconds) as a 2-track format-1 MIDI file at a fixed tempo.

    A note's position in beats is ``seconds * bpm / 60``. Pass the song's real
    tempo as ``bpm`` so a downstream tab tool places notes on the right beats.
    """
    if bpm <= 0:
        raise MidiError("bpm must be positive")
    ticks_per_second = bpm / 60.0 * ticks_per_quarter
    events = []  # (tick, is_on, pitch, velocity)
    for n in notes:
        if not 0 <= n.pitch <= 127:
            raise MidiError(f"pitch out of MIDI range: {n.pitch}")
        start = max(0, round(n.start * ticks_per_second))
        end = max(round(n.end * ticks_per_second), start + 1)
        velocity = min(127, max(1, int(n.velocity)))
        events.append((start, 1, n.pitch, velocity))
        events.append((end, 0, n.pitch, 64))
    events.sort(key=lambda e: (e[0], e[1]))  # note-off before note-on at equal ticks

    tempo_track = bytearray()
    usec = round(60_000_000 / bpm)
    tempo_track += b"\x00\xff\x51\x03" + usec.to_bytes(3, "big")
    tempo_track += b"\x00\xff\x58\x04\x04\x02\x18\x08"  # 4/4
    tempo_track += b"\x00\xff\x2f\x00"

    note_track = bytearray()
    if program is not None:
        note_track += b"\x00" + bytes([0xC0, program & 0x7F])
    previous = 0
    for tick, is_on, pitch, velocity in events:
        note_track += _encode_vlq(tick - previous)
        note_track += bytes([0x90 if is_on else 0x80, pitch, velocity])
        previous = tick
    note_track += b"\x00\xff\x2f\x00"

    out = bytearray()
    out += b"MThd" + struct.pack(">IHHH", 6, 1, 2, ticks_per_quarter)
    for track in (tempo_track, note_track):
        out += b"MTrk" + struct.pack(">I", len(track)) + bytes(track)
    Path(path).write_bytes(bytes(out))

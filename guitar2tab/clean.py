"""Conservative clean-up of transcribed notes before they become a tab."""
from __future__ import annotations

from dataclasses import dataclass

from .midiio import Note


@dataclass
class CleanReport:
    input_notes: int = 0
    dropped_pitch: int = 0
    dropped_quiet: int = 0
    merged: int = 0
    dropped_short: int = 0
    output_notes: int = 0

    def summary(self) -> str:
        return (
            f"{self.input_notes} notes in -> {self.output_notes} out "
            f"(outside pitch range: {self.dropped_pitch}, quieter than cutoff: "
            f"{self.dropped_quiet}, merged fragments: {self.merged}, "
            f"too short: {self.dropped_short})"
        )


def clean_notes(
    notes: list[Note],
    *,
    min_duration: float = 0.05,
    min_velocity: int = 1,
    min_pitch: int | None = None,
    max_pitch: int | None = None,
    merge_gap: float = 0.0,
) -> tuple[list[Note], CleanReport]:
    """Filter and tidy notes.

    min_duration  drop notes shorter than this many seconds (applied last)
    min_velocity  drop notes quieter than this (MIDI velocity)
    min/max_pitch drop notes outside this MIDI range (None = no limit)
    merge_gap     join same-pitch notes separated by <= this many seconds
                  (0 = never merge; real repeated notes can have tiny gaps)
    """
    report = CleanReport(input_notes=len(notes))
    kept: list[Note] = []
    for n in notes:
        if (min_pitch is not None and n.pitch < min_pitch) or (
            max_pitch is not None and n.pitch > max_pitch
        ):
            report.dropped_pitch += 1
        elif n.velocity < min_velocity:
            report.dropped_quiet += 1
        else:
            kept.append(n)

    if merge_gap > 0:
        by_pitch: dict[int, list[Note]] = {}
        for n in kept:
            by_pitch.setdefault(n.pitch, []).append(n)
        merged_all: list[Note] = []
        for pitch, group in by_pitch.items():
            group.sort(key=lambda n: n.start)
            current = group[0]
            for nxt in group[1:]:
                if nxt.start - current.end <= merge_gap:
                    current = Note(
                        current.start,
                        max(current.end, nxt.end),
                        pitch,
                        max(current.velocity, nxt.velocity),
                    )
                    report.merged += 1
                else:
                    merged_all.append(current)
                    current = nxt
            merged_all.append(current)
        kept = merged_all

    result = []
    for n in kept:
        if n.duration < min_duration:
            report.dropped_short += 1
        else:
            result.append(n)
    result.sort(key=lambda n: (n.start, n.pitch))
    report.output_notes = len(result)
    return result, report

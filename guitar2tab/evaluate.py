"""Note-level accuracy of a transcription against a reference MIDI.

This is the standard note-onset F-measure used in transcription research
(a note counts as correct when its pitch is identical and its onset is within
``onset_tol`` seconds, default 50 ms), with an optional offset criterion.
Matching is one-to-one and greedy in time order per pitch, which is optimal
for the onset-only score and a close approximation of mir_eval for the
onset+offset score.
"""
from __future__ import annotations

from dataclasses import dataclass

from .midiio import Note


@dataclass
class Score:
    reference_notes: int
    estimated_notes: int
    matched: int
    precision: float
    recall: float
    f1: float


@dataclass
class Evaluation:
    onset: Score
    onset_offset: Score
    octave_errors: int  # missed/extra pairs that differ by exactly 12 semitones

    def report(self) -> str:
        def line(name: str, s: Score) -> str:
            return (
                f"{name:<22} P={s.precision:6.1%}  R={s.recall:6.1%}  "
                f"F1={s.f1:6.1%}  ({s.matched}/{s.reference_notes} reference notes, "
                f"{s.estimated_notes} estimated)"
            )

        return "\n".join(
            [
                line("onset only", self.onset),
                line("onset + offset", self.onset_offset),
                f"octave errors (missed note re-found 12 semitones away): {self.octave_errors}",
            ]
        )


def _match(ref, est, onset_tol, offset_check, offset_ratio, offset_min):
    """Return (matched pairs, unmatched ref, unmatched est)."""
    matched: list[tuple[Note, Note]] = []
    unmatched_ref: list[Note] = []
    unmatched_est: list[Note] = []
    pitches = {n.pitch for n in ref} | {n.pitch for n in est}
    ref_by = {p: sorted((n for n in ref if n.pitch == p), key=lambda n: n.start) for p in pitches}
    est_by = {p: sorted((n for n in est if n.pitch == p), key=lambda n: n.start) for p in pitches}
    for p in pitches:
        r, e = ref_by[p], est_by[p]
        i = j = 0
        while i < len(r) and j < len(e):
            diff = e[j].start - r[i].start
            if diff < -onset_tol:
                unmatched_est.append(e[j])
                j += 1
            elif diff > onset_tol:
                unmatched_ref.append(r[i])
                i += 1
            else:
                ok = True
                if offset_check:
                    tol = max(offset_min, offset_ratio * r[i].duration)
                    ok = abs(e[j].end - r[i].end) <= tol
                if ok:
                    matched.append((r[i], e[j]))
                    i += 1
                    j += 1
                elif e[j].start <= r[i].start:
                    unmatched_est.append(e[j])
                    j += 1
                else:
                    unmatched_ref.append(r[i])
                    i += 1
        unmatched_ref.extend(r[i:])
        unmatched_est.extend(e[j:])
    return matched, unmatched_ref, unmatched_est


def _score(n_ref, n_est, matched) -> Score:
    precision = matched / n_est if n_est else 0.0
    recall = matched / n_ref if n_ref else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return Score(n_ref, n_est, matched, precision, recall, f1)


def evaluate(
    reference: list[Note],
    estimated: list[Note],
    onset_tol: float = 0.05,
    offset_ratio: float = 0.2,
    offset_min: float = 0.05,
) -> Evaluation:
    m_on, miss_ref, extra_est = _match(reference, estimated, onset_tol, False, offset_ratio, offset_min)
    m_off, _, _ = _match(reference, estimated, onset_tol, True, offset_ratio, offset_min)

    octave = 0
    free_est = list(extra_est)
    for r in miss_ref:
        for k, e in enumerate(free_est):
            if abs(e.pitch - r.pitch) == 12 and abs(e.start - r.start) <= onset_tol:
                octave += 1
                free_est.pop(k)
                break

    return Evaluation(
        onset=_score(len(reference), len(estimated), len(m_on)),
        onset_offset=_score(len(reference), len(estimated), len(m_off)),
        octave_errors=octave,
    )

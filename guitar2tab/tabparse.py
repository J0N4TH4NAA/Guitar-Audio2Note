"""Read an ASCII guitar tab (as written by gtrsnipe) into bars of timed notes.

Header lines understood (all optional)::

    // Title: ...          // Tempo: 120.0 BPM       // Time: 4/4
    // Tuning: E2,A2,D3,G3,B3,E4   (or a name such as STANDARD)
    // Capo: 2
    // Rhythm: dash-count, base 1/8   (e=1 e.=2 q=3 q.=4 H=5 H.=6 W=7)

Timing rules, in order of trust:

* ``dash-count`` layouts state each note's length by the dashes after it. A
  bar is read that way when every gap is in the legend and the lengths fit the
  measure ("exact").
* ``columns`` layouts cut each bar into equal slots, so a column is a time
  ("exact").
* Anything else (``loose`` layouts, hand-written tabs, or a dash bar that does
  not add up) is read as gtrsnipe itself reads such a tab: a note's time is its
  column across the bar ("approx"). These bars are flagged in the output.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Named tunings, low string -> high string (from the gtrsnipe README).
NAMED_TUNINGS: dict[str, list[str]] = {
    "STANDARD": "E2 A2 D3 G3 B3 E4".split(),
    "E_FLAT": "Eb2 Ab2 Db3 Gb3 Bb3 Eb4".split(),
    "DROP_D": "D2 A2 D3 G3 B3 E4".split(),
    "D_STANDARD": "D2 G2 C3 F3 A3 D4".split(),
    "DROP_C": "C2 G2 C3 F3 A3 D4".split(),
    "OPEN_G": "D2 G2 D3 G3 B3 D4".split(),
    "OPEN_E": "E2 B2 E3 G#3 B3 E4".split(),
    "DADGAD": "D2 A2 D3 G3 A3 D4".split(),
    "OPEN_D": "D2 A2 D3 F#3 A3 D4".split(),
    "OPEN_C6": "C2 A2 C3 G3 C4 E4".split(),
    "C_SHARP_STANDARD": "C#2 F#2 B2 E3 G#3 C#4".split(),
    "DROP_B": "B1 F#2 B2 E3 G#3 C#4".split(),
    "BASS_STANDARD": "E1 A1 D2 G2".split(),
    "BASS_DROP_D": "D1 A1 D2 G2".split(),
    "BASS_E_FLAT": "Eb1 Ab1 Db2 Gb2".split(),
    "SEVEN_STRING_STANDARD": "B1 E2 A2 D3 G3 B3 E4".split(),
    "SEVEN_STRING_DROP_A": "A1 E2 A2 D3 G3 B3 E4".split(),
    "BARITONE_B": "B1 E2 A2 D3 F#3 B3".split(),
    "BARITONE_A": "A1 D2 G2 C3 E3 A3".split(),
    "BARITONE_C": "C2 F2 Bb2 Eb3 G3 C4".split(),
}
DEFAULT_TUNING_BY_STRINGS = {
    4: "BASS_STANDARD", 5: "STANDARD", 6: "STANDARD", 7: "SEVEN_STRING_STANDARD",
}

_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_NOTE_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d)$")
_NOTE_FIND = re.compile(r"[A-Ga-g][#b]?-?\d")
_NOTE_VALUE_BEATS = {"W": 4.0, "H": 2.0, "q": 1.0, "e": 0.5, "s": 0.25, "t": 0.125}

MAX_FRET = 24   # a longer digit run is read as separate single-digit frets

_STRING_LINE = re.compile(r"^(\s*)([A-Ga-g][#b]?)\s*\|(.*)$")
_CHORD_TOKEN = re.compile(r"^[A-G][#b]?[A-Za-z0-9#b+()\-]*(?:/[A-G][#b]?)?$")
_LETTER_TOKEN = re.compile(r"^[WHqest]\.?\+?$")


class TabError(ValueError):
    """The tab could not be read."""


def note_to_midi(name: str) -> int:
    m = _NOTE_RE.match(name.strip())
    if not m:
        raise TabError(f"not a note name: {name!r}")
    letter, acc, octave = m.group(1).upper(), m.group(2), int(m.group(3))
    return 12 * (octave + 1) + _PC[letter] + {"#": 1, "b": -1, "": 0}[acc]


@dataclass
class Token:
    string: int            # 0 = lowest string
    col: int               # column inside the bar
    fret: int | None       # None for a dead (x) note
    width: int
    op_before: str | None = None   # h p t / \ directly before this fret


@dataclass
class Event:
    col: int
    width: int
    tokens: list[Token]
    start_beats: float = 0.0
    dur_beats: float = 0.0


@dataclass
class Bar:
    number: int            # 1-based
    width: int
    events: list[Event] = field(default_factory=list)
    chords: list[tuple[int, str]] = field(default_factory=list)  # (col, name)
    timing: str = "exact"  # exact | approx | empty
    timing_note: str = ""


@dataclass
class TabScore:
    title: str = ""
    tempo: float | None = None
    time_sig: tuple[int, int] = (4, 4)
    tuning: list[str] = field(default_factory=list)   # low -> high
    capo: int = 0
    rhythm_mode: str | None = None
    dash_table: dict[int, float] = field(default_factory=dict)  # dashes -> beats
    bars: list[Bar] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def measure_beats(self) -> float:
        n, d = self.time_sig
        return n * 4.0 / d


# ------------------------------------------------------------------ header
def _parse_header(lines: list[str], score: TabScore) -> None:
    for raw in lines:
        s = raw.strip()
        if not s.startswith("//"):
            continue
        key, _, val = s[2:].strip().partition(":")
        key, val = key.strip().lower(), val.strip()
        if key == "title":
            score.title = val
        elif key == "tempo":
            m = re.search(r"\d+(?:\.\d+)?", val)
            if m:
                score.tempo = float(m.group())
        elif key == "time":
            m = re.search(r"(\d+)\s*/\s*(\d+)", val)
            if m:
                score.time_sig = (int(m.group(1)), int(m.group(2)))
        elif key.startswith("tuning"):
            names = _NOTE_FIND.findall(val)
            if len(names) >= 4:
                score.tuning = [n[0].upper() + n[1:] for n in names]
                if "high to low" in key:
                    score.tuning.reverse()
            elif val.strip().upper().replace(" ", "_") in NAMED_TUNINGS:
                score.tuning = list(NAMED_TUNINGS[val.strip().upper().replace(" ", "_")])
        elif key == "capo":
            m = re.search(r"\d+", val)
            score.capo = int(m.group()) if m else 0
        elif key == "rhythm":
            low = val.lower()
            if "dash" in low:
                score.rhythm_mode = "dashes"
                for name, count in re.findall(r"([WHqest]\.?)=(\d+)", val):
                    beats = _NOTE_VALUE_BEATS[name[0]] * (1.5 if name.endswith(".") else 1.0)
                    score.dash_table[int(count)] = beats
            elif "column" in low:
                score.rhythm_mode = "columns"
            elif "loose" in low:
                score.rhythm_mode = "loose"


# ------------------------------------------------------------------ bars
def _classify_line_above(line: str):
    toks = line.split()
    if not toks:
        return None
    if all(t.isdigit() for t in toks):
        return "numbers"
    if all(_LETTER_TOKEN.match(t) for t in toks):
        return "letters"
    if all(_CHORD_TOKEN.match(t) for t in toks):
        return "chords"
    return None


def _tokenize(seg: str, string: int) -> list[Token]:
    tokens: list[Token] = []
    for m in re.finditer(r"\d+|[xX]", seg):
        col = m.start()
        run = m.group()
        if not run.isdigit():
            tokens.append(Token(string, col, None, 1))
            continue
        if int(run) > MAX_FRET:
            # not a real fret (e.g. '333'): adjacent single-digit notes
            for k, ch in enumerate(run):
                tokens.append(Token(string, col + k, int(ch), 1))
            continue
        op = None
        prev = tokens[-1] if tokens else None
        if col > 0 and seg[col - 1] in "hpt/\\" and prev is not None \
                and prev.fret is not None and prev.col + prev.width == col - 1:
            op = seg[col - 1]
        tokens.append(Token(string, col, int(run), len(run), op))
    return tokens


def _read_systems(lines: list[str], n_strings_hint: int | None):
    """Yield (rows, body_start, chord_lines) for each system of string lines."""
    i = 0
    n = len(lines)
    while i < n:
        if not _STRING_LINE.match(lines[i]):
            i += 1
            continue
        j = i
        while j < n and _STRING_LINE.match(lines[j]):
            j += 1
        run = lines[i:j]
        size = n_strings_hint if n_strings_hint and len(run) % n_strings_hint == 0 else len(run)
        if not 4 <= size <= 8:
            raise TabError(
                f"found a block of {len(run)} string lines at line {i + 1}; "
                "expected 4-8 (one per string)")
        for k in range(0, len(run), size):
            block = run[k:k + size]
            top = i + k
            matches = [_STRING_LINE.match(b) for b in block]
            body_start = matches[0].start(3)
            rows = [m.group(3).rstrip() for m in matches]
            above: list[tuple[str, str]] = []
            q = top - 1
            while q >= 0 and lines[q].strip() and not lines[q].lstrip().startswith("//") \
                    and not _STRING_LINE.match(lines[q]) and len(above) < 4:
                kind = _classify_line_above(lines[q])
                if kind:
                    above.append((kind, lines[q]))
                q -= 1
            yield rows, body_start, above
        i = j


def parse_tab(
    text: str,
    *,
    tuning: list[str] | None = None,
    capo: int | None = None,
    tempo: float | None = None,
    time_sig: tuple[int, int] | None = None,
) -> TabScore:
    lines = text.splitlines()
    score = TabScore()
    _parse_header(lines, score)
    if tuning:
        score.tuning = list(tuning)
    if capo is not None:
        score.capo = capo
    if tempo is not None:
        score.tempo = tempo
    if time_sig is not None:
        score.time_sig = time_sig

    number = 0
    for rows, body_start, above in _read_systems(lines, len(score.tuning) or None):
        n_strings = len(rows)
        if not score.tuning:
            score.tuning = list(NAMED_TUNINGS[DEFAULT_TUNING_BY_STRINGS.get(n_strings, "STANDARD")])
            score.warnings.append(
                f"no tuning given; assumed {DEFAULT_TUNING_BY_STRINGS.get(n_strings, 'STANDARD')}")
        if n_strings != len(score.tuning):
            raise TabError(
                f"tab has {n_strings} string lines but the tuning has {len(score.tuning)} strings")
        width = max(len(r) for r in rows)
        rows = [r.ljust(width) for r in rows]
        barlines = [c for c in range(width) if all(r[c] == "|" for r in rows)]
        bounds = [-1] + barlines + [width]
        spans = [(bounds[k] + 1, bounds[k + 1]) for k in range(len(bounds) - 1)
                 if bounds[k + 1] - bounds[k] > 1]
        chord_items: list[tuple[int, str]] = []
        for kind, line in above:
            if kind == "chords":
                for m in re.finditer(r"\S+", line):
                    chord_items.append((m.start() - body_start, m.group()))
        for start, end in spans:
            number += 1
            bar = Bar(number=number, width=end - start)
            by_col: dict[int, list[Token]] = {}
            for line_idx, row in enumerate(rows):
                string = n_strings - 1 - line_idx          # top line = highest string
                for tok in _tokenize(row[start:end], string):
                    by_col.setdefault(tok.col, []).append(tok)
            for col in sorted(by_col):
                toks = by_col[col]
                bar.events.append(Event(col, max(t.width for t in toks), toks))
            for col, name in chord_items:
                if start - 1 <= col < end:
                    bar.chords.append((col - start, name))
            bar.chords.sort()
            score.bars.append(bar)

    if not score.bars:
        raise TabError("no tab staff found (expected lines like 'e|--0--2--|')")
    if score.tempo is None:
        score.tempo = 120.0
        score.warnings.append("no // Tempo: header; assumed 120 BPM")
    for bar in score.bars:
        _assign_times(bar, score)
    return score


# ------------------------------------------------------------------ timing
def _assign_times(bar: Bar, score: TabScore) -> None:
    measure = score.measure_beats
    ev = bar.events
    if not ev:
        bar.timing = "empty"
        return
    mode = score.rhythm_mode

    if mode == "dashes" and score.dash_table:
        durs: list[float] = []
        ok = ev[0].col <= 1
        for k, e in enumerate(ev):
            nxt = ev[k + 1].col if k + 1 < len(ev) else bar.width
            dashes = nxt - e.col - e.width
            if dashes not in score.dash_table:
                ok = False
                break
            durs.append(score.dash_table[dashes])
        if ok and sum(durs) <= measure + 1e-6:
            t = 0.0
            for e, d in zip(ev, durs):
                e.start_beats, e.dur_beats = t, d
                t += d
            if sum(durs) < measure - 1e-6:
                bar.timing = "approx"
                bar.timing_note = "dash lengths fill only part of the measure"
            return
        bar.timing_note = "dash lengths do not fit the legend/measure; used column position"

    bar.timing = "exact" if mode == "columns" else "approx"
    if mode != "columns" and not bar.timing_note:
        bar.timing_note = "rhythm not stated in the tab; used column position"
    for k, e in enumerate(ev):
        nxt = ev[k + 1].col if k + 1 < len(ev) else bar.width
        e.start_beats = e.col / bar.width * measure
        e.dur_beats = max((nxt - e.col) / bar.width * measure, 0.0)

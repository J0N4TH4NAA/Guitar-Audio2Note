"""Turn a parsed tab into labels.json / labels.jams (the "kenneth-tab" schema).

Conventions copied from the example files:

* string index 0 is the LOWEST string; ``midi = open_midi[string] + capo + fret``
* a note's ``measure`` is the 0-based measure index
* chord labels are Harte-style (``D:min``, ``A:min7``, ``G:sus2/b3``); the bass
  is a scale degree above the root (``F:min/4`` for Fm over Bb)
* times are seconds; one JAMS ``note_midi`` annotation per string
"""
from __future__ import annotations

import re
from pathlib import Path

from .tabparse import TabScore, note_to_midi, parse_tab

FORMAT = "kenneth-tab"
VERSION = 1

_PCS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_BASS_DEGREE = {1: "b2", 2: "2", 3: "b3", 4: "3", 5: "4", 6: "b5", 7: "5",
                8: "b6", 9: "6", 10: "b7", 11: "7"}
_QUALITY = {
    "": "maj", "maj": "maj", "M": "maj", "m": "min", "min": "min", "-": "min",
    "7": "7", "maj7": "maj7", "M7": "maj7", "m7": "min7", "min7": "min7",
    "sus2": "sus2", "sus4": "sus4", "sus": "sus4", "dim": "dim", "dim7": "dim7",
    "aug": "aug", "+": "aug", "5": "5", "6": "maj6", "m6": "min6",
    "9": "9", "maj9": "maj9", "m9": "min9", "min9": "min9", "m7b5": "hdim7",
    "7sus4": "7(sus4)", "add9": "maj(9)", "11": "11", "m11": "min11",
    "13": "13", "maj13": "maj13", "m13": "min13",
}
_NAME_RE = re.compile(r"^([A-G][#b]?)([^/]*)(?:/([A-G][#b]?))?$")
_ROOT_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
_TEMPLATES = [
    ("", (0, 4, 7)), ("m", (0, 3, 7)), ("7", (0, 4, 7, 10)),
    ("maj7", (0, 4, 7, 11)), ("m7", (0, 3, 7, 10)), ("sus2", (0, 2, 7)),
    ("sus4", (0, 5, 7)), ("dim", (0, 3, 6)), ("aug", (0, 4, 8)), ("5", (0, 7)),
]


def _pc(name: str) -> int:
    return (_PCS[name[0]] + {"#": 1, "b": -1}.get(name[1:], 0)) % 12


def harte(text: str) -> str | None:
    """'Fm/A#' -> 'F:min/4'. None if the quality is not recognised."""
    text = text.replace("♯", "#").replace("♭", "b")
    m = _NAME_RE.match(text)
    if not m:
        return None
    root, qual, bass = m.group(1), m.group(2), m.group(3)
    if qual not in _QUALITY:
        return None
    label = f"{root}:{_QUALITY[qual]}"
    if bass:
        diff = (_pc(bass) - _pc(root)) % 12
        if diff:
            label += "/" + _BASS_DEGREE[diff]
    return label


def infer_chord(pitches: list[tuple[int, float]]) -> str | None:
    """Name the chord of a bar from (midi, weight) pairs; None if unsure."""
    if not pitches:
        return None
    weight = [0.0] * 12
    for midi, w in pitches:
        weight[midi % 12] += w
    total = sum(weight)
    if total <= 0:
        return None
    bass = min(pitches, key=lambda p: p[0])[0] % 12
    best, best_score = None, 0.0
    for root in range(12):
        for suffix, ivs in _TEMPLATES:
            tones = {(root + i) % 12 for i in ivs}
            covered = sum(weight[t] for t in tones)
            missing = sum(1 for t in tones if weight[t] == 0)
            score = covered / total - 0.5 * missing / len(tones)
            if bass == root:
                score += 0.3
            elif bass in tones:
                score += 0.1
            if score > best_score:
                best, best_score = (root, suffix, tones), score
    if best is None or best_score < 0.6:
        return None
    root, suffix, tones = best
    name = _ROOT_NAMES[root] + suffix
    if bass != root and bass in tones:
        name += "/" + _ROOT_NAMES[bass]
    return name


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "song"


def parse_sections(spec: str | None) -> dict[int, str]:
    """'1:Intro,6:Verse 1' -> {1: 'Intro', 6: 'Verse 1'} (1-based measure numbers)."""
    out: dict[int, str] = {}
    for item in (spec or "").split(","):
        if not item.strip():
            continue
        num, sep, name = item.partition(":")
        if not sep or not num.strip().isdigit() or not name.strip():
            raise ValueError(f"bad --sections item {item!r}; use NUMBER:NAME, e.g. 1:Intro,9:Verse")
        out[int(num)] = name.strip()
    return out


def build_labels(
    score: TabScore,
    *,
    offset_s: float = 0.0,
    sections: dict[int, str] | None = None,
    title: str | None = None,
    source_tab: str | None = None,
) -> dict:
    n_sig, d_sig = score.time_sig
    spb = 60.0 / score.tempo                       # seconds per quarter note
    measure_s = score.measure_beats * spb
    beat_s = 4.0 / d_sig * spb
    open_midi = [note_to_midi(n) for n in score.tuning]
    n_strings = len(open_midi)
    sections = sections or {}
    r4 = lambda x: round(float(x), 4)  # noqa: E731

    title = title or score.title or "Untitled"
    flags: list[dict] = []
    measures: list[dict] = []
    flat_notes: list[dict] = []
    flat_marks: list[dict] = []
    chord_points: list[dict] = []
    chords_inferred = False
    tab_has_chords = any(b.chords for b in score.bars)   # names are written only where they change
    part = ""
    sec_starts = sorted(sections)

    for idx, bar in enumerate(score.bars):
        if bar.number in sections:
            part = sections[bar.number]
        start_s = offset_s + idx * measure_s
        notes: list[dict] = []
        marks: list[dict] = []
        by_pos: dict[tuple[int, int], dict] = {}
        for ev in bar.events:
            x = r4(ev.col / bar.width)
            t = r4(ev.start_beats * spb)
            dur = r4(ev.dur_beats * spb)
            for tok in sorted(ev.tokens, key=lambda k: k.string):
                if tok.fret is None:
                    marks.append({"kind": "dead", "string": tok.string, "t": t, "x": x})
                    continue
                midi = open_midi[tok.string] + score.capo + tok.fret
                if not 0 <= midi <= 127:
                    raise ValueError(f"measure {bar.number}: fret {tok.fret} on string "
                                     f"{tok.string} is outside the MIDI range")
                note = {
                    "string": tok.string, "fret": tok.fret, "midi": midi, "t": t, "dur": dur,
                    "grace": False, "slide": False, "slide_in": None, "slide_out": None,
                    "legato": tok.op_before in ("h", "p", "t"), "tie": False, "x": x,
                }
                if tok.op_before in ("/", "\\"):
                    prev_keys = [k for k in by_pos if k[0] == tok.string and k[1] < tok.col]
                    if prev_keys:
                        by_pos[max(prev_keys, key=lambda k: k[1])]["slide"] = True
                by_pos[(tok.string, tok.col)] = note
                notes.append(note)
        notes.sort(key=lambda n: (n["t"], n["string"]))
        marks.sort(key=lambda m: (m["t"], m["string"]))

        # chords: names written in the tab, else inferred from the bar
        chord_entries: list[dict] = []
        if bar.chords:
            for col, text in bar.chords:
                later = [e for e in bar.events if e.col >= col]
                ev = later[0] if later else (bar.events[-1] if bar.events else None)
                t = r4(ev.start_beats * spb) if ev else 0.0
                chord_entries.append({"label": harte(text), "text": text, "t": t,
                                      "x": r4(col / bar.width)})
        elif bar.events and not tab_has_chords:
            pitches = [(open_midi[tk.string] + score.capo + tk.fret, max(e.dur_beats, 0.1))
                       for e in bar.events for tk in e.tokens if tk.fret is not None]
            text = infer_chord(pitches)
            if text:
                chords_inferred = True
                first = bar.events[0]
                chord_entries.append({"label": harte(text), "text": text,
                                      "t": r4(first.start_beats * spb),
                                      "x": r4(first.col / bar.width)})
        for c in chord_entries:
            if c["label"] is None:
                flags.append({"kind": "chord_text", "measure": bar.number, "text": c["text"],
                              "reason": "chord quality not recognised; label left null"})

        mflags: list[str] = []
        if bar.timing == "approx":
            mflags.append("timing_approx")
            flags.append({"kind": "timing", "measure": bar.number, "reason": bar.timing_note})

        measures.append({
            "index": idx, "number": bar.number, "occurrence": 1, "clip": None,
            "start_frame": None, "end_frame": None,
            "start_s": r4(start_s), "end_s": r4(start_s + measure_s), "part": part,
            "barline_left": "start" if idx == 0 else "single", "barline_right": "single",
            "width_px": None, "notes": notes, "marks": marks, "chords": chord_entries,
            "flags": mflags,
        })
        for n in notes:
            flat_notes.append({
                "string": n["string"], "fret": n["fret"], "midi": n["midi"],
                "start_s": r4(start_s + n["t"]), "dur_s": n["dur"], "grace": n["grace"],
                "slide": n["slide"], "slide_in": n["slide_in"], "slide_out": n["slide_out"],
                "legato": n["legato"], "tie": n["tie"], "measure": idx,
            })
        for m in marks:
            flat_marks.append({"kind": m["kind"], "string": m["string"],
                               "start_s": r4(start_s + m["t"]), "measure": idx})
        for c in chord_entries:
            if c["label"] is not None:
                chord_points.append({"time_s": r4(start_s + c["t"]), "label": c["label"],
                                     "measure": idx})

    # barlines: double where a new section starts, final at the end
    for i, m in enumerate(measures):
        nxt = measures[i + 1] if i + 1 < len(measures) else None
        if nxt is None:
            m["barline_right"] = "final"
        elif nxt["part"] != m["part"]:
            m["barline_right"] = "double"
            nxt["barline_left"] = "double"

    total_s = r4(offset_s + len(score.bars) * measure_s)
    flat_notes.sort(key=lambda n: (n["start_s"], n["string"]))
    flat_marks.sort(key=lambda m: (m["start_s"], m["string"]))
    chord_points.sort(key=lambda c: c["time_s"])
    chords = []
    for i, c in enumerate(chord_points):
        end = chord_points[i + 1]["time_s"] if i + 1 < len(chord_points) else total_s
        chords.append({"time_s": c["time_s"], "label": c["label"], "measure": c["measure"],
                       "dur_s": r4(end - c["time_s"])})

    beats = []
    for i in range(len(score.bars)):
        for k in range(n_sig):
            beats.append({"time_s": r4(offset_s + i * measure_s + k * beat_s), "position": k + 1})

    secs = []
    for j, num in enumerate(sec_starts):
        if not 1 <= num <= len(measures):
            continue
        t0 = measures[num - 1]["start_s"]
        t1 = measures[sec_starts[j + 1] - 1]["start_s"] if j + 1 < len(sec_starts) \
            and 1 <= sec_starts[j + 1] <= len(measures) else total_s
        secs.append({"time_s": t0, "name": sections[num], "dur_s": r4(t1 - t0)})

    for w in score.warnings:
        flags.append({"kind": "note", "reason": w})
    if chords_inferred:
        flags.append({"kind": "chords", "reason": "no chord names in the tab; labels inferred "
                      "from the notes of each bar (draft quality)"})
    if offset_s == 0.0:
        flags.append({"kind": "timing", "reason": "times are score times (bar 1 starts at 0 s); "
                      "use --offset to line them up with a recording"})

    return {
        "format": FORMAT, "version": VERSION,
        "meta": {
            "title": title, "song": _slug(title), "video_id": None, "fps": None,
            "duration_s": total_s, "tuning": list(score.tuning), "open_midi": open_midi,
            "capo": score.capo, "tempo_bpm": float(score.tempo),
            "time_signature": [n_sig, d_sig], "time_signature_read": True, "clips": None,
            "source": {"video": None, "url": None, "tab": source_tab,
                       "reader": "guitar2tab export (tab -> labels)"},
            "flags": flags,
        },
        "measures": measures, "notes": flat_notes, "marks": flat_marks,
        "chords": chords, "beats": beats, "sections": secs,
    }


def labels_to_jams(labels: dict) -> dict:
    """Same content as labels.json, laid out as a JAMS file."""
    meta = labels["meta"]
    total = meta["duration_s"]
    n_strings = len(meta["open_midi"])

    def ann(namespace: str, data: list, source: str = "", sandbox: dict | None = None,
            time: float = 0, duration: float | None = None) -> dict:
        return {
            "annotation_metadata": {
                "curator": {"name": "", "email": ""}, "annotator": {}, "version": "",
                "corpus": "", "annotation_tools": "", "annotation_rules": "",
                "validation": "", "data_source": source,
            },
            "namespace": namespace, "data": data,
            "sandbox": sandbox if sandbox is not None else {},
            "time": time, "duration": total if duration is None else duration,
        }

    annotations = []
    for s in range(n_strings):
        data, extra = [], []
        for m in labels["measures"]:
            for i, n in enumerate(m["notes"]):
                if n["string"] != s:
                    continue
                data.append({"time": round(m["start_s"] + n["t"], 4), "duration": n["dur"],
                             "value": float(n["midi"]), "confidence": None})
                extra.append({"measure": m["index"], "i": i, "fret": n["fret"], "t": n["t"],
                              "grace": n["grace"], "slide": n["slide"], "slide_in": n["slide_in"],
                              "slide_out": n["slide_out"], "legato": n["legato"], "tie": n["tie"]})
        annotations.append(ann("note_midi", data, str(s), {"notes": extra}))
    annotations.append(ann("beat", [{"time": b["time_s"], "duration": 0.0, "value": b["position"],
                                     "confidence": None} for b in labels["beats"]]))
    annotations.append(ann("chord", [{"time": c["time_s"], "duration": c["dur_s"],
                                      "value": c["label"], "confidence": None}
                                     for c in labels["chords"]]))
    annotations.append(ann("segment_open", [{"time": s["time_s"], "duration": s["dur_s"],
                                             "value": s["name"], "confidence": None}
                                            for s in labels["sections"]]))
    annotations.append(ann("tempo", [{"time": 0.0, "duration": total, "value": meta["tempo_bpm"],
                                      "confidence": 1.0}]))

    gtab_meta = {k: meta[k] for k in ("song", "video_id", "fps", "tuning", "open_midi", "capo",
                                      "tempo_bpm", "time_signature", "time_signature_read",
                                      "clips", "source", "flags")}
    light_measures = []
    for m in labels["measures"]:
        light_measures.append({
            **{k: m[k] for k in ("index", "number", "occurrence", "clip", "start_frame",
                                 "end_frame", "start_s", "end_s", "part", "barline_left",
                                 "barline_right", "width_px", "flags")},
            "chords": [{"text": c["text"], "x": c["x"]} for c in m["chords"]],
            "note_x": [n["x"] for n in m["notes"]],
            "marks": [{"kind": k["kind"], "string": k["string"], "t": k["t"], "x": k["x"]}
                      for k in m["marks"]],
        })
    return {
        "annotations": annotations,
        "file_metadata": {"title": meta["title"], "artist": "", "release": "", "duration": total,
                          "identifiers": {}, "jams_version": "0.3.5"},
        "sandbox": {"gtab": {"format": FORMAT, "version": VERSION, "meta": gtab_meta,
                             "measures": light_measures}},
    }


def tab_file_to_labels(
    tab_path: str | Path,
    *,
    tuning: list[str] | None = None,
    capo: int | None = None,
    tempo: float | None = None,
    time_sig: tuple[int, int] | None = None,
    offset_s: float = 0.0,
    sections: dict[int, str] | None = None,
    title: str | None = None,
) -> tuple[dict, TabScore]:
    text = Path(tab_path).read_text(encoding="utf-8")
    score = parse_tab(text, tuning=tuning, capo=capo, tempo=tempo, time_sig=time_sig)
    labels = build_labels(score, offset_s=offset_s, sections=sections, title=title,
                          source_tab=Path(tab_path).name)
    return labels, score

"""Test helpers: write labels as a gtrsnipe-style tab (columns layout)."""
from __future__ import annotations

STRING_LABELS_6 = ["e", "B", "G", "D", "A", "E"]


def labels_to_tab(labels: dict, *, per_row: int = 3, slots: int = 64,
                  with_chords: bool = True) -> str:
    meta = labels["meta"]
    n_str = len(meta["open_midi"])
    n_sig, d_sig = meta["time_signature"]
    spb = 60.0 / meta["tempo_bpm"]
    measure_s = n_sig * 4 / d_sig * spb
    out = [f"// Title: {meta['title']}", f"// Tempo: {meta['tempo_bpm']} BPM",
           f"// Time: {n_sig}/{d_sig}", f"// Tuning: {','.join(meta['tuning'])}"]
    if meta["capo"]:
        out.append(f"// Capo: {meta['capo']}")
    out += ["// Rhythm: columns", ""]
    bars = []
    for m in labels["measures"]:
        grid = [["-"] * slots for _ in range(n_str)]
        for n in m["notes"]:
            slot = min(slots - 1, int(round(n["t"] / measure_s * slots)))
            grid[n["string"]][slot] = str(n["fret"])
        for k in m["marks"]:
            slot = min(slots - 1, int(round(k["t"] / measure_s * slots)))
            grid[k["string"]][slot] = "x"
        chords = [(min(slots - 1, int(round(c["t"] / measure_s * slots))), c["text"])
                  for c in m["chords"]]
        bars.append((grid, chords))
    labels_ = STRING_LABELS_6 if n_str == 6 else [f"S{i}" for i in range(n_str)][::-1]
    for r in range(0, len(bars), per_row):
        chunk = bars[r:r + per_row]
        if with_chords:
            line = [" "] * (2 + len(chunk) * (slots + 1))
            for b, (_, chords) in enumerate(chunk):
                for slot, text in chords:
                    pos = 2 + b * (slots + 1) + slot
                    for i, ch in enumerate(text):
                        if pos + i < len(line):
                            line[pos + i] = ch
            out.append("".join(line).rstrip())
        for line_idx in range(n_str):
            string = n_str - 1 - line_idx
            body = "|".join("".join(g[string]) for g, _ in chunk)
            out.append(f"{labels_[line_idx]}|{body}|")
        out.append("")
    return "\n".join(out)

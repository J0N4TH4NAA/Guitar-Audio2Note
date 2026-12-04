"""Render labels (see labels.py) as a tab PDF in the style of the example labels.pdf.

A4 landscape, title top centre, tuning/capo top right, tempo mark, chord names
over the staff, section bars, fret numbers on string lines, X for dead notes,
arcs for hammer-ons/pull-offs.  Uses matplotlib only (already installed with
piano-transcription-inference) and its bundled DejaVu fonts, which have the
musical symbols.
"""
from __future__ import annotations

from pathlib import Path

from .tabparse import NAMED_TUNINGS

PAGE_W, PAGE_H = 842.0, 595.0      # A4 landscape in points
MARGIN = 40.0
STRING_GAP = 11.0
SERIF = "DejaVu Serif"
SANS = "DejaVu Sans"


def _tuning_label(tuning: list[str]) -> str:
    for name, notes in NAMED_TUNINGS.items():
        if [n.lower() for n in notes] == [n.lower() for n in tuning]:
            return name.replace("_", " ").title()
    return " ".join(tuning)


def _flatsharp(text: str) -> str:
    """Chord text -> typographic sharps/flats (a 'b' only counts after a note letter)."""
    out = []
    for i, ch in enumerate(text):
        if ch == "#":
            out.append("♯")
        elif ch == "b" and i > 0 and text[i - 1] in "ABCDEFG" and (i == 1 or text[i - 2] == "/"):
            out.append("♭")
        else:
            out.append(ch)
    return "".join(out)


def _rows(measures: list[dict], per_row: int) -> list[list[dict]]:
    rows: list[list[dict]] = []
    current: list[dict] = []
    prev_part = None
    for m in measures:
        new_section = prev_part is not None and m["part"] != prev_part
        if current and (len(current) >= per_row or new_section):
            rows.append(current)
            current = []
        current.append(m)
        prev_part = m["part"]
    if current:
        rows.append(current)
    return rows


def render_pdf(labels: dict, path: str | Path, measures_per_row: int = 3) -> int:
    """Write the PDF; returns the number of pages."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import FancyArrowPatch, Rectangle

    plt.rcParams["pdf.fonttype"] = 42
    meta = labels["meta"]
    measures = labels["measures"]
    n_str = len(meta["open_midi"])
    staff_h = (n_str - 1) * STRING_GAP
    usable_w = PAGE_W - 2 * MARGIN
    clef_w = 34.0
    rows = _rows(measures, measures_per_row)

    pages: list = []
    state: dict = {}

    def new_page(first: bool):
        fig = plt.figure(figsize=(PAGE_W / 72, PAGE_H / 72))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, PAGE_W)
        ax.set_ylim(PAGE_H, 0)
        ax.axis("off")
        pages.append(fig)
        state["ax"] = ax
        y = MARGIN
        if first:
            ax.text(PAGE_W / 2, y + 10, meta["title"], ha="center", va="center",
                    fontsize=15, fontweight="bold", family=SERIF)
            ax.text(PAGE_W - MARGIN, y + 2, f"Tuning: {_tuning_label(meta['tuning'])}",
                    ha="right", va="center", fontsize=7.5, fontweight="bold", family=SANS)
            if meta["capo"]:
                ax.text(PAGE_W - MARGIN, y + 14, f"Capo: Fret {meta['capo']}",
                        ha="right", va="center", fontsize=7.5, fontweight="bold", family=SANS)
            y += 38
            ax.text(MARGIN + 18, y, f"♩ = {meta['tempo_bpm']:g}", ha="left", va="center",
                    fontsize=10, fontweight="bold", family=SERIF)
            y += 14
            if meta["capo"]:
                ax.text(MARGIN + 18, y, f"Capo. fret {meta['capo']}", ha="left", va="center",
                        fontsize=7.5, family=SERIF)
                y += 10
            y += 8
        state["y"] = y

    def barline(ax, x, y0, y1, kind):
        ax.plot([x, x], [y0, y1], color="black", lw=0.8, solid_capstyle="butt")
        if kind == "double":
            ax.plot([x + 3, x + 3], [y0, y1], color="black", lw=0.8, solid_capstyle="butt")
        elif kind == "final":
            ax.plot([x + 3, x + 3], [y0, y1], color="black", lw=2.4, solid_capstyle="butt")

    for r_idx, row in enumerate(rows):
        has_header = bool(row[0]["part"]) and (r_idx == 0 or rows[r_idx - 1][-1]["part"] != row[0]["part"])
        row_h = (22 if has_header else 0) + 20 + staff_h + 28
        if r_idx == 0:
            new_page(first=True)
        elif state["y"] + row_h > PAGE_H - 26:
            new_page(first=False)
        ax, y = state["ax"], state["y"]

        if has_header:
            ax.add_patch(Rectangle((MARGIN, y), usable_w, 16, facecolor="#222222", lw=0))
            ax.text(MARGIN + 8, y + 8.5, row[0]["part"], color="white", ha="left", va="center",
                    fontsize=9, fontweight="bold", family=SANS)
            y += 22
        chord_y = y + 8
        top = y + 20
        bottom = top + staff_h
        first_row = r_idx == 0
        left = MARGIN + (clef_w if first_row else 0)
        bar_w = (usable_w - (clef_w if first_row else 0)) / measures_per_row
        right = left + bar_w * len(row)

        for k in range(n_str):
            ax.plot([MARGIN, right], [top + k * STRING_GAP] * 2,
                    color="#444444", lw=0.5, solid_capstyle="butt")
        if first_row:
            for j, ch in enumerate("TAB"):
                ax.text(MARGIN + 11, top + staff_h * (0.22 + 0.28 * j), ch, ha="center",
                        va="center", fontsize=11, fontweight="bold", family=SANS)
            n_sig, d_sig = meta["time_signature"]
            ax.text(MARGIN + 26, top + staff_h * 0.27, str(n_sig), ha="center", va="center",
                    fontsize=14, fontweight="bold", family=SANS)
            ax.text(MARGIN + 26, top + staff_h * 0.73, str(d_sig), ha="center", va="center",
                    fontsize=14, fontweight="bold", family=SANS)
            barline(ax, MARGIN, top, bottom, "single")
            barline(ax, left - 2, top, bottom, "single")
        else:
            barline(ax, left, top, bottom, row[0]["barline_left"] if row[0]["barline_left"] != "start" else "single")

        for k, m in enumerate(row):
            bx = left + k * bar_w
            ax.text(bx + 2, top - 6, str(m["number"]), ha="left", va="center", fontsize=5.5,
                    color="#888888", family=SANS)
            barline(ax, bx + bar_w, top, bottom, m["barline_right"])
            inner0, inner_w = bx + 8, bar_w - 16

            def px(frac):
                return inner0 + min(max(frac, 0.0), 1.0) * inner_w

            for c in m["chords"]:
                ax.text(max(bx + 2, px(c["x"]) - 4), chord_y, _flatsharp(c["text"]), ha="left",
                        va="center", fontsize=10.5, family=SERIF)
            placed: dict[int, list[tuple[float, float]]] = {}
            for n in m["notes"]:
                y_s = top + (n_str - 1 - n["string"]) * STRING_GAP
                x_n = px(n["x"])
                ax.text(x_n, y_s, str(n["fret"]), ha="center", va="center", fontsize=8.5,
                        family=SANS, zorder=3,
                        bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"))
                placed.setdefault(n["string"], []).append((x_n, y_s))
                if n["legato"] and len(placed[n["string"]]) > 1:
                    (x_a, _), (x_b, _) = placed[n["string"]][-2], placed[n["string"]][-1]
                    ax.add_patch(FancyArrowPatch((x_a + 2, y_s - 6), (x_b - 2, y_s - 6),
                                                 connectionstyle="arc3,rad=-0.7",
                                                 arrowstyle="-", lw=0.6, color="black"))
            for n_idx, n in enumerate(m["notes"]):
                if n["slide"]:
                    same = [q for q in m["notes"][n_idx + 1:] if q["string"] == n["string"]]
                    if same:
                        y_s = top + (n_str - 1 - n["string"]) * STRING_GAP
                        x_a, x_b = px(n["x"]) + 5, px(same[0]["x"]) - 5
                        up = same[0]["fret"] >= n["fret"]
                        ax.plot([x_a, x_b], [y_s + (2 if up else -2), y_s - (2 if up else -2)],
                                color="black", lw=0.7)
            for mk in m["marks"]:
                y_s = top + (n_str - 1 - mk["string"]) * STRING_GAP
                ax.text(px(mk["x"]), y_s, "X", ha="center", va="center", fontsize=8.5,
                        family=SANS, zorder=3,
                        bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
        state["y"] = bottom + 28

    path = Path(path)
    with PdfPages(path) as pdf:
        for fig in pages:
            pdf.savefig(fig)
            plt.close(fig)
    return len(pages)

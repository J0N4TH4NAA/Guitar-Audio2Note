"""tab -> labels.json + labels.jams + labels.pdf in one call."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .labels import labels_to_jams, tab_file_to_labels
from .tabparse import NAMED_TUNINGS


@dataclass
class ExportReport:
    files: list[Path] = field(default_factory=list)
    bars: int = 0
    notes: int = 0
    dead_marks: int = 0
    chords: int = 0
    approx_bars: list[int] = field(default_factory=list)
    pages: int = 0
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"{self.bars} bars, {self.notes} notes, {self.dead_marks} dead-note marks, "
                 f"{self.chords} chord labels"]
        if self.approx_bars:
            shown = ", ".join(map(str, self.approx_bars[:12]))
            more = "" if len(self.approx_bars) <= 12 else f" (+{len(self.approx_bars) - 12} more)"
            lines.append(f"timing is approximate in {len(self.approx_bars)} bar(s): {shown}{more}")
        else:
            lines.append("timing is exact in every bar")
        lines += [f"note: {w}" for w in self.warnings]
        return "\n".join(lines)


def resolve_tuning(name: str | None, pitches: str | None) -> list[str] | None:
    if pitches:
        return [p.strip() for p in pitches.split(",") if p.strip()]
    if name:
        key = name.strip().upper().replace(" ", "_")
        if key not in NAMED_TUNINGS:
            raise ValueError(f"unknown tuning {name!r}; known: {', '.join(NAMED_TUNINGS)}")
        return list(NAMED_TUNINGS[key])
    return None


def export_tab(
    tab_path: str | Path,
    out_dir: str | Path,
    *,
    formats: tuple[str, ...] = ("json", "jams", "pdf"),
    tuning: list[str] | None = None,
    capo: int | None = None,
    tempo: float | None = None,
    time_sig: tuple[int, int] | None = None,
    offset_s: float = 0.0,
    sections: dict[int, str] | None = None,
    title: str | None = None,
    measures_per_row: int = 3,
    stem: str = "labels",
) -> ExportReport:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels, score = tab_file_to_labels(
        tab_path, tuning=tuning, capo=capo, tempo=tempo, time_sig=time_sig,
        offset_s=offset_s, sections=sections, title=title)
    report = ExportReport(
        bars=len(labels["measures"]), notes=len(labels["notes"]), dead_marks=len(labels["marks"]),
        chords=len(labels["chords"]),
        approx_bars=[b.number for b in score.bars if b.timing == "approx"],
        warnings=list(score.warnings))
    if "json" in formats:
        p = out / f"{stem}.json"
        p.write_text(json.dumps(labels, indent=1, ensure_ascii=False), encoding="utf-8")
        report.files.append(p)
    if "jams" in formats:
        p = out / f"{stem}.jams"
        p.write_text(json.dumps(labels_to_jams(labels), indent=2, ensure_ascii=False),
                     encoding="utf-8")
        report.files.append(p)
    if "pdf" in formats:
        from .tabpdf import render_pdf
        p = out / f"{stem}.pdf"
        report.pages = render_pdf(labels, p, measures_per_row=measures_per_row)
        report.files.append(p)
    return report

"""Command line: guitar2tab {run,transcribe,tab,evaluate,doctor}."""
from __future__ import annotations

import argparse
import importlib
import shutil
import sys
from pathlib import Path

from . import __version__
from .clean import clean_notes
from .evaluate import evaluate
from .export import export_tab, resolve_tuning
from .labels import parse_sections
from .midiio import MidiError, read_notes, write_notes
from . import pipeline
from .pipeline import PipelineError


def _add_clean_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("note clean-up (before tab conversion)")
    g.add_argument("--min-duration", type=float, default=0.05, metavar="SEC",
                   help="drop notes shorter than this (default 0.05)")
    g.add_argument("--min-velocity", type=int, default=1, metavar="V",
                   help="drop notes quieter than this MIDI velocity (default 1 = keep all)")
    g.add_argument("--min-pitch", type=int, default=None, metavar="MIDI",
                   help="drop notes below this MIDI note number (E2 = 40)")
    g.add_argument("--max-pitch", type=int, default=None, metavar="MIDI",
                   help="drop notes above this MIDI note number (E6 = 88)")
    g.add_argument("--merge-gap", type=float, default=0.0, metavar="SEC",
                   help="join same-pitch notes closer than this (default 0 = off)")
    g.add_argument("--bpm", default="120", metavar="N|auto",
                   help="song tempo used to place notes on beats (default 120; "
                        "'auto' = rough librosa estimate). Set this to the real tempo.")


def _add_model_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("transcription model")
    g.add_argument("--device", default=None, choices=["auto", "cpu", "cuda", "mps"],
                   help="default: cuda if available, else cpu (mps only if you ask; it can crash)")
    g.add_argument("--batch-size", type=int, default=8)
    g.add_argument("--checkpoint", default=None,
                   help="checkpoint file, or 'user/repo/file.pth' on Hugging Face "
                        "(default: guitar-gaps.pth from xavriley/midi-transcription-models)")
    g.add_argument("--separate", action="store_true",
                   help="first isolate the guitar stem from a full mix with Demucs")


def _add_labels_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("labels (labels.json / labels.jams / labels.pdf)")
    g.add_argument("--offset", type=float, default=0.0, metavar="SEC",
                   help="seconds from the start of the recording to bar 1 (default 0)")
    g.add_argument("--sections", default=None, metavar="N:NAME,...",
                   help="section starts by bar number, e.g. '1:Intro,9:Verse 1,17:Chorus'")
    g.add_argument("--measures-per-row", type=int, default=3,
                   help="bars per row in labels.pdf (default 3)")
    g.add_argument("--title", default=None,
                   help="song title for the labels (default: the tab's // Title:)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="guitar2tab",
        description="Guitar audio -> MIDI -> ASCII tab. Anything after a bare `--` "
                    "is passed to gtrsnipe, e.g.  guitar2tab run a.wav -o a.tab -- --tuning DROP_D",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="audio -> MIDI -> tab (the whole pipeline)")
    run.add_argument("audio")
    run.add_argument("-o", "--output", required=True, help="output .tab file")
    run.add_argument("--labels-dir", default=None, metavar="DIR",
                     help="also write labels.json/.jams/.pdf into DIR (adds --name-chords to gtrsnipe)")
    _add_model_args(run)
    _add_clean_args(run)
    _add_labels_args(run)

    tr = sub.add_parser("transcribe", help="audio -> raw MIDI only")
    tr.add_argument("audio")
    tr.add_argument("-o", "--output", required=True, help="output .mid file")
    _add_model_args(tr)

    tab = sub.add_parser("tab", help="existing MIDI -> tab (clean-up + gtrsnipe)")
    tab.add_argument("midi")
    tab.add_argument("-o", "--output", required=True, help="output .tab file")
    tab.add_argument("--labels-dir", default=None, metavar="DIR",
                     help="also write labels.json/.jams/.pdf into DIR (adds --name-chords to gtrsnipe)")
    _add_clean_args(tab)
    _add_labels_args(tab)

    ev = sub.add_parser("evaluate", help="score a transcribed MIDI against a reference MIDI")
    ev.add_argument("reference", help="ground-truth .mid")
    ev.add_argument("estimate", help="transcribed .mid")
    ev.add_argument("--onset-tol", type=float, default=0.05, metavar="SEC",
                    help="onset tolerance in seconds (default 0.05 = the usual 50 ms)")

    ex = sub.add_parser("export", help="a .tab -> labels.json + labels.jams + labels.pdf")
    ex.add_argument("tab", help="input ASCII tab (e.g. written by gtrsnipe)")
    ex.add_argument("-o", "--output-dir", default=None,
                    help="output folder (default: <tab name>_labels next to the tab)")
    ex.add_argument("--only", default="json,jams,pdf", help="comma list of json,jams,pdf")
    ex.add_argument("--tempo", type=float, default=None, help="override // Tempo: (BPM)")
    ex.add_argument("--time", default=None, metavar="N/D", help="override // Time: (e.g. 3/4)")
    ex.add_argument("--capo", type=int, default=None, help="override // Capo:")
    ex.add_argument("--tuning", default=None, help="tuning name (STANDARD, DROP_D, ...)")
    ex.add_argument("--tuning-pitches", default=None, metavar="LOW,..,HIGH",
                    help="custom tuning, low string to high, e.g. D2,A2,D3,G3,B3,E4")
    _add_labels_args(ex)

    doc = sub.add_parser("doctor", help="check that everything is installed and reachable")
    doc.add_argument("--offline", action="store_true", help="skip the Hugging Face check")
    return parser


def split_passthrough(argv: list[str]) -> tuple[list[str], list[str]]:
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1:]
    return argv, []


def _resolve_bpm(value: str, audio: Path | None) -> float:
    if str(value).lower() == "auto":
        if audio is None:
            raise PipelineError("--bpm auto needs audio input; give a number instead")
        bpm = pipeline.estimate_bpm(audio)
        print(f"Estimated tempo: {bpm:.1f} BPM (rough; pass --bpm N if you know it)")
        return bpm
    try:
        bpm = float(value)
    except ValueError as exc:
        raise PipelineError(f"--bpm must be a number or 'auto', got {value!r}") from exc
    if bpm <= 0:
        raise PipelineError("--bpm must be positive")
    return bpm


def _clean_and_write(raw_mid: Path, clean_mid: Path, args, audio: Path | None) -> None:
    notes = read_notes(raw_mid)
    cleaned, report = clean_notes(
        notes,
        min_duration=args.min_duration,
        min_velocity=args.min_velocity,
        min_pitch=args.min_pitch,
        max_pitch=args.max_pitch,
        merge_gap=args.merge_gap,
    )
    print("Clean-up:", report.summary())
    if not cleaned:
        raise PipelineError(
            "No notes left to turn into a tab. The recording may be silent, "
            "too noisy, or not solo guitar."
        )
    write_notes(cleaned, clean_mid, bpm=_resolve_bpm(args.bpm, audio))


def _with_chord_names(args, extra: list[str]) -> list[str]:
    if getattr(args, "labels_dir", None) and "--name-chords" not in extra:
        return [*extra, "--name-chords"]
    return extra


def _do_export(tab: Path, out_dir: Path, args, *, formats=("json", "jams", "pdf"),
               title=None, tempo=None, time_sig=None, capo=None, tuning=None) -> None:
    try:
        sections = parse_sections(args.sections)
        report = export_tab(
            tab, out_dir, formats=formats, tuning=tuning, capo=capo, tempo=tempo,
            time_sig=time_sig, offset_s=args.offset, sections=sections, title=title,
            measures_per_row=args.measures_per_row)
    except ValueError as exc:      # TabError is a ValueError
        raise PipelineError(str(exc)) from exc
    for f in report.files:
        print(f"Wrote {f}")
    print(report.summary())


def _maybe_export(args, out_tab: Path) -> None:
    if getattr(args, "labels_dir", None):
        _do_export(out_tab, Path(args.labels_dir), args, title=args.title)


def cmd_export(args, extra: list[str]) -> int:
    tab = Path(args.tab)
    if not tab.exists():
        raise PipelineError(f"tab file not found: {tab}")
    formats = tuple(x.strip() for x in args.only.split(",") if x.strip())
    bad = [x for x in formats if x not in ("json", "jams", "pdf")]
    if bad or not formats:
        raise PipelineError("--only takes a comma list of json, jams, pdf")
    time_sig = None
    if args.time:
        try:
            n, d = args.time.split("/")
            time_sig = (int(n), int(d))
        except ValueError as exc:
            raise PipelineError("--time must look like 4/4") from exc
    try:
        tuning = resolve_tuning(args.tuning, args.tuning_pitches)
    except ValueError as exc:
        raise PipelineError(str(exc)) from exc
    out_dir = Path(args.output_dir) if args.output_dir else tab.with_name(tab.stem + "_labels")
    _do_export(tab, out_dir, args, formats=formats, title=args.title, tempo=args.tempo,
               time_sig=time_sig, capo=args.capo, tuning=tuning)
    return 0


def cmd_run(args, extra: list[str]) -> int:
    audio = Path(args.audio)
    if not audio.exists():
        raise PipelineError(f"audio file not found: {audio}")
    out_tab = Path(args.output)
    out_tab.parent.mkdir(parents=True, exist_ok=True)
    raw_mid = out_tab.with_suffix(".raw.mid")
    clean_mid = out_tab.with_suffix(".clean.mid")

    source = audio
    if args.separate:
        print("Separating guitar stem with Demucs ...")
        source = pipeline.separate_guitar(audio, out_tab.parent / (out_tab.stem + "_stems"))
    print(f"Transcribing {source} ...")
    pipeline.audio_to_midi(source, raw_mid, device=args.device,
                           batch_size=args.batch_size, checkpoint=args.checkpoint)
    print(f"Raw MIDI: {raw_mid}")
    _clean_and_write(raw_mid, clean_mid, args, source)
    print(f"Cleaned MIDI: {clean_mid}")
    pipeline.midi_to_tab(clean_mid, out_tab, _with_chord_names(args, extra))
    print(f"Tab: {out_tab}")
    _maybe_export(args, out_tab)
    return 0


def cmd_transcribe(args, extra: list[str]) -> int:
    audio = Path(args.audio)
    if not audio.exists():
        raise PipelineError(f"audio file not found: {audio}")
    source = audio
    if args.separate:
        source = pipeline.separate_guitar(audio, Path(args.output).parent / (Path(args.output).stem + "_stems"))
    pipeline.audio_to_midi(source, Path(args.output), device=args.device,
                           batch_size=args.batch_size, checkpoint=args.checkpoint)
    print(f"MIDI: {args.output}")
    return 0


def cmd_tab(args, extra: list[str]) -> int:
    midi = Path(args.midi)
    if not midi.exists():
        raise PipelineError(f"MIDI file not found: {midi}")
    out_tab = Path(args.output)
    out_tab.parent.mkdir(parents=True, exist_ok=True)
    clean_mid = out_tab.with_suffix(".clean.mid")
    if clean_mid.resolve() == midi.resolve():
        raise PipelineError("output name would overwrite the input MIDI; choose another -o")
    _clean_and_write(midi, clean_mid, args, None)
    pipeline.midi_to_tab(clean_mid, out_tab, _with_chord_names(args, extra))
    print(f"Tab: {out_tab}")
    _maybe_export(args, out_tab)
    return 0


def cmd_evaluate(args, extra: list[str]) -> int:
    ref = read_notes(args.reference)
    est = read_notes(args.estimate)
    print(evaluate(ref, est, onset_tol=args.onset_tol).report())
    return 0


def cmd_doctor(args, extra: list[str]) -> int:
    ok = True

    def check(label: str, good: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= good
        print(f"[{'ok' if good else 'FAIL'}] {label}{(' - ' + detail) if detail else ''}")

    check("Python >= 3.10", sys.version_info >= (3, 10), sys.version.split()[0])
    if sys.version_info >= (3, 13):
        print("[warn] Python 3.13+: torch/numba wheels may be missing; 3.10-3.12 is safest")
    for mod in ("torch", "librosa", "huggingface_hub", "piano_transcription_inference"):
        try:
            m = importlib.import_module(mod)
            check(f"import {mod}", True, getattr(m, "__version__", ""))
        except Exception as exc:  # noqa: BLE001
            check(f"import {mod}", False, f"{type(exc).__name__}: {exc}")
    check("gtrsnipe on PATH", shutil.which("gtrsnipe") is not None,
          shutil.which("gtrsnipe") or "pip install 'git+https://github.com/scottvr/gtrsnipe.git'")
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[info] inference device: {dev}")
    except Exception:  # noqa: BLE001
        pass
    if not args.offline:
        try:
            from huggingface_hub import list_repo_files
            files = list_repo_files("xavriley/midi-transcription-models")
            check("Hugging Face repo reachable", True, f"{len(files)} files")
            check("guitar checkpoint present (guitar-gaps.pth)", "guitar-gaps.pth" in files,
                  "" if "guitar-gaps.pth" in files else "available: " + ", ".join(sorted(files)))
        except Exception as exc:  # noqa: BLE001
            check("Hugging Face repo reachable", False, f"{type(exc).__name__}: {exc}")
    print("\nAll checks passed." if ok else "\nSome checks failed - fix those first.")
    return 0 if ok else 1


COMMANDS = {"run": cmd_run, "transcribe": cmd_transcribe, "tab": cmd_tab,
            "export": cmd_export, "evaluate": cmd_evaluate, "doctor": cmd_doctor}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    own, extra = split_passthrough(argv)
    args = build_parser().parse_args(own)
    if extra and args.command not in ("run", "tab"):
        print("error: arguments after `--` only apply to `run` and `tab`", file=sys.stderr)
        return 2
    try:
        return COMMANDS[args.command](args, extra)
    except (PipelineError, MidiError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())

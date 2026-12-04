import collections
import contextlib
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from guitar2tab import cli, pipeline
from guitar2tab.labels import build_labels, harte, infer_chord, labels_to_jams, parse_sections
from guitar2tab.tabparse import TabError, note_to_midi, parse_tab
from tests.helpers import labels_to_tab

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ROOT / "samples" / "attention_reference" / "labels.json"

HEADER = """// Title: T
// Tempo: 120.0 BPM
// Time: 4/4
// Tuning: E2,A2,D3,G3,B3,E4
"""
EMPTY = "-" * 16


def staff(rows: dict[str, list[str]], labels="eBGDAE") -> str:
    """rows: label -> list of bar bodies (same count)."""
    n = len(next(iter(rows.values())))
    out = []
    for lab in labels:
        bars = rows.get(lab, [EMPTY] * n)
        out.append(f"{lab}|" + "|".join(bars) + "|")
    return "\n".join(out)


ODE = HEADER + "// Rhythm: dash-count, base 1/8   (e=1 e.=2 q=3 q.=4 H=5 H.=6 W=7)\n\n" + staff({
    "e": ["-" * 17] * 3 + ["-" * 14],
    "B": ["-5---5---6---8---", "-8---6---5---3---", "-1---1---3---5---", "-5----3-3-----"],
    "G": ["-" * 17] * 3 + ["-" * 14], "D": ["-" * 17] * 3 + ["-" * 14],
    "A": ["-" * 17] * 3 + ["-" * 14], "E": ["-" * 17] * 3 + ["-" * 14],
}) + "\n"


class Timing(unittest.TestCase):
    def test_dash_count_layout_from_the_gtrsnipe_readme(self):
        sc = parse_tab(ODE)
        self.assertEqual([b.timing for b in sc.bars], ["exact"] * 4)
        last = [(e.start_beats, e.dur_beats, e.tokens[0].fret) for e in sc.bars[3].events]
        self.assertEqual(last, [(0.0, 1.5, 5), (1.5, 0.5, 3), (2.0, 2.0, 3)])
        L = build_labels(sc)
        self.assertEqual(L["meta"]["duration_s"], 8.0)           # 4 bars x 2 s at 120 BPM
        n = L["notes"][-3:]
        self.assertEqual([(x["start_s"], x["dur_s"], x["midi"]) for x in n],
                         [(6.0, 0.75, 64), (6.75, 0.25, 62), (7.0, 1.0, 62)])

    def test_columns_layout_is_exact(self):
        text = HEADER + "// Rhythm: columns\n\n" + staff({"e": ["0---1---2---3---"]}) + "\n"
        sc = parse_tab(text)
        self.assertEqual(sc.bars[0].timing, "exact")
        self.assertEqual([e.start_beats for e in sc.bars[0].events], [0.0, 1.0, 2.0, 3.0])

    def test_loose_or_unstated_rhythm_is_flagged_approximate(self):
        text = HEADER + "\n" + staff({"e": ["0---1---2---3---"]}) + "\n"
        L = build_labels(parse_tab(text))
        self.assertIn("timing_approx", L["measures"][0]["flags"])
        self.assertTrue(any(f.get("kind") == "timing" and f.get("measure") == 1
                            for f in L["meta"]["flags"]))

    def test_dash_bar_that_does_not_add_up_falls_back_and_is_flagged(self):
        text = (HEADER + "// Rhythm: dash-count, base 1/8   (e=1 q=3 H=5)\n\n"
                + staff({"e": ["-0--------------"]}) + "\n")          # gap of 14 not in legend
        sc = parse_tab(text)
        self.assertEqual(sc.bars[0].timing, "approx")

    def test_time_signature_and_tempo_set_bar_length(self):
        text = (HEADER.replace("120.0", "90.0").replace("4/4", "3/4")
                + "// Rhythm: columns\n\n" + staff({"e": ["0-----------"]}) + "\n")
        L = build_labels(parse_tab(text))
        self.assertAlmostEqual(L["measures"][0]["end_s"], 3 * 60 / 90, places=3)
        self.assertEqual([b["position"] for b in L["beats"]], [1, 2, 3])


class Notes(unittest.TestCase):
    def labels(self, rows, header=HEADER + "// Rhythm: columns\n\n", **kw):
        return build_labels(parse_tab(header + staff(rows) + "\n", **kw))

    def test_string_index_is_lowest_first_and_midi_includes_capo(self):
        L = self.labels({"e": ["0---------------"], "E": ["3---------------"]},
                        header=HEADER + "// Capo: 2\n// Rhythm: columns\n\n")
        by_string = {n["string"]: n for n in L["notes"]}
        self.assertEqual(by_string[0]["midi"], 40 + 2 + 3)       # low E string
        self.assertEqual(by_string[5]["midi"], 64 + 2 + 0)       # high e string
        self.assertEqual(L["meta"]["capo"], 2)

    def test_two_digit_frets_and_implausible_runs(self):
        L = self.labels({"e": ["12--------------"], "B": ["333-------------"]})
        frets = sorted((n["string"], n["fret"]) for n in L["notes"])
        self.assertEqual(frets, [(4, 3), (4, 3), (4, 3), (5, 12)])

    def test_hammer_pull_slide_and_dead_notes(self):
        L = self.labels({"e": ["3h5-------5p3----"], "B": ["1/3-------x-------"],
                         "E": ["x---------------"]})
        legato = [n for n in L["notes"] if n["legato"]]
        self.assertEqual(sorted((n["string"], n["fret"]) for n in legato), [(5, 3), (5, 5)])
        slid = [n for n in L["notes"] if n["slide"]]
        self.assertEqual([(n["string"], n["fret"]) for n in slid], [(4, 1)])
        self.assertEqual(sorted((m["string"], m["kind"]) for m in L["marks"]),
                         [(0, "dead"), (4, "dead")])

    def test_custom_tuning_and_bass(self):
        text = ("// Tempo: 100 BPM\n// Time: 4/4\n// Tuning: E1,A1,D2,G2\n// Rhythm: columns\n\n"
                "G|0---------------|\nD|----------------|\nA|----------------|\nE|--------3-------|\n")
        L = build_labels(parse_tab(text))
        self.assertEqual(L["meta"]["open_midi"], [28, 33, 38, 43])
        self.assertEqual(sorted(n["midi"] for n in L["notes"]), [31, 43])

    def test_older_high_to_low_tuning_header_and_named_tuning(self):
        sc = parse_tab("// Tempo: 100 BPM\n// Tuning (High to Low): G2 D2 A1 E1\n\n"
                       "G|0---------------|\nD|----------------|\nA|----------------|\nE|----------------|\n")
        self.assertEqual(sc.tuning, ["E1", "A1", "D2", "G2"])
        sc = parse_tab("// Tempo: 100 BPM\n// Tuning: DROP_D\n\n" + staff({"e": ["0---"]}) + "\n")
        self.assertEqual(sc.tuning[0], "D2")

    def test_errors_are_readable(self):
        with self.assertRaises(TabError):
            parse_tab("just some text\nno staff here")
        with self.assertRaises(TabError):
            parse_tab(HEADER + "e|0---|\nB|0---|\nG|0---|\n")      # only 3 string lines
        with self.assertRaises(TabError):
            parse_tab(HEADER.replace("E2,A2,D3,G3,B3,E4", "E1,A1,D2,G2")
                      + staff({"e": ["0---"]}) + "\n")             # 6 lines, 4-string tuning

    def test_note_names(self):
        self.assertEqual([note_to_midi(n) for n in ("E2", "C4", "Bb3", "F#3", "A4")],
                         [40, 60, 58, 54, 69])


class Chords(unittest.TestCase):
    def test_harte_labels_match_the_example_conventions(self):
        cases = {"Dm": "D:min", "C": "C:maj", "Am7": "A:min7", "Fm/A#": "F:min/4",
                 "Gsus2/Bb": "G:sus2/b3", "Gm9/Bb": "G:min9/b3", "E7sus4/Bb": "E:7(sus4)/b5",
                 "Cmaj7#11": None}
        for text, label in cases.items():
            self.assertEqual(harte(text), label, text)

    def test_chord_names_above_the_staff_are_attached_to_their_bar(self):
        text = (HEADER + "// Rhythm: columns\n\n   Dm              C\n"
                + staff({"e": ["--0-------------", "----1-----------"]}) + "\n")
        L = build_labels(parse_tab(text))
        self.assertEqual([(c["measure"], c["label"]) for c in L["chords"]],
                         [(0, "D:min"), (1, "C:maj")])
        self.assertEqual(L["measures"][0]["chords"][0]["text"], "Dm")
        # the chord starts at the first note of its bar, and lasts until the next chord
        self.assertAlmostEqual(L["chords"][0]["dur_s"], 2.25, places=2)   # 0.25 s -> 2.5 s

    def test_unrecognised_chord_is_kept_as_text_with_null_label_and_a_flag(self):
        text = HEADER + "// Rhythm: columns\n\n  Cmaj7#11\n" + staff({"e": ["0---------------"]}) + "\n"
        L = build_labels(parse_tab(text))
        self.assertIsNone(L["measures"][0]["chords"][0]["label"])
        self.assertEqual(L["chords"], [])
        self.assertTrue(any(f["kind"] == "chord_text" for f in L["meta"]["flags"]))

    def test_inference_only_when_the_tab_names_no_chords(self):
        rows = {"e": ["0---------------"], "B": ["1---------------"], "G": ["0---------------"],
                "D": ["2---------------"], "A": ["3---------------"]}
        text = HEADER + "// Rhythm: columns\n\n" + staff(rows) + "\n"
        L = build_labels(parse_tab(text))
        self.assertEqual(L["chords"][0]["label"], "C:maj")
        self.assertTrue(any(f["kind"] == "chords" for f in L["meta"]["flags"]))
        named = HEADER + "// Rhythm: columns\n\n  Am\n" + staff(
            {k: [v[0], v[0]] for k, v in rows.items()}) + "\n"
        L2 = build_labels(parse_tab(named))
        self.assertEqual([c["label"] for c in L2["chords"]], ["A:min"])   # bar 2 not guessed

    def test_infer_chord_basics(self):
        self.assertEqual(infer_chord([(48, 1), (52, 1), (55, 1)]), "C")
        self.assertEqual(infer_chord([(45, 1), (48, 1), (52, 1)]), "Am")
        self.assertIsNone(infer_chord([]))

    def test_parse_sections(self):
        self.assertEqual(parse_sections("1:Intro, 9:Verse 1"), {1: "Intro", 9: "Verse 1"})
        with self.assertRaises(ValueError):
            parse_sections("Intro")


class RealDataRoundTrip(unittest.TestCase):
    """Write the real 'Attention' labels as a tab, read it back, compare."""

    @classmethod
    def setUpClass(cls):
        if not REFERENCE.exists():
            raise unittest.SkipTest("reference labels.json not present")
        cls.orig = json.loads(REFERENCE.read_text(encoding="utf-8"))
        cls.new = build_labels(parse_tab(labels_to_tab(cls.orig)))

    def test_every_note_lands_on_the_same_string_fret_and_measure(self):
        key = lambda n: (n["measure"], n["string"], n["fret"], n["midi"])  # noqa: E731
        a = collections.Counter(map(key, self.orig["notes"]))
        b = collections.Counter(map(key, self.new["notes"]))
        self.assertEqual(sum(a.values()), 883)
        self.assertEqual(a, b)

    def test_dead_notes_and_chord_labels_match(self):
        self.assertEqual(len(self.orig["marks"]), len(self.new["marks"]))
        self.assertEqual([(c["measure"], c["label"]) for c in self.orig["chords"]],
                         [(c["measure"], c["label"]) for c in self.new["chords"]])

    def test_timing_is_within_quantisation_error(self):
        bar = 4 * 60 / 85
        om = {m["index"]: m for m in self.orig["measures"]}
        errs = []
        for m in self.new["measures"]:
            a = sorted((n["string"], n["fret"], n["t"]) for n in om[m["index"]]["notes"])
            b = sorted((n["string"], n["fret"], n["t"]) for n in m["notes"])
            errs += [abs(x[2] - y[2]) for x, y in zip(a, b)]
        errs.sort()
        self.assertLess(errs[len(errs) // 2], 0.02)
        self.assertLess(errs[int(len(errs) * 0.99)], bar / 32)

    def test_jams_mirrors_labels(self):
        jams = labels_to_jams(self.new)
        ns = collections.Counter(a["namespace"] for a in jams["annotations"])
        self.assertEqual(ns, {"note_midi": 6, "beat": 1, "chord": 1, "segment_open": 1, "tempo": 1})
        per_string = collections.Counter(n["string"] for n in self.new["notes"])
        for a in jams["annotations"]:
            if a["namespace"] == "note_midi":
                s = int(a["annotation_metadata"]["data_source"])
                self.assertEqual(len(a["data"]), per_string[s])
                self.assertEqual(len(a["sandbox"]["notes"]), per_string[s])
                self.assertEqual(a["duration"], self.new["meta"]["duration_s"])
        self.assertEqual(jams["file_metadata"]["duration"], self.new["meta"]["duration_s"])
        values = sorted(d["value"] for a in jams["annotations"] if a["namespace"] == "note_midi"
                        for d in a["data"])
        self.assertEqual(values, sorted(float(n["midi"]) for n in self.new["notes"]))


class Outputs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_schema_matches_the_example_files(self):
        L = build_labels(parse_tab(ODE), sections=parse_sections("1:Intro,3:Verse"))
        self.assertEqual(list(L), ["format", "version", "meta", "measures", "notes", "marks",
                                   "chords", "beats", "sections"])
        self.assertEqual(list(L["notes"][0]), ["string", "fret", "midi", "start_s", "dur_s",
                                               "grace", "slide", "slide_in", "slide_out",
                                               "legato", "tie", "measure"])
        self.assertEqual(list(L["measures"][0]), [
            "index", "number", "occurrence", "clip", "start_frame", "end_frame", "start_s",
            "end_s", "part", "barline_left", "barline_right", "width_px", "notes", "marks",
            "chords", "flags"])
        self.assertEqual(list(L["measures"][0]["notes"][0]), [
            "string", "fret", "midi", "t", "dur", "grace", "slide", "slide_in", "slide_out",
            "legato", "tie", "x"])
        self.assertEqual([b["barline_right"] for b in L["measures"]],
                         ["single", "double", "single", "final"])
        self.assertEqual([s["name"] for s in L["sections"]], ["Intro", "Verse"])
        self.assertEqual(L["sections"][0]["dur_s"], 4.0)
        self.assertEqual(len(L["beats"]), 16)
        self.assertEqual(json.loads(json.dumps(L)), L)               # pure JSON

    def test_export_command_writes_all_three_files(self):
        tab = self.dir / "ode.tab"
        tab.write_text(ODE)
        code, out, err = self.run_cli(["export", str(tab), "--sections", "1:Intro", "--offset", "1.5"])
        self.assertEqual(code, 0, err)
        folder = self.dir / "ode_labels"
        self.assertEqual(sorted(p.name for p in folder.iterdir()),
                         ["labels.jams", "labels.json", "labels.pdf"])
        labels = json.loads((folder / "labels.json").read_text())
        self.assertEqual(labels["measures"][0]["start_s"], 1.5)
        self.assertEqual(labels["meta"]["duration_s"], 9.5)
        jams = json.loads((folder / "labels.jams").read_text())
        self.assertEqual(jams["file_metadata"]["jams_version"], "0.3.5")
        self.assertTrue((folder / "labels.pdf").read_bytes().startswith(b"%PDF"))
        self.assertIn("timing is exact in every bar", out)

    def test_pdf_has_the_title_and_chords(self):
        try:
            from pypdf import PdfReader
        except ImportError:
            self.skipTest("pypdf not installed")
        tab = self.dir / "c.tab"
        tab.write_text(HEADER.replace("T\n", "My Song\n", 1) + "// Capo: 1\n// Rhythm: columns\n\n   Am7\n"
                       + staff({"e": ["0---------------"]}) + "\n")
        code, _, err = self.run_cli(["export", str(tab), "--only", "pdf", "-o", str(self.dir / "o")])
        self.assertEqual(code, 0, err)
        text = PdfReader(str(self.dir / "o" / "labels.pdf")).pages[0].extract_text()
        self.assertIn("My Song", text)
        self.assertIn("Am7", text)
        self.assertIn("Capo: Fret 1", text)
        self.assertEqual(sorted(p.name for p in (self.dir / "o").iterdir()), ["labels.pdf"])

    def test_export_overrides_and_errors(self):
        tab = self.dir / "o.tab"
        tab.write_text(ODE.replace("// Tempo: 120.0 BPM\n", ""))
        code, out, _ = self.run_cli(["export", str(tab), "--only", "json", "--tempo", "60",
                                     "--tuning", "DROP_D", "--capo", "3", "--time", "4/4"])
        self.assertEqual(code, 0)
        labels = json.loads((self.dir / "o_labels" / "labels.json").read_text())
        self.assertEqual((labels["meta"]["tempo_bpm"], labels["meta"]["capo"], labels["meta"]["tuning"][0]),
                         (60.0, 3, "D2"))
        for argv, needle in [(["export", str(self.dir / "missing.tab")], "not found"),
                             (["export", str(tab), "--only", "xml"], "--only"),
                             (["export", str(tab), "--time", "four"], "--time"),
                             (["export", str(tab), "--tuning", "NOPE"], "unknown tuning"),
                             (["export", str(tab), "--sections", "Intro"], "NUMBER:NAME")]:
            code, _, err = self.run_cli(argv)
            self.assertEqual((code, needle in err), (1, True), (argv, err))
        bad = self.dir / "bad.tab"
        bad.write_text("nothing to see")
        code, _, err = self.run_cli(["export", str(bad)])
        self.assertEqual(code, 1)
        self.assertIn("no tab staff", err)

    def test_run_with_labels_dir_asks_gtrsnipe_for_chord_names_and_exports(self):
        bindir = self.dir / "bin"
        bindir.mkdir()
        exe = bindir / "gtrsnipe"
        exe.write_text(f"#!{sys.executable}\nimport sys\nargs=sys.argv[1:]\n"
                       f"open(args[args.index('-o')+1],'w').write({ODE!r})\n"
                       f"open({str(self.dir / 'args.txt')!r},'w').write(' '.join(args))\n")
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
        audio = self.dir / "a.wav"
        audio.write_bytes(b"RIFF")
        from guitar2tab.midiio import Note, write_notes

        def fake_model(a, out_mid, **kw):
            write_notes([Note(0, 0.5, 64), Note(0.5, 1.0, 67)], out_mid)

        with mock.patch.dict(os.environ, {"PATH": str(bindir) + os.pathsep + os.environ["PATH"]}), \
                mock.patch.object(pipeline, "audio_to_midi", side_effect=fake_model):
            code, out, err = self.run_cli(["run", str(audio), "-o", str(self.dir / "s.tab"),
                                           "--labels-dir", str(self.dir / "L"), "--bpm", "100",
                                           "--", "--tuning", "STANDARD"])
        self.assertEqual(code, 0, err)
        self.assertIn("--name-chords", (self.dir / "args.txt").read_text())
        self.assertIn("--tuning STANDARD", (self.dir / "args.txt").read_text())
        self.assertTrue((self.dir / "L" / "labels.json").exists())
        self.assertTrue((self.dir / "L" / "labels.pdf").exists())


if __name__ == "__main__":
    unittest.main()

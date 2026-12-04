import contextlib
import io
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from guitar2tab import cli, pipeline
from guitar2tab.midiio import Note, read_notes, write_notes

SAMPLE = Path(__file__).resolve().parent.parent / "samples" / "test.mid"

FAKE_GTRSNIPE = """#!{python}
import sys
args = sys.argv[1:]
out = args[args.index("-o") + 1]
open(out, "w").write("ARGS " + " ".join(args) + "\\n")
"""


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


class Passthrough(unittest.TestCase):
    def test_split(self):
        self.assertEqual(cli.split_passthrough(["run", "a", "--", "--tuning", "DROP_D"]),
                         (["run", "a"], ["--tuning", "DROP_D"]))
        self.assertEqual(cli.split_passthrough(["run", "a"]), (["run", "a"], []))


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        bindir = self.dir / "bin"
        bindir.mkdir()
        exe = bindir / "gtrsnipe"
        exe.write_text(FAKE_GTRSNIPE.format(python=sys.executable))
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
        self.env = mock.patch.dict(os.environ, {"PATH": str(bindir) + os.pathsep + os.environ["PATH"]})
        self.env.start()
        self.audio = self.dir / "song.wav"
        self.audio.write_bytes(b"RIFF")

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def fake_model(self, audio, out_mid, **kw):
        # includes a 10 ms blip that clean-up must remove
        write_notes([Note(0, 0.5, 64), Note(0.5, 1.0, 67), Note(1.0, 1.01, 70)], out_mid)
        self.model_kwargs = kw
        return out_mid

    def test_run_full_pipeline(self):
        out_tab = self.dir / "out" / "song.tab"
        with mock.patch.object(pipeline, "audio_to_midi", side_effect=self.fake_model):
            code, out, err = run_cli(["run", str(self.audio), "-o", str(out_tab), "--bpm", "90",
                                      "--", "--tuning", "DROP_D", "--transpose", "2"])
        self.assertEqual(code, 0, err)
        self.assertIn("ARGS -i", out_tab.read_text())
        self.assertIn("--tuning DROP_D --transpose 2", out_tab.read_text())
        clean = read_notes(out_tab.with_suffix(".clean.mid"))
        self.assertEqual([n.pitch for n in clean], [64, 67])      # blip removed
        self.assertEqual(len(read_notes(out_tab.with_suffix(".raw.mid"))), 3)
        self.assertIn("too short: 1", out)
        # 90 BPM: 0.5 s is 0.75 beats = 360 ticks
        self.assertTrue(b"\x00\xff\x51\x03" + (666667).to_bytes(3, "big") in out_tab.with_suffix(".clean.mid").read_bytes())

    def test_model_options_reach_the_model(self):
        with mock.patch.object(pipeline, "audio_to_midi", side_effect=self.fake_model):
            run_cli(["run", str(self.audio), "-o", str(self.dir / "a.tab"),
                     "--device", "cpu", "--batch-size", "2", "--checkpoint", "x.pth"])
        self.assertEqual(self.model_kwargs, {"device": "cpu", "batch_size": 2, "checkpoint": "x.pth"})

    def test_tab_from_real_sample_midi(self):
        out_tab = self.dir / "sample.tab"
        code, out, err = run_cli(["tab", str(SAMPLE), "-o", str(out_tab)])
        self.assertEqual(code, 0, err)
        self.assertGreater(len(read_notes(out_tab.with_suffix(".clean.mid"))), 0)
        self.assertTrue(out_tab.exists())

    def test_clean_everything_away_is_an_error_not_an_empty_tab(self):
        out_tab = self.dir / "e.tab"
        with mock.patch.object(pipeline, "audio_to_midi", side_effect=self.fake_model):
            code, _, err = run_cli(["run", str(self.audio), "-o", str(out_tab), "--min-duration", "99"])
        self.assertEqual(code, 1)
        self.assertIn("No notes left", err)
        self.assertFalse(out_tab.exists())

    def test_missing_audio_and_missing_gtrsnipe(self):
        code, _, err = run_cli(["run", str(self.dir / "nope.wav"), "-o", str(self.dir / "x.tab")])
        self.assertEqual(code, 1)
        self.assertIn("not found", err)
        with mock.patch("shutil.which", return_value=None):
            code, _, err = run_cli(["tab", str(SAMPLE), "-o", str(self.dir / "y.tab")])
        self.assertEqual(code, 1)
        self.assertIn("gtrsnipe", err)

    def test_bad_bpm_and_passthrough_misuse(self):
        code, _, err = run_cli(["tab", str(SAMPLE), "-o", str(self.dir / "z.tab"), "--bpm", "fast"])
        self.assertEqual(code, 1)
        self.assertIn("--bpm", err)
        code, _, err = run_cli(["evaluate", str(SAMPLE), str(SAMPLE), "--", "--x"])
        self.assertEqual(code, 2)

    def test_evaluate_sample_against_itself_is_perfect(self):
        code, out, _ = run_cli(["evaluate", str(SAMPLE), str(SAMPLE)])
        self.assertEqual(code, 0)
        self.assertIn("100.0%", out)

    def test_same_stem_input_is_never_overwritten(self):
        src = self.dir / "in.mid"
        write_notes([Note(0, 1, 60), Note(1, 2, 62)], src)
        before = src.read_bytes()
        code, _, err = run_cli(["tab", str(src), "-o", str(self.dir / "in.tab"), "--min-pitch", "61"])
        self.assertEqual(code, 0, err)
        self.assertEqual(src.read_bytes(), before)
        self.assertEqual([n.pitch for n in read_notes(self.dir / "in.clean.mid")], [62])


if __name__ == "__main__":
    unittest.main()

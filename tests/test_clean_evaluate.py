import unittest

from guitar2tab.clean import clean_notes
from guitar2tab.evaluate import evaluate
from guitar2tab.midiio import Note


class Clean(unittest.TestCase):
    def test_filters_and_report(self):
        notes = [Note(0, 0.01, 60), Note(1, 2, 60, 5), Note(2, 3, 30), Note(3, 4, 70), Note(4, 5, 100)]
        out, rep = clean_notes(notes, min_duration=0.05, min_velocity=10, min_pitch=40, max_pitch=90)
        self.assertEqual([n.pitch for n in out], [70])
        self.assertEqual(rep.input_notes, 5)
        self.assertEqual(rep.dropped_pitch, 2)  # pitches 30 and 100
        self.assertEqual(rep.dropped_quiet, 1)
        self.assertEqual(rep.dropped_short, 1)
        self.assertEqual(rep.output_notes, 1)

    def test_defaults_keep_normal_notes(self):
        notes = [Note(0, 0.5, 64), Note(0.5, 1, 60)]
        out, rep = clean_notes(notes)
        self.assertEqual(len(out), 2)
        self.assertEqual(rep.dropped_short + rep.dropped_quiet + rep.dropped_pitch + rep.merged, 0)

    def test_merge_gap_joins_fragments_only_when_asked(self):
        frag = [Note(0, 0.5, 60), Note(0.52, 1.0, 60)]
        self.assertEqual(len(clean_notes(frag)[0]), 2)
        merged, rep = clean_notes(frag, merge_gap=0.05)
        self.assertEqual(len(merged), 1)
        self.assertEqual((merged[0].start, merged[0].end), (0, 1.0))
        self.assertEqual(rep.merged, 1)


class Evaluate(unittest.TestCase):
    ref = [Note(0.0, 0.5, 60), Note(0.5, 1.0, 64), Note(1.0, 1.5, 67), Note(1.5, 2.0, 72)]

    def test_perfect(self):
        e = evaluate(self.ref, list(self.ref))
        self.assertEqual(e.onset.f1, 1.0)
        self.assertEqual(e.onset_offset.f1, 1.0)

    def test_onset_tolerance_boundary(self):
        est = [Note(n.start + 0.04, n.end + 0.04, n.pitch) for n in self.ref]
        self.assertEqual(evaluate(self.ref, est).onset.f1, 1.0)
        est = [Note(n.start + 0.06, n.end + 0.06, n.pitch) for n in self.ref]
        self.assertEqual(evaluate(self.ref, est).onset.f1, 0.0)

    def test_wrong_pitch_missed_and_extra(self):
        est = [self.ref[0], Note(0.5, 1.0, 65), self.ref[2], Note(3.0, 3.5, 50)]
        e = evaluate(self.ref, est)
        self.assertEqual(e.onset.matched, 2)
        self.assertAlmostEqual(e.onset.precision, 0.5)
        self.assertAlmostEqual(e.onset.recall, 0.5)
        self.assertAlmostEqual(e.onset.f1, 0.5)

    def test_octave_error_counted(self):
        est = [self.ref[0], self.ref[1], self.ref[2], Note(1.5, 2.0, 60)]  # 72 -> 60 is 12 down
        e = evaluate(self.ref, est)
        self.assertEqual(e.onset.matched, 3)
        self.assertEqual(e.octave_errors, 1)

    def test_offset_criterion_is_stricter(self):
        est = [Note(n.start, n.end + 0.3, n.pitch) for n in self.ref]
        e = evaluate(self.ref, est)
        self.assertEqual(e.onset.f1, 1.0)
        self.assertEqual(e.onset_offset.f1, 0.0)

    def test_empty_inputs_do_not_crash(self):
        self.assertEqual(evaluate([], []).onset.f1, 0.0)
        self.assertEqual(evaluate(self.ref, []).onset.recall, 0.0)


if __name__ == "__main__":
    unittest.main()

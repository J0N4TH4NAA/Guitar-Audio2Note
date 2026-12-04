import struct
import tempfile
import unittest
from pathlib import Path

from guitar2tab.midiio import MidiError, Note, read_notes, write_notes

SAMPLE = Path(__file__).resolve().parent.parent / "samples" / "test.mid"


def vlq(v):
    out = [v & 0x7F]
    v >>= 7
    while v:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    return bytes(reversed(out))


def smf(tracks, tpq=480, fmt=1):
    out = b"MThd" + struct.pack(">IHHH", 6, fmt, len(tracks), tpq)
    for t in tracks:
        out += b"MTrk" + struct.pack(">I", len(t)) + t
    return out


class RoundTrip(unittest.TestCase):
    def test_roundtrip_at_120_and_90_bpm(self):
        notes = [Note(0.0, 0.5, 64, 90), Note(0.5, 1.0, 67, 70), Note(1.25, 2.0, 40, 100)]
        for bpm in (120.0, 90.0, 133.0):
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "x.mid"
                write_notes(notes, p, bpm=bpm)
                back = read_notes(p)
            expected = sorted(notes, key=lambda n: (n.start, n.pitch))
            self.assertEqual([n.pitch for n in back], [n.pitch for n in expected])
            for a, b in zip(expected, back):
                self.assertAlmostEqual(a.start, b.start, delta=0.002)
                self.assertAlmostEqual(a.end, b.end, delta=0.002)
                self.assertEqual(a.velocity, b.velocity)

    def test_tempo_sets_beat_position(self):
        # 1 second at 120 BPM is exactly 2 beats = 960 ticks
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.mid"
            write_notes([Note(1.0, 1.5, 60)], p, bpm=120, program=None)
            data = p.read_bytes()
        self.assertIn(vlq(960) + bytes([0x90, 60, 80]), data)
        self.assertIn(b"\xff\x51\x03" + (500000).to_bytes(3, "big"), data)

    def test_rejects_bad_input(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.mid"
            p.write_bytes(b"not midi")
            with self.assertRaises(MidiError):
                read_notes(p)
            with self.assertRaises(MidiError):
                write_notes([Note(0, 1, 200)], p)
            with self.assertRaises(MidiError):
                write_notes([Note(0, 1, 60)], p, bpm=0)


class Parsing(unittest.TestCase):
    def read(self, data):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.mid"
            p.write_bytes(data)
            return read_notes(p)

    def test_running_status_and_note_on_zero_velocity(self):
        trk = (
            b"\x00\x90\x3c\x64"      # note on 60
            + vlq(480) + b"\x3c\x00"  # running status: note on vel 0 == off
            + b"\x00\x40\x50"         # running status: note on 64
            + vlq(240) + b"\x80\x40\x00"
            + b"\x00\xff\x2f\x00"
        )
        notes = self.read(smf([trk]))
        self.assertEqual([(n.pitch, round(n.start, 3), round(n.end, 3)) for n in notes],
                         [(60, 0.0, 0.5), (64, 0.5, 0.75)])

    def test_tempo_change_is_respected(self):
        # 480 ticks at 120 BPM = 0.5 s, then tempo 60 BPM: next 480 ticks = 1.0 s
        tempo = (b"\x00\xff\x51\x03" + (500000).to_bytes(3, "big")
                 + vlq(480) + b"\xff\x51\x03" + (1000000).to_bytes(3, "big")
                 + b"\x00\xff\x2f\x00")
        notes_trk = (vlq(480) + b"\x90\x3c\x64" + vlq(480) + b"\x80\x3c\x00" + b"\x00\xff\x2f\x00")
        notes = self.read(smf([tempo, notes_trk]))
        self.assertAlmostEqual(notes[0].start, 0.5)
        self.assertAlmostEqual(notes[0].end, 1.5)

    def test_same_pitch_back_to_back_and_unterminated_note(self):
        trk = (b"\x00\x90\x3c\x64" + vlq(100) + b"\x80\x3c\x00\x00\x90\x3c\x64"
               + vlq(100) + b"\x90\x3e\x64" + vlq(50) + b"\xff\x2f\x00")
        notes = self.read(smf([trk]))
        self.assertEqual(len(notes), 3)
        self.assertEqual([n.pitch for n in notes], [60, 60, 62])

    def test_real_sample_file_from_original_project(self):
        notes = read_notes(SAMPLE)
        self.assertGreater(len(notes), 0)
        self.assertTrue(all(n.end > n.start >= 0 for n in notes))
        self.assertTrue(all(0 <= n.pitch <= 127 for n in notes))


if __name__ == "__main__":
    unittest.main()

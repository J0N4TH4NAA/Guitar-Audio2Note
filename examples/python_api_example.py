"""Use the pipeline from Python instead of the command line."""
from pathlib import Path

from guitar2tab import pipeline
from guitar2tab.clean import clean_notes
from guitar2tab.evaluate import evaluate
from guitar2tab.midiio import read_notes, write_notes

audio = Path("my_guitar.wav")  # a SOLO guitar recording; WAV is safest

# 1. audio -> raw MIDI (downloads the guitar weights from Hugging Face on first run)
pipeline.audio_to_midi(audio, Path("my_guitar.raw.mid"))

# 2. tidy the notes and write them at the song's real tempo
notes, report = clean_notes(read_notes("my_guitar.raw.mid"), min_duration=0.05)
print(report.summary())
write_notes(notes, "my_guitar.clean.mid", bpm=100)  # <- the song's actual BPM

# 3. MIDI -> tab. Everything after the paths goes straight to gtrsnipe.
pipeline.midi_to_tab(Path("my_guitar.clean.mid"), Path("my_guitar.tab"),
                     ["--tuning", "STANDARD"])

# Optional: if you have a ground-truth MIDI of the same performance, measure accuracy
# print(evaluate(read_notes("truth.mid"), read_notes("my_guitar.raw.mid")).report())

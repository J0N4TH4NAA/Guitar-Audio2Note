# guitar-audio-to-tab

Guitar recording → MIDI → ASCII tab, in one project.

```
solo guitar audio ──► hf_midi_transcription ──► note clean-up ──► gtrsnipe ──► .tab
   (.wav/.mp3)        (neural net, audio→MIDI)   (guitar2tab)     (MIDI→tab)
```

| Part | What it is |
|---|---|
| `hf_midi_transcription/` | The CRNN transcription model wrapper from your zip (guitar, bass, piano, sax). |
| `guitar2tab/` | New glue code: the pipeline, MIDI clean-up, tempo handling, accuracy scoring, `doctor`. |
| [gtrsnipe](https://github.com/scottvr/gtrsnipe) | MIDI → tab. **Installed as a dependency**, not copied in (see "What changed"). |

## Install

You need Python **3.10–3.12** (3.13 can lack `torch`/`numba` wheels), `git`, and internet access for the first run.

```bash
cd guitar-audio-to-tab
python3 -m venv .venv                # use python3 on macOS
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
guitar2tab doctor                  # must say "All checks passed" before you continue
```

`doctor` checks every import, that the `gtrsnipe` command exists, and that the guitar weights are present on Hugging Face. Fix anything marked `FAIL` first.

## Run

```bash
# Whole pipeline. Give the song's real tempo with --bpm.
guitar2tab run my_guitar.wav -o my_guitar.tab --bpm 100

# Anything after a bare "--" goes to gtrsnipe (tuning, capo, transpose, ...)
guitar2tab run my_guitar.wav -o my_guitar.tab --bpm 100 -- --tuning DROP_D --capo 2

# Step by step
guitar2tab transcribe my_guitar.wav -o my_guitar.mid        # audio -> raw MIDI
guitar2tab tab my_guitar.mid -o my_guitar.tab --bpm 100     # MIDI -> tab

# Full band mix: isolate the guitar first (pip install -e '.[separation]'). Expect lower accuracy.
guitar2tab run song.mp3 -o song.tab --bpm 120 --separate
```

`run` writes three files next to your output: `NAME.tab`, `NAME.raw.mid` (exactly what the model heard) and `NAME.clean.mid` (what gtrsnipe received). Open the `.mid` files in any MIDI player to hear what the model got right or wrong before blaming the tab.

The first run downloads the model weights (~95 MB) into the Hugging Face cache. Use `--device cuda` (or `mps` on Apple Silicon) if you have a GPU; CPU works but is slow for long songs.

Run `gtrsnipe --help` for its full option list (tunings, `--capo`, `--transpose`, `--tab-rhythm`, `--name-chords`, `--refinger`, and more).

## Note
When running, please check the bpm and the offsets as well as other metrices for displaying the tabs or the labels.
For example, by using the song "Attention" (Easy version) by Charlie Puth:
guitar2tab run audio.mp3 -o my_guitar.tab --bpm 85 --device cpu --labels-dir my_labels \
  --title "Attention (Easy Version) - Charlie Puth" --offset 2.9 \
  --sections "1:Intro,5:Verse 1,13:Pre-Chorus,21:Chorus,29:Verse 2,37:Pre-Chorus,45:Chorus,53:Post-Chorus,61:Pre-Chorus,70:Chorus,78:Outro" \
  -- --capo 1 --first-note-is-downbeat --shape-names --prefer-open --max-fret 8

## Accuracy: what is and isn't true

**Read this before expecting a copy of the original tab.**

1. **MIDI has no strings or frets.** The same pitch is playable in several places on the neck. gtrsnipe chooses fingerings by a playability score. So even with a *perfect* MIDI the tab will be playable and correct in *pitch*, but it will not necessarily use the same strings and frets the original guitarist or published tab used. An exact match to the original tab cannot be guaranteed by any audio→MIDI→tab pipeline, this one included.
2. **The model is for solo guitar.** The default checkpoint (`guitar-gaps.pth`) was trained on GAPS, a classical (nylon-string) guitar dataset, and the repo's own README says it is optimised for monophonic playing. Full band mixes, heavy distortion, and dense chords will reduce accuracy; `--separate` helps only partly because stem separation itself adds errors.
3. **Rhythm needs the right tempo.** The model outputs times in seconds. `--bpm` converts them to beats; if it's wrong, every bar line and note length in the tab is wrong. Use the real tempo (`--bpm auto` is only a rough guess). Also check capo and tuning, and pass them after `--`.
4. **gtrsnipe's own README calls its audio-to-tab pipeline "fledgling".** Treat the output as a strong first draft to proof-read by ear.
5. **No accuracy figure has been measured for your audio.** Neither I nor this project can promise a percentage. The numbers `0.9677` / `0.9186` in the original zip's configs are the *piano* model's note and pedal F1 (they're part of the piano checkpoint's filename), not a guitar score. For the guitar model's published results see Riley et al., *GAPS* (arXiv:2408.08653).

### Measure it yourself

If you have a **time-aligned** ground-truth MIDI of the same performance (for instance a GuitarSet or GAPS annotation), score the model's raw output:

```bash
guitar2tab transcribe clip.wav -o clip.raw.mid
guitar2tab evaluate truth.mid clip.raw.mid
```

This reports note-onset precision, recall and F1 (a note is right when its pitch is identical and its onset is within 50 ms), a stricter onset+offset score, and a count of octave errors. A MIDI exported from a score or tab won't line up with a human performance within 50 ms, so it isn't a valid reference.

### Ways to get the best result

- Use a clean, close-miked solo recording, preferably WAV. Convert MP3 first if loading fails.
- Pass the true `--bpm`, plus the right `--capo` / `--tuning` through to gtrsnipe.
- If you get lots of tiny spurious notes, raise `--min-duration` (e.g. `0.08`) or `--min-velocity`. If long notes come out chopped up, try `--merge-gap 0.04`.
- If notes appear in impossible octaves, restrict with `--min-pitch 40 --max-pitch 88` (E2–E6, standard tuning).
- Compare `NAME.raw.mid` with the recording by ear. If the MIDI is wrong, the tab will be wrong.

## Export: tab → `labels.json`, `labels.jams`, `labels.pdf`

Turns an ASCII tab (the `.tab` gtrsnipe writes) into the three label files, in the same schema as the "kenneth-tab" examples (string 0 = lowest string, `midi = open + capo + fret`, Harte-style chord labels such as `F:min/4`, one JAMS `note_midi` annotation per string, a rendered tab PDF).

```bash
guitar2tab export song.tab --sections "1:Intro,9:Verse 1,17:Chorus"
#   -> song_labels/labels.json, labels.jams, labels.pdf

# or straight from audio (this also asks gtrsnipe to write chord names into the tab)
guitar2tab run my_guitar.wav -o my_guitar.tab --bpm 100 --labels-dir my_labels --sections "1:Intro"
```

Useful options: `--offset SEC` (seconds from the start of the recording to bar 1), `--sections N:NAME,...`, `--title`, `--tempo`, `--time 3/4`, `--capo`, `--tuning NAME` / `--tuning-pitches D2,A2,...` (override what the tab's `//` header says), `--only json,pdf`, `--measures-per-row N`.

**What to know**

- **Times are score times.** Bar 1 starts at `--offset` and bars last `beats × 60/BPM` seconds. Your example files carry video-derived times; a `.tab` has no recording to measure, so this is the best a tab alone can give. If the audio drifts from a steady tempo, the times will drift with it.
- **Rhythm is read as precisely as the tab states it.** gtrsnipe's default dash-count layout and its `columns` layout are exact. A `loose` tab (or a bar whose dashes don't fit the legend) is read by column position and those bars are listed in the output and in `meta.flags` as approximate.
- **Fields that come from video are `null`:** `video_id`, `fps`, `clips`, `start_frame`, `end_frame`, `width_px`. Everything else is filled.
- **Chord labels** come from the names above the staff (gtrsnipe `--name-chords`). If the tab has none, labels are inferred from each bar's notes and `meta.flags` says so, so treat those as drafts. An unrecognised chord keeps its text with a `null` label.
- **ASCII ambiguity:** adjacent single-digit notes in neighbouring columns look like one two-digit fret (`1` then `0` reads as `10`). Digit runs above fret 24 are split into single digits; a plausible run like `12` is kept as fret 12.
- `h`/`p`/`t` become `legato`, `/` and `\` become `slide`, `x` becomes a `dead` mark. gtrsnipe does not write bends, ties or grace notes, so those fields are always false.
- The JAMS file follows the example's layout but I could not validate it with the `jams` package here. Check with `pip install jams` then `python -c "import jams; jams.load('labels.jams', validate=True)"`.

`samples/attention_demo/` holds a worked example. `attention.tab` was written from your `labels.json` (notes quantised to 64 slots per bar), and the three files beside it were produced by `guitar2tab export`. Reading it back reproduces all 883 notes on the same string, fret and measure, all 90 dead-note marks and all 76 chord labels; this is checked by `tests/test_labels.py`.

## What changed from the zip you gave me

- **Removed the four `midi-transcription-model-*-local/` folders.** Their `model.safetensors` are 76-byte placeholders with a single dummy value, not real weights, and the guitar one's `config.json` pointed at the *piano* checkpoint. The real weights download automatically from `xavriley/midi-transcription-models`.
- **Removed `example.py` and `test_hf_integration.py`**, which imported a module (`hf_sax_transcription`) that doesn't exist. Replaced by `examples/python_api_example.py` and `tests/`.
- **Removed `uv.lock` and `.python-version`** (pinned to 3.13 and to the old dependency set).
- **Moved `instruments.json` into the package** and made `model.py` look there first, so it works for normal (non-editable) installs. This is the only edit to the original code.
- Moved the two Hugging Face upload scripts to `maintainer_scripts/` and the sample files to `samples/`. The original README is kept as `docs_original_hf_midi_transcription_README.md`.
- **gtrsnipe is a dependency, not bundled.** I only had its README page, not its source, so `pip install` fetches it from GitHub. To vendor a copy instead: `git clone https://github.com/scottvr/gtrsnipe vendor/gtrsnipe && pip install -e vendor/gtrsnipe`.

## Tests

```bash
python -m unittest discover -s tests -t .
```

These cover the MIDI reader/writer (tempo changes, running status), clean-up, the scoring maths, and the whole CLI flow with the model and gtrsnipe stubbed out. They do **not** run the neural network or real gtrsnipe; those need your machine's install. `guitar2tab doctor` and a first real run are the true integration test.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `doctor`: `import piano_transcription_inference` fails with `No module named 'audioread'` | `pip install audioread` (already added to the dependencies in this version; librosa 1.0 no longer installs it). Re-run `guitar2tab doctor`. |
| `doctor`: `import piano_transcription_inference` fails otherwise | `pip install "git+https://github.com/xavriley/piano_transcription_inference.git"` (needs `git`). If it errors on newer NumPy/librosa, try Python 3.11 in a fresh venv. |
| `doctor`: guitar checkpoint missing | The failure message lists the files actually in the repo. Pass one with `--checkpoint xavriley/midi-transcription-models/<file>.pth`. |
| Crash `NSInvalidArgumentException ... MPSNDArray arrayViewWithShape` on a Mac | Apple-GPU (MPS) bug in some PyTorch builds. This version runs on CPU by default; add `--device cpu` if you use an older copy. |
| `gtrsnipe` not found | Activate the same venv you installed into. |
| MP3 won't load | Convert to WAV (`ffmpeg -i in.mp3 out.wav`) or install ffmpeg. |
| "No notes left to turn into a tab" | Recording is silent/noisy, not solo guitar, or clean-up thresholds are too strict. |
| Out-of-range notes dropped by gtrsnipe | Check `--tuning`/`--capo`, or add `--normalize-pitch` after `--`. |

## Licence

The original `hf_midi_transcription` code is MIT. gtrsnipe has its own licence terms (it ships `LICENSE.md` and `LICENSE-COMMERCIAL.md`), so read them before commercial use. The model weights were trained on public research datasets, some of which may carry non-commercial terms; check before commercial use.

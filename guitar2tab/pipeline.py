"""The three stages: (optional) stem separation, audio->MIDI, MIDI->tab."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


class PipelineError(RuntimeError):
    """A stage failed in a way the user can act on."""


# ---------------------------------------------------------------- stage 0 (optional)
def separate_guitar(audio: Path, workdir: Path, model: str = "htdemucs_6s") -> Path:
    """Isolate the guitar stem of a full mix with Demucs (needs `pip install demucs`)."""
    cmd = [
        sys.executable, "-m", "demucs", "-n", model,
        "--two-stems", "guitar", "-o", str(workdir), str(audio),
    ]
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError as exc:  # pragma: no cover - interpreter always exists
        raise PipelineError(str(exc)) from exc
    except subprocess.CalledProcessError as exc:
        raise PipelineError(
            "Demucs failed. Install it with: pip install demucs "
            "(or pip install '.[separation]')"
        ) from exc
    stem = workdir / model / audio.stem / "guitar.wav"
    if not stem.exists():
        raise PipelineError(f"Demucs finished but {stem} was not found")
    return stem


# ---------------------------------------------------------------- stage 1
def audio_to_midi(
    audio: Path,
    out_mid: Path,
    *,
    device: str | None = None,
    batch_size: int = 8,
    checkpoint: str | None = None,
    instrument: str = "guitar",
) -> Path:
    """Run the neural transcription model. Downloads weights on first use."""
    try:
        from hf_midi_transcription import MidiTranscriptionModel
    except ImportError as exc:
        raise PipelineError(
            "Could not import the transcription model "
            f"({exc}). Run `guitar2tab doctor` for a diagnosis."
        ) from exc
    model = MidiTranscriptionModel(
        device=device,
        instrument=instrument,
        checkpoint_path=checkpoint,
        batch_size=batch_size,
    )
    out_mid.parent.mkdir(parents=True, exist_ok=True)
    model.transcribe(str(audio), str(out_mid))
    if not out_mid.exists():
        raise PipelineError("The model ran but wrote no MIDI file")
    return out_mid


def estimate_bpm(audio: Path) -> float:
    """Rough tempo estimate with librosa. Treat as a starting point only."""
    import librosa
    import numpy as np

    y, sr = librosa.load(str(audio), sr=22050, mono=True)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    return float(np.atleast_1d(tempo)[0])


# ---------------------------------------------------------------- stage 2
def find_gtrsnipe() -> str:
    exe = shutil.which("gtrsnipe")
    if exe is None:
        raise PipelineError(
            "The `gtrsnipe` command was not found. Activate the virtual environment "
            "you installed into, or run: pip install "
            "'git+https://github.com/scottvr/gtrsnipe.git'"
        )
    return exe


def midi_to_tab(midi: Path, tab: Path, extra_args: list[str] | None = None) -> Path:
    """Call gtrsnipe: MIDI -> ASCII tab. extra_args go straight to gtrsnipe."""
    cmd = [find_gtrsnipe(), "-i", str(midi), "-o", str(tab), "-y", *(extra_args or [])]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise PipelineError(
            f"gtrsnipe exited with code {result.returncode}. Command was:\n  {' '.join(cmd)}"
        )
    if not tab.exists():
        raise PipelineError(f"gtrsnipe finished but {tab} was not written")
    return tab

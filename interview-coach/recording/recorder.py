"""Video recording and splitting.

Gradio records the webcam + mic into one video file. This module copies that
file into recordings/ and uses FFmpeg to pull out a mono 16 kHz WAV for the
audio analyzer and the transcript service.
"""
import shutil
import subprocess
import time
from pathlib import Path

RECORDINGS = Path(__file__).resolve().parent.parent / "recordings"


class Recorder:
    def __init__(self, out_dir: Path = RECORDINGS):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def save_answer(self, video_path: str) -> Path:
        """Copy the recorded answer into recordings/answer_<time>.<ext>."""
        src = Path(video_path)
        dest = self.out_dir / f"answer_{time.strftime('%Y%m%d_%H%M%S')}{src.suffix or '.webm'}"
        shutil.copy(src, dest)
        return dest

    def split_audio_video(self, video_path: Path) -> Path:
        """Extract audio to WAV (mono, 16 kHz). Returns the WAV path."""
        wav = Path(video_path).with_suffix(".wav")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video_path),
               "-vn", "-ac", "1", "-ar", "16000", str(wav)]
        subprocess.run(cmd, check=True)
        return wav

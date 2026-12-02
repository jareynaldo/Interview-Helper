"""Audio Analyzer (librosa): pitch variation and volume consistency.

Facts produced:
  pitch_std_hz    standard deviation of the speaker's pitch (rule R6)
  low_volume_pct  % of speaking frames >20% quieter than average (rule R7)
  mean_volume_db  average loudness, used by quality rule Q2
"""
import librosa
import numpy as np

from core.analyzer import Analyzer
from core.fact import WorkingMemory


class AudioAnalyzer(Analyzer):
    source = "audio"

    def __init__(self, sr: int = 16000):
        self.sr = sr

    def analyze(self, wav_path, memory: WorkingMemory) -> None:
        y, sr = librosa.load(str(wav_path), sr=self.sr, mono=True)
        duration = len(y) / sr
        memory.add("audio_available", True, self.source)
        memory.add("duration_s", round(duration, 2), self.source, 0, duration)

        rms = librosa.feature.rms(y=y)[0]
        speaking = self.speaking_frames(rms)
        memory.add("mean_volume_db", self.measure_volume_db(rms, speaking), self.source, 0, duration)
        memory.add("low_volume_pct", self.measure_volume_drop(rms, speaking), self.source, 0, duration)
        memory.add("pitch_std_hz", self.measure_pitch_std(y, sr), self.source, 0, duration)

    @staticmethod
    def speaking_frames(rms):
        """Frames loud enough to count as speech (ignores silence between words)."""
        threshold = 0.1 * np.percentile(rms, 95)
        return rms > threshold

    @staticmethod
    def measure_volume_db(rms, speaking) -> float:
        if not speaking.any():
            return -100.0
        return round(float(20 * np.log10(rms[speaking].mean() + 1e-10)), 1)

    @staticmethod
    def measure_volume_drop(rms, speaking) -> float:
        if not speaking.any():
            return 0.0
        voiced = rms[speaking]
        quiet = voiced < 0.8 * voiced.mean()   # more than 20% below average
        return round(100 * quiet.mean(), 1)

    @staticmethod
    def measure_pitch_std(y, sr) -> float:
        f0, voiced, _ = librosa.pyin(y, fmin=65, fmax=400, sr=sr)
        f0 = f0[voiced] if voiced is not None else f0
        f0 = f0[~np.isnan(f0)]
        return round(float(np.std(f0)), 1) if len(f0) else 0.0

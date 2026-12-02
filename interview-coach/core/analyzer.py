"""Shared core: base class for the audio, video, and transcript analyzers.

Each analyzer reads one kind of media and writes Facts into WorkingMemory.
Because they all share this interface, the Session can run them the same way.
"""
from abc import ABC, abstractmethod

from core.fact import WorkingMemory


class Analyzer(ABC):
    source = "unknown"  # subclasses set "audio", "video", or "transcript"

    @abstractmethod
    def analyze(self, media, memory: WorkingMemory) -> None:
        """Measure the media and add Facts to memory."""

    def run(self, media, memory: WorkingMemory) -> None:
        """Run analyze(), but never let one broken analyzer crash the session.

        If it fails, the medium is marked unavailable so the engine skips
        its rules and the UI shows a warning instead.
        """
        try:
            self.analyze(media, memory)
        except Exception as exc:  # noqa: BLE001 - we want to report any failure
            memory.add(f"{self.source}_available", False, self.source,
                       note=f"{type(exc).__name__}: {exc}")

"""Transcript Maker: sends the answer's audio to Deepgram Nova-3.

Returns every word with its start/end time. filler_words=true keeps
"um"/"uh" in the transcript so we can count them.
Needs DEEPGRAM_API_KEY in a .env file (see .env.example).
"""
import os
from dataclasses import dataclass

import requests
from dotenv import load_dotenv

load_dotenv()

DEEPGRAM_URL = "https://api.deepgram.com/v1/listen"


@dataclass
class Word:
    word: str
    start: float
    end: float
    confidence: float


class TranscriptMaker:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("DEEPGRAM_API_KEY")

    def transcribe(self, wav_path) -> list:
        """Return a list of Word objects. Raises if no API key or request fails."""
        if not self.api_key:
            raise RuntimeError("DEEPGRAM_API_KEY is not set in .env")
        params = {"model": "nova-3", "filler_words": "true", "smart_format": "false"}
        with open(wav_path, "rb") as f:
            resp = requests.post(
                DEEPGRAM_URL, params=params, data=f, timeout=120,
                headers={"Authorization": f"Token {self.api_key}", "Content-Type": "audio/wav"},
            )
        resp.raise_for_status()
        alt = resp.json()["results"]["channels"][0]["alternatives"][0]
        return [Word(w["word"], w["start"], w["end"], w.get("confidence", 1.0))
                for w in alt.get("words", [])]

    @staticmethod
    def get_text(words: list) -> str:
        return " ".join(w.word for w in words)

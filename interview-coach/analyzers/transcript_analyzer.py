"""Transcript Analyzer: speaking rate, filler words, start delay, STAR check.

Input is the list of timestamped Words from TranscriptMaker.
Facts produced:
  speaking_rate_wpm      (rules R1, R2)
  fillers_per_min        (rule R4)
  start_delay_s          (rule R5)
  star_complete          (rule R10) + has_situation / has_action / has_result
  transcript_confidence  (quality rule Q3)
"""
import re

from core.analyzer import Analyzer
from core.fact import WorkingMemory

FILLERS = {"um", "uh", "uhm", "umm", "erm", "like"}
FILLER_PHRASES = [("you", "know")]

# STAR keyword lists. Domain experts can extend these.
SITUATION = ["when i was", "at my", "during my", "in my previous", "last year", "one time",
             "the situation", "we had a", "there was a", "while working", "in my role"]
ACTION = ["i led", "i built", "i created", "i decided", "i organized", "i developed",
          "i designed", "i implemented", "i managed", "i worked with", "i took",
          "i reached out", "i proposed", "i fixed", "i coordinated", "i made"]
RESULT = ["as a result", "resulted in", "which led to", "in the end", "increased", "decreased",
          "reduced", "improved", "saved", "we finished", "successfully", "percent", "%",
          "outcome", "ended up"]


class TranscriptAnalyzer(Analyzer):
    source = "transcript"

    def analyze(self, words, memory: WorkingMemory) -> None:
        if not words:
            memory.add("transcript_available", False, self.source, note="no words recognized")
            return
        memory.add("transcript_available", True, self.source)
        t0, t1 = words[0].start, words[-1].end
        text = " ".join(w.word for w in words)
        memory.add("transcript_text", text, self.source, t0, t1)
        memory.add("transcript_confidence",
                   round(sum(w.confidence for w in words) / len(words), 2), self.source, t0, t1)
        memory.add("speaking_rate_wpm", self.speaking_rate(words), self.source, t0, t1)
        memory.add("fillers_per_min", self.fillers_per_min(words), self.source, t0, t1)
        memory.add("start_delay_s", round(t0, 2), self.source, 0, t0)

        star = self.check_star(text)
        for part, found in star.items():
            memory.add(f"has_{part}", found, self.source, t0, t1)
        memory.add("star_complete", all(star.values()), self.source, t0, t1)

    @staticmethod
    def speaking_rate(words) -> float:
        span = words[-1].end - words[0].start
        return round(len(words) / span * 60, 1) if span > 0 else 0.0

    @staticmethod
    def count_fillers(words) -> int:
        tokens = [re.sub(r"[^a-z']", "", w.word.lower()) for w in words]
        count = sum(1 for t in tokens if t in FILLERS)
        for a, b in FILLER_PHRASES:
            count += sum(1 for i in range(len(tokens) - 1) if tokens[i] == a and tokens[i + 1] == b)
        return count

    def fillers_per_min(self, words) -> float:
        minutes = max((words[-1].end - words[0].start) / 60, 1e-6)
        return round(self.count_fillers(words) / minutes, 1)

    @staticmethod
    def check_star(text: str) -> dict:
        t = text.lower()
        return {
            "situation": any(k in t for k in SITUATION),
            "action": any(k in t for k in ACTION),
            "result": any(k in t for k in RESULT),
        }

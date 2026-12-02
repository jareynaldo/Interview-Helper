"""Tests for the inference engine, transcript analyzer, and scorer.

Run from the repo root:  python -m unittest discover tests
These use made-up facts, so they need no webcam, API key, or model files.
"""
import unittest

from analyzers.transcript_analyzer import TranscriptAnalyzer
from core.fact import WorkingMemory
from engine.inference_engine import InferenceEngine
from scoring.scorer import Scorer
from transcript.transcript_maker import Word


def memory_with(**facts) -> WorkingMemory:
    m = WorkingMemory()
    for medium in ("audio", "video", "transcript"):
        m.add(f"{medium}_available", True, medium)
    for name, value in facts.items():
        m.add(name, value, "test")
    return m


GOOD = dict(speaking_rate_wpm=140, eye_contact_pct=80, fillers_per_min=1, start_delay_s=1,
            pitch_std_hz=35, low_volume_pct=10, frown_pct=5, fidget_pct=10, star_complete=True,
            face_visible_pct=95, mean_volume_db=-20, transcript_confidence=0.95)


class EngineTests(unittest.TestCase):
    def fired_ids(self, **overrides):
        engine = InferenceEngine()
        mem = memory_with(**{**GOOD, **overrides})
        return [r.id for r in engine.evaluate(mem)], engine, mem

    def test_good_answer_fires_nothing(self):
        ids, _, _ = self.fired_ids()
        self.assertEqual(ids, [])

    def test_each_rule_fires_alone(self):
        cases = {"R1": dict(speaking_rate_wpm=175), "R2": dict(speaking_rate_wpm=100),
                 "R3": dict(eye_contact_pct=30), "R4": dict(fillers_per_min=6),
                 "R5": dict(start_delay_s=4.5), "R6": dict(pitch_std_hz=12),
                 "R7": dict(low_volume_pct=40), "R8": dict(frown_pct=55),
                 "R9": dict(fidget_pct=45), "R10": dict(star_complete=False)}
        for rule_id, facts in cases.items():
            with self.subTest(rule=rule_id):
                ids, _, _ = self.fired_ids(**facts)
                self.assertEqual(ids, [rule_id])

    def test_forward_chaining_r11(self):
        ids, _, mem = self.fired_ids(speaking_rate_wpm=175, fidget_pct=45)
        self.assertEqual(ids, ["R1", "R9", "R11"])
        self.assertTrue(mem.get("appears_nervous"))

    def test_quality_rule_skips_video_rules(self):
        ids, engine, _ = self.fired_ids(face_visible_pct=20, eye_contact_pct=10)
        self.assertNotIn("R3", ids)
        self.assertTrue(any("Face was not visible" in w for w in engine.warnings))

    def test_explanation_lists_evidence(self):
        _, engine, mem = self.fired_ids(speaking_rate_wpm=175)
        self.assertIn("speaking_rate_wpm = 175", engine.explain(mem)[0])


class ScorerTests(unittest.TestCase):
    def test_unreliable_category_not_scored(self):
        engine = InferenceEngine()
        mem = memory_with(**{**GOOD, "face_visible_pct": 10})
        scores = Scorer().score_categories(engine.evaluate(mem), mem)
        self.assertIsNone(scores["Visual delivery"])
        self.assertEqual(scores["Vocal delivery"], 100)


class TranscriptTests(unittest.TestCase):
    def test_rate_fillers_star(self):
        text = ("um so when i was at my internship our build kept failing like you know "
                "so i led a fix and as a result we reduced failures by 40 percent")
        words = [Word(w, 2.0 + i * 0.4, 2.0 + i * 0.4 + 0.3, 0.9) for i, w in enumerate(text.split())]
        mem = WorkingMemory()
        TranscriptAnalyzer().analyze(words, mem)
        self.assertEqual(mem.get("start_delay_s"), 2.0)
        self.assertTrue(mem.get("star_complete"))
        self.assertEqual(TranscriptAnalyzer.count_fillers(words), 3)  # um, like, you know


if __name__ == "__main__":
    unittest.main()

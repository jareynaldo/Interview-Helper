"""Host module: runs the whole pipeline for one recorded answer.

record -> split audio -> transcript -> analyzers -> inference -> scoring
"""
import json
import time
from pathlib import Path

from analyzers.audio_analyzer import AudioAnalyzer
from analyzers.transcript_analyzer import TranscriptAnalyzer
from analyzers.video_analyzer import VideoAnalyzer
from core.fact import WorkingMemory
from engine.inference_engine import InferenceEngine
from recording.recorder import Recorder
from scoring.scorer import Scorer
from transcript.transcript_maker import TranscriptMaker

QUESTIONS = Path(__file__).resolve().parent / "data" / "questions.json"


class Session:
    def __init__(self, job_role: str = ""):
        self.job_role = job_role
        self.questions = json.loads(QUESTIONS.read_text())
        self.index = 0
        self.results = []
        self.recorder = Recorder()
        self.transcriber = TranscriptMaker()
        self.audio = AudioAnalyzer()
        self.video = VideoAnalyzer()
        self.text = TranscriptAnalyzer()
        self.engine = InferenceEngine()
        self.scorer = Scorer()

    def current_question(self) -> dict:
        return self.questions[self.index % len(self.questions)]

    def next_question(self) -> dict:
        self.index += 1
        return self.current_question()

    def analyze_answer(self, video_path: str) -> dict:
        timings = {}
        t = time.perf_counter()
        memory = WorkingMemory()
        question = self.current_question()
        memory.add("question_type", question["type"], "engine")

        saved = self.recorder.save_answer(video_path)
        wav = self.recorder.split_audio_video(saved)
        timings["split_s"] = time.perf_counter() - t

        t = time.perf_counter()
        self.audio.run(wav, memory)
        timings["audio_s"] = time.perf_counter() - t

        t = time.perf_counter()
        try:
            words = self.transcriber.transcribe(wav)
            self.text.run(words, memory)
        except Exception as exc:  # noqa: BLE001
            memory.add("transcript_available", False, "transcript", note=str(exc))
        timings["transcript_s"] = time.perf_counter() - t

        t = time.perf_counter()
        self.video.run(saved, memory)
        timings["video_s"] = time.perf_counter() - t

        t = time.perf_counter()
        fired = self.engine.evaluate(memory)
        scores = self.scorer.score_categories(fired, memory)
        timings["inference_s"] = time.perf_counter() - t

        result = {
            "question": question["text"],
            "recording": str(saved),
            "scores": scores,
            "overall": self.scorer.overall(scores),
            "feedback": self.scorer.build_feedback(fired, scores),
            "warnings": self.engine.warnings,
            "explanation": self.engine.explain(memory),
            "facts": memory.to_list(),
            "timings": {k: round(v, 2) for k, v in timings.items()},
        }
        self.results.append(result)
        self._log(result)
        return result

    @staticmethod
    def _log(result: dict) -> None:
        """Save every run as JSON in recordings/ (handy for the test section of the report)."""
        out = Path(result["recording"]).with_suffix(".json")
        out.write_text(json.dumps(result, indent=2, default=str))

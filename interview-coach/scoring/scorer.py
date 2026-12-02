"""Scoring and feedback: turns fired rules into category scores and tips.

Each category starts at 100 and loses the penalty of every rule that fired
in it. Categories whose medium was unreliable are not scored.
"""
CATEGORIES = {
    "visual": ("Visual delivery", "video"),
    "vocal": ("Vocal delivery", ("audio", "transcript")),
    "structure": ("Answer structure", "transcript"),
}


class Scorer:
    def score_categories(self, fired: list, memory) -> dict:
        scores = {}
        for key, (label, sources) in CATEGORIES.items():
            sources = (sources,) if isinstance(sources, str) else sources
            usable = [s for s in sources
                      if memory.get(f"{s}_available") is not False
                      and not memory.get(f"unreliable_{s}", False)]
            if not usable:
                scores[label] = None          # not scored
                continue
            penalty = sum(r.penalty for r in fired if r.category == key)
            scores[label] = max(0, 100 - penalty)
        return scores

    @staticmethod
    def overall(scores: dict):
        vals = [v for v in scores.values() if v is not None]
        return round(sum(vals) / len(vals)) if vals else None

    @staticmethod
    def build_feedback(fired: list, scores: dict) -> dict:
        weaknesses = [{"rule": r.id, "flag": r.flag, "tip": r.tip} for r in fired if r.flag]
        strengths = [label for label, s in scores.items() if s == 100]
        return {"weaknesses": weaknesses, "strengths": strengths}

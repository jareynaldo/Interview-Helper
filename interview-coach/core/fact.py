"""Shared core: a Fact is one measurement produced by an analyzer.

Every analyzer (audio, video, transcript) outputs Facts in this same format,
so the inference engine never needs to know which medium a fact came from.
"""
from dataclasses import dataclass, field, asdict
from typing import Any, Optional


@dataclass
class Fact:
    name: str                      # e.g. "speaking_rate_wpm"
    value: Any                     # e.g. 172.4
    source: str                    # "audio", "video", "transcript", or "engine"
    t_start: Optional[float] = None  # seconds into the answer
    t_end: Optional[float] = None
    note: str = ""                 # optional human-readable detail

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class WorkingMemory:
    """Holds every Fact for one answer. Analyzers write, the engine reads."""
    facts: dict = field(default_factory=dict)

    def add_fact(self, fact: Fact) -> None:
        self.facts[fact.name] = fact

    def add(self, name: str, value: Any, source: str, t_start=None, t_end=None, note="") -> Fact:
        fact = Fact(name, value, source, t_start, t_end, note)
        self.add_fact(fact)
        return fact

    def get(self, name: str, default=None) -> Any:
        fact = self.facts.get(name)
        return fact.value if fact is not None else default

    def has(self, name: str) -> bool:
        return name in self.facts

    def clear(self) -> None:
        self.facts.clear()

    def to_list(self) -> list:
        return [f.to_dict() for f in self.facts.values()]

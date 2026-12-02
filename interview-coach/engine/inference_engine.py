"""Forward-chaining inference engine.

1. Quality rules run first and mark unreliable media.
2. Behavior rules run in a loop: any rule whose IF part matches fires,
   asserts its THEN fact, and the loop repeats so new facts can trigger
   more rules (e.g. R11 builds on R1 and R9). It stops when nothing new fires.
"""
from core.fact import WorkingMemory
from engine.rule import KnowledgeBase


class InferenceEngine:
    def __init__(self, kb: KnowledgeBase = None):
        self.kb = kb or KnowledgeBase()
        self.fired = []        # rules that fired, in order
        self.warnings = []     # quality messages

    def _medium_ok(self, rule, memory: WorkingMemory) -> bool:
        if rule.source in ("engine", None):
            return True
        if memory.get(f"{rule.source}_available") is False:
            return False
        return not memory.get(f"unreliable_{rule.source}", False)

    def evaluate(self, memory: WorkingMemory) -> list:
        self.fired, self.warnings = [], []

        # Unavailable media (analyzer crashed or no API key) -> warn
        for medium in ("audio", "video", "transcript"):
            fact = memory.facts.get(f"{medium}_available")
            if fact is not None and fact.value is False:
                self.warnings.append(f"{medium.capitalize()} could not be analyzed ({fact.note}).")

        # Phase 1: input-quality rules
        for rule in self.kb.quality_rules():
            if rule.matches(memory):
                memory.add(rule.then, True, "engine", note=rule.id)
                self.warnings.append(rule.message)

        # Phase 2: forward chaining over behavior rules
        changed = True
        while changed:
            changed = False
            for rule in self.kb.behavior_rules():
                if rule in self.fired or not self._medium_ok(rule, memory):
                    continue
                if rule.matches(memory):
                    memory.add(rule.then, True, "engine", note=rule.id)
                    self.fired.append(rule)
                    changed = True
        return self.fired

    def explain(self, memory: WorkingMemory) -> list:
        """Retrospective explanation: which facts made each rule fire."""
        lines = []
        for rule in self.fired:
            evidence = ", ".join(f"{name} = {memory.get(name)}" for name in rule.used_facts())
            lines.append(f"{rule.id} fired because {evidence}")
        return lines

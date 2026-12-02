"""Rule and KnowledgeBase: the expert rules, loaded from rules.json."""
import json
import operator
from pathlib import Path

from core.fact import WorkingMemory

OPS = {
    "<": operator.lt, "<=": operator.le,
    ">": operator.gt, ">=": operator.ge,
    "==": operator.eq, "!=": operator.ne,
}


class Rule:
    def __init__(self, spec: dict):
        self.id = spec["id"]
        self.type = spec.get("type", "behavior")    # "quality" or "behavior"
        self.source = spec.get("source", "engine")  # medium this rule depends on
        self.category = spec.get("category")        # "visual", "vocal", "structure"
        self.penalty = spec.get("penalty", 0)
        self.condition = spec["if"]
        self.then = spec["then"]                     # fact asserted when it fires
        self.flag = spec.get("flag")
        self.tip = spec.get("tip", "")
        self.message = spec.get("message", "")

    def _check(self, cond: dict, memory: WorkingMemory) -> bool:
        if "all" in cond:
            return all(self._check(c, memory) for c in cond["all"])
        if "any" in cond:
            return any(self._check(c, memory) for c in cond["any"])
        value = memory.get(cond["fact"])
        if value is None:          # missing fact -> rule cannot fire
            return False
        return OPS[cond["op"]](value, cond["value"])

    def matches(self, memory: WorkingMemory) -> bool:
        return self._check(self.condition, memory)

    def used_facts(self, cond=None) -> list:
        """Names of the facts this rule reads (for explanations)."""
        cond = cond or self.condition
        if "all" in cond or "any" in cond:
            out = []
            for c in cond.get("all", cond.get("any")):
                out += self.used_facts(c)
            return out
        return [cond["fact"]]


class KnowledgeBase:
    def __init__(self, path=None):
        path = Path(path or Path(__file__).with_name("rules.json"))
        data = json.loads(path.read_text())
        self.rules = [Rule(r) for r in data["rules"]]

    def quality_rules(self):
        return [r for r in self.rules if r.type == "quality"]

    def behavior_rules(self):
        return [r for r in self.rules if r.type != "quality"]

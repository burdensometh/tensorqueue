"""Report potentially visible writes and pending writers for a physical region."""

from __future__ import annotations

from dataclasses import dataclass

from .document import EvidenceError
from .timeline import analyze_timeline


@dataclass(frozen=True, slots=True)
class Region:
    allocation: str
    generation: int
    start: int
    stop: int

    def __post_init__(self):
        if not isinstance(self.allocation, str) or not self.allocation:
            raise EvidenceError("region requires an allocation name")
        if type(self.generation) is not int or self.generation < 1:
            raise EvidenceError("region generation must be positive")
        if type(self.start) is not int or type(self.stop) is not int or not 0 <= self.start <= self.stop:
            raise EvidenceError("region must be a valid half-open interval")

    def matches(self, row):
        return row["allocation"] == self.allocation and row["generation"] == self.generation

    def intersections(self, accesses):
        for row in accesses:
            if row["mode"] != "write" or not self.matches(row):
                continue
            start = max(self.start, row["start"])
            stop = min(self.stop, row["stop"])
            if start < stop:
                yield start, stop, row["view"]

    def description(self):
        return {
            "allocation": self.allocation, "generation": self.generation,
            "start": self.start, "stop": self.stop,
        }


@dataclass(frozen=True, slots=True)
class Effect:
    begin: int
    end: int
    ticket: int
    view: str
    tick: int

    def to_dict(self, labels):
        return {
            "start": self.begin, "stop": self.end, "ticket": self.ticket,
            "writer": labels.get(self.ticket), "view": self.view or None, "tick": self.tick,
        }


def _overlay(prior, effect):
    result = []
    updated = False
    for old in prior:
        if old.end <= effect.begin:
            result.append(old)
            continue
        if old.begin >= effect.end:
            if not updated:
                result.append(effect)
                updated = True
            result.append(old)
            continue
        if old.begin < effect.begin:
            result.append(Effect(old.begin, effect.begin, old.ticket, old.view, old.tick))
        if old.end > effect.end:
            result.append(effect)
            updated = True
            result.append(Effect(effect.end, old.end, old.ticket, old.view, old.tick))
    if not updated:
        result.append(effect)
    return result


class Visibility:
    """Use a serialized event prefix to expose last admitted span writers."""

    def __init__(self, evidence, region):
        analyze_timeline(evidence)
        self.document = evidence
        self.region = region
        self.labels = {row["ticket"]: row["label"] for row in evidence["jobs"]}
        self.accesses = {row["ticket"]: row["accesses"] for row in evidence["admissions"]}

    def _allocation(self, mark_index):
        try:
            mark = self.document["actions"][mark_index]
        except IndexError as exc:
            raise EvidenceError("visibility action is out of range") from exc
        live = False
        size = None
        retired = False
        for event in self.document["arena_events"][:mark["arena_after"]]:
            if not self.region.matches(event):
                continue
            if event["action"] == "allocate":
                size = event["bytes"]
                live = True
            elif event["action"] == "retire":
                retired = True
            elif event["action"] == "release":
                live = False
        if size is None:
            raise EvidenceError("visibility generation is not present at the selected action")
        if self.region.stop > size:
            raise EvidenceError("visibility region extends beyond its allocation")
        return live, retired

    def run(self, mark_index=None):
        if mark_index is None:
            mark_index = len(self.document["actions"]) - 1
        if type(mark_index) is not int or mark_index < 0:
            raise EvidenceError("visibility action index must be nonnegative")
        live, retired = self._allocation(mark_index)
        mark = self.document["actions"][mark_index]
        active = {}
        successful = []
        aborted = []
        baseline = Effect(self.region.start, self.region.stop, 0, "", 0)
        spans = [baseline] if baseline.begin < baseline.end else []
        for event in self.document["events"][:mark["events_after"]]:
            ticket = event["ticket"]
            kind = event["kind"]
            if kind == "submit":
                contacts = tuple(self.region.intersections(self.accesses[ticket]))
                if contacts:
                    active[ticket] = (contacts, "queued")
            elif ticket in active:
                hits, state = active[ticket]
                if kind == "start":
                    active[ticket] = hits, "running"
                    continue
                del active[ticket]
                if event["detail"]["state"] == "succeeded":
                    successful.append(self.labels[ticket])
                    for begin, end, view in hits:
                        spans = _overlay(spans, Effect(begin, end, ticket, view, event["tick"]))
                else:
                    aborted.append({"label": self.labels[ticket], "state": event["detail"]["state"]})
        return {
            "region": self.region.description(),
            "allocation_exists": live,
            "retired": retired,
            "at_action": mark_index,
            "tick": mark["after"],
            "precision": "enclosing-byte-span",
            "last_writers": [row.to_dict(self.labels) for row in spans] if live else [],
            "completed_writers": successful,
            "aborted_writers": aborted,
            "pending_writers": [
                {
                    "label": self.labels[ticket], "state": state,
                    "spans": [{"start": start, "stop": stop, "view": view} for start, stop, view in hits],
                }
                for ticket, (hits, state) in sorted(active.items())
            ],
        }


def analyze_visibility(evidence, region, mark_index=None):
    return Visibility(evidence, region).run(mark_index)

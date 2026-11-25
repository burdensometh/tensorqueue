"""Replay storage events to detect leaks, premature frees, and stale generations."""

from __future__ import annotations

from dataclasses import dataclass, field

from .document import EvidenceError, validate_evidence


@dataclass(slots=True)
class Life:
    size: int
    allocated_at: int
    retired_at: int | None = None
    released_at: int | None = None
    held: set[int] = field(default_factory=set)
    pin_peak: int = 0
    bytes_ticks: int = 0

    def advance(self, duration):
        self.bytes_ticks += duration * self.size

    def to_dict(self, key):
        return {
            "name": key[0],
            "generation": key[1],
            "size": self.size,
            "allocated_at": self.allocated_at,
            "retired_at": self.retired_at,
            "released_at": self.released_at,
            "pins": sorted(self.held),
            "peak_pins": self.pin_peak,
            "byte_ticks": self.bytes_ticks,
        }


class AllocatorLedger:
    def __init__(self, document):
        self.document = validate_evidence(document)
        summary = self.document["summary"].get("storage")
        if not isinstance(summary, dict) or not isinstance(summary.get("arena"), dict):
            raise EvidenceError("missing arena summary")
        self.expected = summary["arena"]
        self.capacity = self.expected.get("capacity")
        if type(self.capacity) is not int or self.capacity < 0:
            raise EvidenceError("invalid arena capacity")
        self.used = 0
        self.peak = 0
        self.live = {}
        self.seen = {}
        self.active_by_name = {}
        self.generation = {}
        self.released_at_mark = set()
        self.lease_members = {}
        self.closed_leases = set()
        self.total_bytes = 0
        self.elapsed = 0

    def _allocation(self, key, row, mark):
        name, generation = key
        if name in self.active_by_name or generation != self.generation.get(name, 0) + 1:
            raise EvidenceError(f"invalid allocation generation {name}@{generation}")
        size = row["bytes"]
        self.used += size
        self.total_bytes += size
        self.peak = max(self.peak, self.used)
        if self.used > self.capacity:
            raise EvidenceError("declared arena capacity was exceeded")
        life = Life(size, mark)
        self.active_by_name[name] = key
        self.generation[name] = generation
        self.live[key] = life
        self.seen[key] = life

    def _pin(self, key, life, row):
        lease = row["lease_id"]
        if life.retired_at is not None or lease in life.held or lease in self.closed_leases:
            raise EvidenceError(f"invalid pin of {key} by lease {lease}")
        life.held.add(lease)
        life.pin_peak = max(life.pin_peak, len(life.held))
        self.lease_members.setdefault(lease, set()).add(key)

    def _unpin(self, key, life, row):
        lease = row["lease_id"]
        if lease not in life.held:
            raise EvidenceError(f"unpin of unheld allocation {key}")
        life.held.remove(lease)
        members = self.lease_members[lease]
        members.remove(key)
        if not members:
            del self.lease_members[lease]
            self.closed_leases.add(lease)
        if life.retired_at is not None and not life.held:
            self.released_at_mark.add(key)

    def _retire(self, key, life, mark):
        name, _ = key
        if self.active_by_name.get(name) != key:
            raise EvidenceError(f"attempted re-retirement of {key}")
        del self.active_by_name[name]
        life.retired_at = mark
        if not life.held:
            self.released_at_mark.add(key)

    def _release(self, key, life, mark):
        if key not in self.released_at_mark or life.held:
            raise EvidenceError(f"release without retired unheld allocation {key}")
        life.released_at = mark
        self.used -= life.size
        self.released_at_mark.remove(key)
        del self.live[key]

    def _event(self, row, mark):
        key = row["allocation"], row["generation"]
        action = row["action"]
        if action == "allocate":
            self._allocation(key, row, mark)
            return
        life = self.live.get(key)
        if life is None or life.size != row["bytes"]:
            raise EvidenceError(f"event {action!r} on untracked allocation {key}")
        match action:
            case "pin":
                self._pin(key, life, row)
            case "unpin":
                self._unpin(key, life, row)
            case "retire":
                self._retire(key, life, mark)
            case "release":
                self._release(key, life, mark)

    def _advance(self, until):
        delta = until - self.elapsed
        if delta < 0:
            raise EvidenceError("arena chronology goes backwards")
        for life in self.live.values():
            life.advance(delta)
        self.elapsed = until

    def _check_summary(self):
        live = [
            {
                "name": key[0], "generation": key[1],
                "size": life.size, "life": "live" if life.retired_at is None else "retiring",
                "holders": sorted(life.held),
            }
            for key, life in sorted(self.live.items())
        ]
        observed = self.used, self.peak, live
        expected = self.expected.get("used"), self.expected.get("peak"), self.expected.get("live")
        if observed != expected or self.lease_members or self.expected.get("leases") != 0:
            raise EvidenceError("final allocator state differs from the replayed ledger")

    def run(self):
        cursor = 0
        previous_tick = 0
        arena = self.document["arena_events"]
        for index, mark in enumerate(self.document["actions"]):
            if mark["arena_before"] != cursor or mark["arena_after"] > len(arena):
                raise EvidenceError(f"invalid arena event range at action {index}")
            if mark["before"] != previous_tick:
                raise EvidenceError(f"invalid arena clock boundary at action {index}")
            self._advance(mark["before"])
            # V1 only binds allocator effects to their enclosing host action. An exact
            # device tick cannot be recovered from the serialized allocator row.
            self._advance(mark["after"])
            for event in arena[cursor:mark["arena_after"]]:
                self._event(event, index)
            if self.released_at_mark:
                raise EvidenceError(f"retired allocations remained uncollected after action {index}")
            previous_tick = mark["after"]
            cursor = mark["arena_after"]
        if cursor != len(arena):
            raise EvidenceError("unaccounted allocator events")
        self._check_summary()
        return {
            "capacity": self.capacity,
            "peak": self.peak,
            "retained": self.used,
            "allocated_bytes": self.total_bytes,
            "generations": [life.to_dict(key) for key, life in sorted(self.seen.items())],
            "byte_tick_basis": "end-of-action",
        }


def analyze_allocator(document):
    return AllocatorLedger(document).run()

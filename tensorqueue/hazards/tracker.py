"""Conservative byte hazards over live tickets and allocation generations."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from tensorqueue.storage import AllocationKey, ByteSpan, View


class HazardError(ValueError):
    pass


class AccessMode(str, Enum):
    READ = "read"
    WRITE = "write"


class Relation(str, Enum):
    RAW = "read-after-write"
    WAR = "write-after-read"
    WAW = "write-after-write"


@dataclass(frozen=True, slots=True)
class Access:
    name: str
    key: AllocationKey
    span: ByteSpan
    mode: AccessMode

    @classmethod
    def from_view(cls, view: View, mode: AccessMode) -> Access:
        return cls(view.name, view.allocation, view.span, mode)

    def to_dict(self) -> dict[str, object]:
        return {
            "view": self.name,
            "allocation": self.key.name,
            "generation": self.key.generation,
            "start": self.span.start,
            "stop": self.span.stop,
            "mode": self.mode.value,
        }


@dataclass(frozen=True, slots=True)
class Footprint:
    ticket: int
    accesses: tuple[Access, ...]

    @classmethod
    def create(cls, ticket: int, accesses: Iterable[Access]) -> Footprint:
        if type(ticket) is not int or ticket <= 0:
            raise HazardError("ticket must be a positive integer")
        return cls(ticket, tuple(dict.fromkeys(accesses)))

    @property
    def keys(self) -> frozenset[AllocationKey]:
        return frozenset(access.key for access in self.accesses)


@dataclass(frozen=True, slots=True)
class Conflict:
    prior_ticket: int
    current_ticket: int
    key: AllocationKey
    overlap: ByteSpan
    relation: Relation
    prior_view: str
    current_view: str

    def to_dict(self) -> dict[str, object]:
        return {
            "prior_ticket": self.prior_ticket,
            "current_ticket": self.current_ticket,
            "allocation": self.key.name,
            "generation": self.key.generation,
            "start": self.overlap.start,
            "stop": self.overlap.stop,
            "relation": self.relation.value,
            "prior_view": self.prior_view,
            "current_view": self.current_view,
        }


def relation(prior: AccessMode, current: AccessMode) -> Relation | None:
    if current is AccessMode.WRITE:
        return Relation.WAW if prior is AccessMode.WRITE else Relation.WAR
    if prior is AccessMode.WRITE:
        return Relation.RAW
    return None


class HazardTracker:
    """Indexes each live footprint by allocation and retains its admission evidence."""

    def __init__(self) -> None:
        self._active: dict[int, Footprint] = {}
        self._by_key: dict[AllocationKey, dict[int, tuple[Access, ...]]] = {}
        self._evidence: dict[int, tuple[Conflict, ...]] = {}
        self._last_ticket = 0
        self._probes = 0
        self._peak_active = 0
        self._relations: Counter[str] = Counter()

    def conflicts(self, footprint: Footprint) -> tuple[Conflict, ...]:
        records = []
        for current in footprint.accesses:
            if not current.span.size:
                continue
            for ticket, accesses in self._by_key.get(current.key, {}).items():
                for prior in accesses:
                    self._probes += 1
                    kind = relation(prior.mode, current.mode)
                    if kind is None:
                        continue
                    overlap = prior.span.intersection(current.span)
                    if overlap is not None:
                        records.append(Conflict(
                            ticket,
                            footprint.ticket,
                            current.key,
                            overlap,
                            kind,
                            prior.name,
                            current.name,
                        ))
        return tuple(sorted(
            set(records),
            key=lambda row: (
                row.prior_ticket, row.key, row.overlap,
                row.relation.value, row.prior_view, row.current_view,
            ),
        ))

    def admit(
        self, footprint: Footprint, *, conflicts: tuple[Conflict, ...] | None = None
    ) -> tuple[Conflict, ...]:
        if footprint.ticket <= self._last_ticket:
            raise HazardError("hazard tickets must increase")
        records = self.conflicts(footprint) if conflicts is None else conflicts
        grouped: dict[AllocationKey, list[Access]] = {}
        for access in footprint.accesses:
            if access.span.size:
                grouped.setdefault(access.key, []).append(access)
        for key, accesses in grouped.items():
            self._by_key.setdefault(key, {})[footprint.ticket] = tuple(accesses)
        self._last_ticket = footprint.ticket
        self._active[footprint.ticket] = footprint
        self._evidence[footprint.ticket] = records
        self._peak_active = max(self._peak_active, len(self._active))
        self._relations.update(record.relation.value for record in records)
        return records

    def release(self, ticket: int) -> None:
        footprint = self._active.pop(ticket, None)
        if footprint is None:
            raise HazardError(f"unknown live ticket {ticket}")
        for key in footprint.keys:
            group = self._by_key.get(key)
            if group is None:
                continue
            group.pop(ticket, None)
            if not group:
                del self._by_key[key]

    def evidence(self, ticket: int) -> tuple[Conflict, ...]:
        if ticket not in self._evidence:
            raise HazardError(f"ticket {ticket} was not admitted")
        return self._evidence[ticket]

    def inspect(self) -> dict[str, object]:
        return {
            "live": sorted(self._active),
            "indexed_allocations": len(self._by_key),
            "active_accesses": sum(
                len(accesses)
                for group in self._by_key.values()
                for accesses in group.values()
            ),
            "peak_live": self._peak_active,
            "access_probes": self._probes,
            "relations": dict(sorted(self._relations.items())),
        }

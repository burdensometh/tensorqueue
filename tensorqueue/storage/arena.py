"""Byte arenas with explicit retirement and allocation-generation leases."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable

from .layout import ByteSpan, StorageError


class Life(str, Enum):
    LIVE = "live"
    RETIRING = "retiring"
    RELEASED = "released"


@dataclass(frozen=True, order=True, slots=True)
class AllocationKey:
    name: str
    generation: int

    def label(self) -> str:
        return f"{self.name}@{self.generation}"


@dataclass(slots=True)
class Allocation:
    key: AllocationKey
    size: int
    bytes: bytearray
    life: Life = Life.LIVE
    holders: set[int] = field(default_factory=set)

    def view_bytes(self, span: ByteSpan) -> bytes:
        self.check_span(span)
        return bytes(self.bytes[span.start:span.stop])

    def check_span(self, span: ByteSpan) -> None:
        if self.life is Life.RELEASED:
            raise StorageError(f"allocation {self.key.label()} is released")
        if span.stop > self.size:
            raise StorageError("byte range extends beyond allocation")


@dataclass(frozen=True, slots=True)
class Lease:
    id: int
    keys: frozenset[AllocationKey]


@dataclass(frozen=True, slots=True)
class ArenaEvent:
    action: str
    key: AllocationKey
    size: int
    lease_id: int | None = None

    def to_dict(self) -> dict[str, str | int | None]:
        return {
            "action": self.action,
            "allocation": self.key.name,
            "generation": self.key.generation,
            "bytes": self.size,
            "lease_id": self.lease_id,
        }


class Arena:
    def __init__(self, capacity: int):
        if type(capacity) is not int or capacity < 0:
            raise StorageError("arena capacity must be a nonnegative integer")
        self.capacity = capacity
        self._used = 0
        self._peak = 0
        self._generation: Counter[str] = Counter()
        self._active: dict[str, AllocationKey] = {}
        self._items: dict[AllocationKey, Allocation] = {}
        self._leases: dict[int, Lease] = {}
        self._next_lease = 1
        self._events: list[ArenaEvent] = []

    @property
    def used(self) -> int:
        return self._used

    @property
    def peak(self) -> int:
        return self._peak

    def events(self, since: int = 0) -> tuple[ArenaEvent, ...]:
        return tuple(self._events[since:])

    @property
    def event_count(self) -> int:
        return len(self._events)

    def allocate(
        self, name: str, size: int, initial: bytes | None = None
    ) -> Allocation:
        if not isinstance(name, str) or not name or "@" in name:
            raise StorageError("allocation name is empty or contains @")
        if type(size) is not int or size < 0:
            raise StorageError("allocation size must be a nonnegative integer")
        if initial is not None and len(initial) != size:
            raise StorageError("initial byte size differs from allocation size")
        if name in self._active:
            raise StorageError(f"allocation {name!r} already exists")
        if size > self.capacity - self._used:
            raise StorageError(f"allocation {name!r} exceeds arena capacity")
        data = bytearray(size if initial is None else initial)
        self._generation[name] += 1
        key = AllocationKey(name, self._generation[name])
        item = Allocation(key, size, data)
        self._items[key] = item
        self._active[name] = key
        self._used += size
        self._peak = max(self._peak, self._used)
        self._events.append(ArenaEvent("allocate", key, size))
        return item

    def key(self, name: str) -> AllocationKey:
        try:
            return self._active[name]
        except KeyError as exc:
            raise StorageError(f"allocation {name!r} is unavailable") from exc

    def get(self, key: AllocationKey, lease: Lease | None = None) -> Allocation:
        item = self._items.get(key)
        if item is None:
            raise StorageError(f"allocation {key.label()} is unavailable")
        if lease is not None:
            if self._leases.get(lease.id) is not lease or key not in lease.keys:
                raise StorageError(f"lease does not hold {key.label()}")
        elif item.life is not Life.LIVE:
            raise StorageError(f"allocation {key.label()} requires a live lease")
        return item

    def pin(self, keys: Iterable[AllocationKey]) -> Lease:
        unique = frozenset(keys)
        items = [self.get(key) for key in sorted(unique)]
        ticket = Lease(self._next_lease, unique)
        self._next_lease += 1
        self._leases[ticket.id] = ticket
        for item in items:
            item.holders.add(ticket.id)
            self._events.append(ArenaEvent("pin", item.key, item.size, ticket.id))
        return ticket

    def unpin(self, lease: Lease) -> None:
        if self._leases.get(lease.id) is not lease:
            raise StorageError("lease is unavailable")
        del self._leases[lease.id]
        for key in sorted(lease.keys):
            item = self._items[key]
            item.holders.remove(lease.id)
            self._events.append(ArenaEvent("unpin", key, item.size, lease.id))
            if not item.holders and item.life is Life.RETIRING:
                self._release(item)

    def retire(self, name: str) -> AllocationKey:
        key = self.key(name)
        item = self._items[key]
        del self._active[name]
        item.life = Life.RETIRING
        self._events.append(ArenaEvent("retire", key, item.size))
        if not item.holders:
            self._release(item)
        return key

    def _release(self, item: Allocation) -> None:
        item.life = Life.RELEASED
        item.bytes.clear()
        self._used -= item.size
        del self._items[item.key]
        self._events.append(ArenaEvent("release", item.key, item.size))

    def check_consistency(self) -> None:
        occupied = 0
        reconstructed: dict[int, set[AllocationKey]] = {}
        for key, allocation in self._items.items():
            if allocation.key != key or len(allocation.bytes) != allocation.size:
                raise StorageError(f"arena backing differs from allocation {key.label()}")
            if not 0 < key.generation <= self._generation[key.name]:
                raise StorageError(f"untracked generation for {key.label()}")
            if allocation.life is Life.RELEASED:
                raise StorageError(f"released allocation {key.label()} remains in the arena")
            active = self._active.get(key.name) == key
            if active != (allocation.life is Life.LIVE):
                raise StorageError(f"arena name binding differs from lifecycle of {key.label()}")
            if not active and not allocation.holders:
                raise StorageError(f"retired allocation {key.label()} has no holders")
            occupied += allocation.size
            for lease_id in allocation.holders:
                reconstructed.setdefault(lease_id, set()).add(key)
        if any(key.name != name or key not in self._items for name, key in self._active.items()):
            raise StorageError("arena contains a dangling name binding")
        if occupied != self._used or not 0 <= occupied <= self._peak <= self.capacity:
            raise StorageError("arena accounting does not match resident allocations")
        for lease_id, lease in self._leases.items():
            if lease.id != lease_id or lease.keys != reconstructed.pop(lease_id, set()):
                raise StorageError(f"allocation holders differ from lease {lease_id}")
        if reconstructed:
            raise StorageError("allocation references an unknown lease")

    def inspect(self) -> dict[str, object]:
        return {
            "capacity": self.capacity,
            "used": self._used,
            "peak": self._peak,
            "leases": len(self._leases),
            "live": [
                {
                    "name": item.key.name,
                    "generation": item.key.generation,
                    "size": item.size,
                    "life": item.life.value,
                    "holders": sorted(item.holders),
                }
                for item in sorted(self._items.values(), key=lambda record: record.key)
            ],
        }

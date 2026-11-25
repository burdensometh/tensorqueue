"""Shared lane slots, engine slots, and scratch reservations."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True, slots=True)
class Reservation:
    lane: str
    engine: str | None
    scratch: int


class Resources:
    def __init__(self, lanes: Mapping[str, int], engines: Mapping[str, int], scratch: int):
        self.lanes = self._capacities(lanes, "lanes")
        self.engines = self._capacities(engines, "engines")
        if type(scratch) is not int or scratch < 0:
            raise ValueError("scratch capacity must be a nonnegative integer")
        self.scratch_capacity = scratch
        self._lane_use: Counter[str] = Counter()
        self._engine_use: Counter[str] = Counter()
        self._scratch_use = 0
        self._scratch_peak = 0
        self._tickets: dict[int, Reservation] = {}

    @staticmethod
    def _capacities(source: Mapping[str, int], label: str) -> dict[str, int]:
        items = dict(source)
        if not items:
            raise ValueError(f"{label} are required")
        for name, size in items.items():
            if not isinstance(name, str) or not name or type(size) is not int or size <= 0:
                raise ValueError(f"invalid {label} capacity")
        return items

    def can_reserve(self, request: Reservation) -> bool:
        return (
            self._lane_use[request.lane] < self.lanes[request.lane]
            and (
                request.engine is None
                or self._engine_use[request.engine] < self.engines[request.engine]
            )
            and request.scratch <= self.scratch_capacity - self._scratch_use
        )

    def acquire(self, ticket: int, request: Reservation) -> None:
        if ticket in self._tickets or not self.can_reserve(request):
            raise RuntimeError(f"cannot acquire resources for {ticket}")
        self._tickets[ticket] = request
        self._lane_use[request.lane] += 1
        if request.engine is not None:
            self._engine_use[request.engine] += 1
        self._scratch_use += request.scratch
        self._scratch_peak = max(self._scratch_peak, self._scratch_use)

    def release(self, ticket: int) -> None:
        request = self._tickets.pop(ticket)
        self._lane_use[request.lane] -= 1
        if request.engine is not None:
            self._engine_use[request.engine] -= 1
        self._scratch_use -= request.scratch

    def inspect(self) -> dict[str, object]:
        return {
            "lanes": {lane: self._lane_use[lane] for lane in sorted(self.lanes)},
            "engines": {engine: self._engine_use[engine] for engine in sorted(self.engines)},
            "scratch_capacity": self.scratch_capacity,
            "scratch_used": self._scratch_use,
            "scratch_peak": self._scratch_peak,
        }

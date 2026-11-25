"""Re-execute host action prefixes and inspect their live device state."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Iterable

from tensorqueue.commands import Action, Scenario
from tensorqueue.storage import StorageError

from .device import DeviceError
from .scenario import Session


@dataclass(frozen=True, slots=True)
class ReplayPoint:
    action_count: int
    tick: int
    history_sha256: str
    queued: tuple[str, ...]
    running: tuple[str, ...]
    terminal: tuple[tuple[str, str], ...]
    values: dict[str, tuple[int | float, ...]]
    absent: tuple[str, ...]
    arena_bytes: int
    scratch_bytes: int
    hazards: tuple[int, ...]
    next_completion: int | None

    def to_dict(self):
        return {
            "action_count": self.action_count,
            "tick": self.tick,
            "history_sha256": self.history_sha256,
            "queued": list(self.queued),
            "running": list(self.running),
            "terminal": dict(self.terminal),
            "values": {name: list(row) for name, row in self.values.items()},
            "absent": list(self.absent),
            "arena_bytes": self.arena_bytes,
            "scratch_bytes": self.scratch_bytes,
            "hazards": list(self.hazards),
            "next_completion": self.next_completion,
        }


def _encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("ascii")


class PrefixReplay:
    """Replay from input actions. Captured points are observations of a running device."""

    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.session = Session(scenario)
        self._next = 0
        topology = scenario.to_dict()
        topology.pop("actions")
        topology.pop("outputs")
        self._identity = sha256()
        self._append_identity(topology)

    def _append_identity(self, value):
        self._identity.update(_encode(value))
        self._identity.update(b"\n")

    @property
    def position(self) -> int:
        return self._next

    def _next_action(self):
        action = self.scenario.actions[self._next]
        self.session.apply(action)
        self._append_identity(action.to_dict())
        self._next += 1

    @staticmethod
    def _read_output(engine, label, missing):
        if label not in engine.storage.names():
            missing.append(label)
            return None
        try:
            return engine.output(label)
        except StorageError as exc:
            raise DeviceError(f"cannot read view {label!r} at replay boundary: {exc}") from exc

    def _state(self, views):
        engine = self.session.engine
        pending = []
        running = []
        terminal = []
        due = []
        for job in engine.queues.jobs():
            if job.state.terminal:
                terminal.append((job.label, job.state.value))
            elif job.state.value == "running":
                running.append(job.label)
                due.append(job.due)
            else:
                pending.append(job.label)
        values = {}
        absent = []
        for label in views:
            result = self._read_output(engine, label, absent)
            if result is not None:
                values[label] = result
        used = engine.queues.resources.inspect()["scratch_used"]
        return ReplayPoint(
            self._next, engine.clock, self._identity.hexdigest(), tuple(pending), tuple(running),
            tuple(terminal), values, tuple(absent), engine.storage.arena.used, used,
            tuple(engine.hazards.inspect()["live"]), min(due, default=None),
        )

    def seek(self, action_count: int, views: Iterable[str] = ()) -> ReplayPoint:
        if type(action_count) is not int or not self._next <= action_count <= len(self.scenario.actions):
            raise DeviceError("replay position must be within the unvisited action range")
        names = tuple(dict.fromkeys(views))
        if any(not isinstance(name, str) or not name for name in names):
            raise DeviceError("replay views must be named")
        while self._next < action_count:
            self._next_action()
        return self._state(names)

    def scan(self, positions: Iterable[int], views: Iterable[str] = ()) -> Iterable[ReplayPoint]:
        views = tuple(views)
        for count in positions:
            yield self.seek(count, views)


@dataclass(frozen=True, slots=True)
class Change:
    action_count: int
    tick: int
    changed: dict[str, object]

    def to_dict(self):
        return {
            "action_count": self.action_count,
            "tick": self.tick,
            "changed": self.changed,
        }


def changes(scenario: Scenario, views: Iterable[str]) -> Iterable[Change]:
    capture = PrefixReplay(scenario)
    views = tuple(views)
    current = capture.seek(0, views)
    for point in capture.scan(range(1, len(scenario.actions) + 1), views):
        before = current.to_dict()
        after = point.to_dict()
        difference = {}
        for field in (
            "queued", "running", "terminal", "values", "absent",
            "arena_bytes", "scratch_bytes", "hazards", "next_completion",
        ):
            if before[field] != after[field]:
                difference[field] = {"before": before[field], "after": after[field]}
        if difference:
            yield Change(point.action_count, point.tick, difference)
        current = point


def build_range(spec: str, end: int) -> tuple[int, ...]:
    """Parse a strictly increasing selection of inclusive positions and ranges."""
    positions = []
    for row in spec.split(","):
        if not row:
            raise DeviceError("replay position is empty")
        pieces = row.split("-")
        if len(pieces) > 2 or any(not item.isascii() or not item.isdecimal() for item in pieces):
            raise DeviceError(f"invalid replay range {row!r}")
        try:
            first, last = int(pieces[0]), int(pieces[-1])
        except ValueError as exc:
            raise DeviceError("replay range exceeds integer limit") from exc
        if first > last or last > end or positions and first <= positions[-1]:
            raise DeviceError(f"out-of-order or out-of-range replay selection {row!r}")
        positions.extend(range(first, last + 1))
    return tuple(positions)

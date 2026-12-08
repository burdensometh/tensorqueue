"""Device queue state, dependencies, and public events."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    BLOCKED = "blocked"

    @property
    def terminal(self) -> bool:
        return self in TERMINAL_STATES


TERMINAL_STATES = frozenset({
    JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED, JobState.BLOCKED,
})


class Reason(str, Enum):
    STREAM = "stream"
    EXPLICIT = "explicit"
    HAZARD = "hazard"
    BARRIER = "barrier"


STORAGE_WAIT_REASONS = frozenset({Reason.HAZARD})


def releases_storage_wait(state: JobState, reasons: frozenset[Reason]) -> bool:
    """Whether a terminal prerequisite frees a pure storage wait.

    Cancellation retires the command's hazard footprint and storage lease without
    touching its target bytes, so an edge that only ordered storage access is
    satisfied by the last committed bytes. Edges that also carry stream, explicit
    or barrier reasons, and failed or blocked prerequisites, keep the original
    blocking rule.
    """
    return state is JobState.CANCELLED and reasons == STORAGE_WAIT_REASONS


@dataclass(frozen=True, slots=True)
class Dependency:
    ticket: int
    reasons: frozenset[Reason]

    def to_dict(self) -> dict[str, object]:
        return {"ticket": self.ticket, "reasons": sorted(reason.value for reason in self.reasons)}


@dataclass(frozen=True, slots=True)
class Stream:
    name: str
    lane: str
    priority: int = 0


@dataclass(frozen=True, slots=True)
class Request:
    ticket: int
    label: str
    stream: str
    engine: str | None
    ticks: int
    dependencies: tuple[Dependency, ...]
    scratch: int


@dataclass(slots=True)
class Job:
    request: Request
    submitted: int
    state: JobState = JobState.QUEUED
    started: int | None = None
    due: int | None = None
    ended: int | None = None
    error: str | None = None

    @property
    def ticket(self) -> int:
        return self.request.ticket

    @property
    def label(self) -> str:
        return self.request.label

    def to_dict(self) -> dict[str, object]:
        return {
            "ticket": self.ticket,
            "label": self.label,
            "stream": self.request.stream,
            "engine": self.request.engine,
            "ticks": self.request.ticks,
            "scratch": self.request.scratch,
            "dependencies": [item.to_dict() for item in self.request.dependencies],
            "submitted": self.submitted,
            "started": self.started,
            "ended": self.ended,
            "state": self.state.value,
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class QueueEvent:
    serial: int
    tick: int
    kind: str
    ticket: int
    label: str
    detail: Mapping[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "serial": self.serial,
            "tick": self.tick,
            "kind": self.kind,
            "ticket": self.ticket,
            "label": self.label,
            "detail": dict(self.detail),
        }

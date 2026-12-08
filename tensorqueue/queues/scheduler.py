"""Deterministic asynchronous scheduling and completion delivery."""

from __future__ import annotations

from collections import Counter
from heapq import heappop, heappush
from types import MappingProxyType
from typing import Iterable, Mapping, Protocol

from .resources import Reservation, Resources
from .state import Job, JobState, QueueEvent, Request, Stream, releases_storage_wait


class SchedulerError(ValueError):
    pass


class DeviceCallbacks(Protocol):
    def start(self, job: Job) -> str | None:
        """Stage start or return a device error."""

    def finish(self, job: Job) -> str | None:
        """Publish the result or return a device error."""

    def settled(self, job: Job) -> None:
        """Release tickets for a terminal job."""


class Scheduler:
    """Runs independent jobs on discrete ticks without sleeping or using wall time."""

    def __init__(
        self,
        lanes: Mapping[str, int],
        engines: Mapping[str, int],
        scratch: int,
        callbacks: DeviceCallbacks,
    ):
        self.resources = Resources(lanes, engines, scratch)
        self._callbacks = callbacks
        self._clock = 0
        self._streams: dict[str, Stream] = {}
        self._jobs: dict[int, Job] = {}
        self._labels: dict[str, int] = {}
        self._pending: set[int] = set()
        self._running: dict[int, Job] = {}
        self._completions: list[tuple[int, int]] = []
        self._events: list[QueueEvent] = []

    @property
    def clock(self) -> int:
        return self._clock

    def register(self, stream: Stream) -> None:
        if not isinstance(stream.name, str) or not stream.name or stream.name in self._streams:
            raise SchedulerError(f"invalid or duplicate stream {stream.name!r}")
        if stream.lane not in self.resources.lanes:
            raise SchedulerError(f"unknown lane {stream.lane!r}")
        if type(stream.priority) is not int:
            raise SchedulerError("stream priority must be an integer")
        self._streams[stream.name] = stream

    def stream(self, name: str) -> Stream:
        try:
            return self._streams[name]
        except KeyError as exc:
            raise SchedulerError(f"unknown stream {name!r}") from exc

    def job(self, value: int | str) -> Job:
        try:
            return self._jobs[self._labels[value] if isinstance(value, str) else value]
        except KeyError as exc:
            raise SchedulerError(f"unknown job {value!r}") from exc

    def jobs(self) -> tuple[Job, ...]:
        return tuple(self._jobs.values())

    def live_tickets(self) -> tuple[int, ...]:
        return tuple(sorted(self._pending | self._running.keys()))

    def events(self, since: int = 0) -> tuple[QueueEvent, ...]:
        return tuple(self._events[since:])

    @property
    def event_count(self) -> int:
        return len(self._events)

    def check_submit(self, request: Request) -> None:
        self.stream(request.stream)
        if request.label in self._labels:
            raise SchedulerError(f"duplicate command {request.label!r}")
        if request.ticket in self._jobs or type(request.ticket) is not int or request.ticket <= 0:
            raise SchedulerError("invalid or duplicate ticket")
        if request.engine is not None and request.engine not in self.resources.engines:
            raise SchedulerError(f"unknown engine {request.engine!r}")
        if type(request.ticks) is not int or request.ticks < 1:
            raise SchedulerError("job duration must be positive")
        if type(request.scratch) is not int or request.scratch < 0:
            raise SchedulerError("job scratch request must be nonnegative")
        if request.scratch > self.resources.scratch_capacity:
            raise SchedulerError(
                f"command {request.label!r} needs {request.scratch} scratch bytes"
            )
        seen = set()
        for dependency in request.dependencies:
            if dependency.ticket not in self._jobs or not dependency.reasons:
                raise SchedulerError("unadmitted or invalid dependency")
            if dependency.ticket in seen:
                raise SchedulerError("duplicate dependency ticket")
            seen.add(dependency.ticket)

    def enqueue(self, request: Request) -> Job:
        self.check_submit(request)
        job = Job(request, self._clock)
        self._jobs[job.ticket] = job
        self._labels[job.label] = job.ticket
        self._pending.add(job.ticket)
        self._event("submit", job, {
            "stream": request.stream,
            "engine": request.engine,
            "scratch": request.scratch,
            "dependencies": tuple(request.dependencies),
        })
        return job

    def _event(self, kind: str, job: Job, detail: dict[str, object]) -> None:
        if kind == "submit":
            detail["dependencies"] = [dep.to_dict() for dep in detail["dependencies"]]
        self._events.append(QueueEvent(
            len(self._events) + 1, self._clock, kind,
            job.ticket, job.label, MappingProxyType(detail),
        ))

    def _settle(self, job: Job, state: JobState, error: str | None = None) -> None:
        if job.state is JobState.RUNNING:
            del self._running[job.ticket]
            self.resources.release(job.ticket)
        else:
            self._pending.remove(job.ticket)
        job.state = state
        job.error = error
        job.ended = self._clock
        self._event("terminal", job, {"state": state.value, "error": error})
        self._callbacks.settled(job)

    def cancel(self, value: int | str) -> bool:
        job = self.job(value)
        if job.state.terminal:
            return False
        self._settle(job, JobState.CANCELLED, "cancelled")
        return True

    def _candidate(self, job: Job) -> Reservation | None:
        unresolved = False
        for dependency in job.request.dependencies:
            prior = self._jobs[dependency.ticket]
            if prior.state.terminal and prior.state is not JobState.SUCCEEDED:
                if releases_storage_wait(prior.state, dependency.reasons):
                    continue
                self._settle(job, JobState.BLOCKED, f"dependency {prior.label!r} {prior.state.value}")
                return None
            if not prior.state.terminal:
                unresolved = True
        if unresolved:
            return None
        stream = self._streams[job.request.stream]
        request = Reservation(stream.lane, job.request.engine, job.request.scratch)
        return request if self.resources.can_reserve(request) else None

    def _start(self, job: Job, reservation: Reservation) -> None:
        self._pending.remove(job.ticket)
        self.resources.acquire(job.ticket, reservation)
        self._running[job.ticket] = job
        job.state = JobState.RUNNING
        job.started = self._clock
        job.due = self._clock + job.request.ticks
        self._event("start", job, {
            "stream": job.request.stream,
            "lane": reservation.lane,
            "engine": reservation.engine,
            "scratch": reservation.scratch,
            "due": job.due,
        })
        error = self._callbacks.start(job)
        if error is not None:
            self._settle(job, JobState.FAILED, error)
        else:
            heappush(self._completions, (job.due, job.ticket))

    def _dispatch(self) -> int:
        changed = 0
        entries = sorted(self._pending, key=lambda ticket: (
            -self._streams[self._jobs[ticket].request.stream].priority, ticket
        ))
        for ticket in entries:
            job = self._jobs[ticket]
            request = self._candidate(job)
            if request is not None:
                self._start(job, request)
            if job.state is not JobState.QUEUED:
                changed += 1
        return changed

    def _ready_completions(self) -> Iterable[Job]:
        while self._completions and self._completions[0][0] <= self._clock:
            _, ticket = heappop(self._completions)
            if ticket in self._running:
                yield self._running[ticket]

    def _finish_ready(self) -> None:
        for job in self._ready_completions():
            error = self._callbacks.finish(job)
            state = JobState.SUCCEEDED if error is None else JobState.FAILED
            self._settle(job, state, error)

    def pump(self) -> None:
        self._finish_ready()
        while self._dispatch():
            pass

    def next_tick(self) -> int | None:
        while self._completions and self._completions[0][1] not in self._running:
            heappop(self._completions)
        return self._completions[0][0] if self._completions else None

    def step(self) -> bool:
        self.pump()
        tick = self.next_tick()
        if tick is None:
            if self._pending:
                raise SchedulerError("queue has blocked jobs and no future completion")
            return False
        self._clock = tick
        self.pump()
        return True

    def advance(self, target: int) -> None:
        if type(target) is not int or target < self._clock:
            raise SchedulerError("target is before the current tick")
        self.pump()
        tick = self.next_tick()
        while tick is not None and tick <= target:
            self._clock = tick
            self.pump()
            tick = self.next_tick()
        self._clock = target

    def wait(self, value: int | str) -> Job:
        job = self.job(value)
        self.pump()
        while not job.state.terminal:
            if not self.step():
                raise SchedulerError(f"command {job.label!r} did not settle")
        return job

    def drain(self) -> None:
        while self.step():
            pass

    def wait_group(
        self,
        values: Iterable[int | str],
        *,
        any_terminal: bool = False,
        until: int | None = None,
    ) -> tuple[Job, ...]:
        """Advance until the requested terminal condition or an absolute tick."""
        if type(any_terminal) is not bool:
            raise SchedulerError("any_terminal must be a boolean")
        if until is not None and (type(until) is not int or until < self._clock):
            raise SchedulerError("group wait deadline precedes the current tick")
        jobs = tuple(self.job(value) for value in values)
        if len({job.ticket for job in jobs}) != len(jobs):
            raise SchedulerError("group wait includes a duplicate command")
        if not jobs:
            return ()
        while True:
            self.pump()
            settled = tuple(job for job in jobs if job.state.terminal)
            if len(settled) == len(jobs) or any_terminal and settled:
                return settled
            if until is not None and self._clock >= until:
                return settled
            tick = self.next_tick()
            if tick is None:
                raise SchedulerError("group wait has no future completion")
            if until is not None and tick > until:
                self._clock = until
                return settled
            self._clock = tick

    def inspect(self) -> dict[str, object]:
        counts = Counter(job.state.value for job in self._jobs.values())
        return {
            "clock": self._clock,
            "counts": dict(sorted(counts.items())),
            "pending": sorted(self._pending),
            "running": sorted(self._running),
            "resources": self.resources.inspect(),
        }

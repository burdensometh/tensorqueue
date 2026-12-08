"""Read-only dispatch diagnostics for a live device controller."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from tensorqueue.queues import Job, JobState, Scheduler, releases_storage_wait


@dataclass(frozen=True, slots=True)
class Blocker:
    kind: str
    name: str
    tickets: tuple[int, ...]
    required: int | None = None
    available: int | None = None

    def to_dict(self):
        return {
            "kind": self.kind,
            "name": self.name,
            "tickets": list(self.tickets),
            "required": self.required,
            "available": self.available,
        }


@dataclass(frozen=True, slots=True)
class DispatchState:
    ticket: int
    label: str
    stream: str
    state: str
    ready: bool
    earliest_tick: int | None
    blockers: tuple[Blocker, ...]

    def to_dict(self):
        return {
            "ticket": self.ticket,
            "label": self.label,
            "stream": self.stream,
            "state": self.state,
            "ready": self.ready,
            "earliest_tick": self.earliest_tick,
            "blockers": [item.to_dict() for item in self.blockers],
        }


class DispatchInspection:
    """Explain feasibility at the current tick without altering dispatch order."""

    def __init__(self, scheduler: Scheduler):
        self.scheduler = scheduler
        self.running = tuple(job for job in scheduler.jobs() if job.state is JobState.RUNNING)
        self.lanes = {}
        self.engines = {}
        for job in self.running:
            lane = self.scheduler.stream(job.request.stream).lane
            self.lanes.setdefault(lane, []).append(job)
            if job.request.engine is not None:
                self.engines.setdefault(job.request.engine, []).append(job)
        self.scratch = sum(job.request.scratch for job in self.running)

    def _dependencies(self, job):
        waits = []
        for edge in job.request.dependencies:
            prior = self.scheduler.job(edge.ticket)
            if prior.state is JobState.SUCCEEDED:
                continue
            if releases_storage_wait(prior.state, edge.reasons):
                continue
            kind = "failed-prerequisite" if prior.state.terminal else "pending-prerequisite"
            waits.append(Blocker(kind, prior.label, (prior.ticket,)))
        return waits

    def _resource_blocks(self, job):
        resources = self.scheduler.resources
        lane = self.scheduler.stream(job.request.stream).lane
        lane_jobs = self.lanes.get(lane, ())
        lane_free = resources.lanes[lane] - len(lane_jobs)
        if lane_free == 0:
            yield Blocker("lane", lane, tuple(item.ticket for item in lane_jobs), 1, lane_free)
        engine = job.request.engine
        if engine is not None:
            engine_jobs = self.engines.get(engine, ())
            free = resources.engines[engine] - len(engine_jobs)
            if free == 0:
                yield Blocker("engine", engine, tuple(item.ticket for item in engine_jobs), 1, free)
        free_scratch = resources.scratch_capacity - self.scratch
        if job.request.scratch > free_scratch:
            tickets = tuple(item.ticket for item in self.running if item.request.scratch)
            yield Blocker("scratch", "device", tickets, job.request.scratch, free_scratch)

    def _resource_tick(self, job, blockers):
        resources = self.scheduler.resources
        lane = self.scheduler.stream(job.request.stream).lane
        engine = job.request.engine
        due = sorted({
            self.scheduler.job(ticket).due
            for blocker in blockers for ticket in blocker.tickets
        })
        for tick in due:
            remaining = tuple(other for other in self.running if other.due > tick)
            occupied_lane = sum(self.scheduler.stream(other.request.stream).lane == lane for other in remaining)
            occupied_engine = sum(other.request.engine == engine for other in remaining)
            scratch = sum(other.request.scratch for other in remaining)
            if (
                occupied_lane < resources.lanes[lane]
                and (engine is None or occupied_engine < resources.engines[engine])
                and scratch + job.request.scratch <= resources.scratch_capacity
            ):
                return tick
        return None

    def explain(self, job: Job) -> DispatchState:
        ticket, label, stream, state = job.ticket, job.label, job.request.stream, job.state.value
        if job.state.terminal:
            return DispatchState(ticket, label, stream, state, False, job.ended, ())
        if job.state is JobState.RUNNING:
            return DispatchState(ticket, label, stream, state, False, job.due, ())
        dependencies = self._dependencies(job)
        if dependencies:
            due = [
                self.scheduler.job(blocker.tickets[0]).due
                for blocker in dependencies
            ]
            earliest = None if None in due else max(due)
            return DispatchState(ticket, label, stream, state, False, earliest, tuple(dependencies))
        blockers = tuple(self._resource_blocks(job))
        if blockers:
            return DispatchState(ticket, label, stream, state, False, self._resource_tick(job, blockers), blockers)
        return DispatchState(ticket, label, stream, state, True, self.scheduler.clock, ())

    def report(self):
        jobs = tuple(self.explain(job) for job in self.scheduler.jobs() if not job.state.terminal)
        blockers = Counter(reason.kind for item in jobs for reason in item.blockers)
        ready = [
            item for item in jobs if item.ready
        ]
        ready.sort(key=lambda row: (-self.scheduler.stream(row.stream).priority, row.ticket))
        return {
            "clock": self.scheduler.clock,
            "ready_order": [row.ticket for row in ready],
            "blockers": dict(sorted(blockers.items())),
            "jobs": [row.to_dict() for row in jobs],
        }

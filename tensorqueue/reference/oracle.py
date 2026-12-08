"""Slow independent simulation for checking the v1 execution contract."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from math import prod
from struct import error as StructError

from tensorqueue.commands import Command, Opcode, Phase, Scenario, Scope

from .memory import Descriptor, Memory, ReferenceFault
from .numeric import evaluate


TERMINAL = {"succeeded", "failed", "blocked", "cancelled"}


@dataclass(slots=True)
class ExpectedJob:
    command: Command
    ticket: int
    inputs: tuple[Descriptor, ...]
    output: Descriptor | None
    engine: str | None
    scratch: int
    ticks: int
    submitted: int
    dependencies: dict[int, set[str]] = field(default_factory=dict)
    state: str = "queued"
    started: int | None = None
    ended: int | None = None
    error: str | None = None
    due: int | None = None
    values: tuple | None = None

    @property
    def label(self):
        return self.command.label

    def dependency_rows(self):
        return [
            {"ticket": ticket, "reasons": sorted(reasons)}
            for ticket, reasons in sorted(self.dependencies.items())
        ]

    def record(self):
        return {
            "ticket": self.ticket,
            "label": self.label,
            "stream": self.command.stream,
            "engine": self.engine,
            "ticks": self.ticks,
            "scratch": self.scratch,
            "dependencies": self.dependency_rows(),
            "submitted": self.submitted,
            "started": self.started,
            "ended": self.ended,
            "state": self.state,
            "error": self.error,
        }


def schedule_shape(command, inputs, output):
    if output is None:
        return None, 0, command.ticks or 1
    allocations = sum(item.nbytes for item in (*inputs, output))
    count = prod(output.shape)
    if command.opcode in {Opcode.COPY, Opcode.FILL, Opcode.TRANSPOSE_COPY}:
        return "copy", allocations, command.ticks or max(1, -(-output.nbytes // 64))
    if command.opcode is Opcode.MATMUL:
        count *= max(1, inputs[0].shape[-1])
    elif command.opcode is Opcode.CONVOLVE1D:
        count *= max(1, inputs[1].shape[1] * inputs[0].shape[-1])
    elif command.opcode is Opcode.SOFTMAX:
        count *= 3
    elif command.opcode in {Opcode.REDUCE_SUM, Opcode.SCATTER_ADD}:
        count += prod(inputs[0 if command.opcode is Opcode.REDUCE_SUM else 2].shape)
    return "compute", allocations, command.ticks or max(1, -(-count // 16))


def hazard_rows(ticket, accesses, live):
    records = set()
    probes = 0
    for before in live:
        for new in accesses:
            if new["start"] == new["stop"]:
                continue
            for old in before["accesses"]:
                if old["start"] == old["stop"]:
                    continue
                if (old["allocation"], old["generation"]) != (new["allocation"], new["generation"]):
                    continue
                probes += 1
                if old["mode"] == new["mode"] == "read":
                    continue
                left = max(old["start"], new["start"])
                right = min(old["stop"], new["stop"])
                if left >= right:
                    continue
                records.add((
                    before["ticket"], new["allocation"], new["generation"],
                    left, right, f'{new["mode"]}-after-{old["mode"]}', old["view"], new["view"],
                ))
    return [
        {
            "prior_ticket": prior, "current_ticket": ticket, "allocation": name, "generation": generation,
            "start": start, "stop": stop, "relation": relation, "prior_view": a, "current_view": b,
        }
        for prior, name, generation, start, stop, relation, a, b in sorted(records)
    ], probes


class Oracle:
    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.memory = Memory(scenario.arena_bytes)
        self.clock = 0
        self.streams = {stream.name: stream for stream in scenario.streams}
        self.jobs = {}
        self.labels = {}
        self.admissions = []
        self.events = []
        self.marks = []
        self.observations = []
        self.scratch_peak = 0
        self.active_peak = 0
        self.conflict_relations = Counter()
        self.hazard_probes = 0

    def _live(self):
        return [item for item in self.jobs.values() if item.state not in TERMINAL]

    def _record_event(self, job, kind, detail):
        self.events.append({
            "serial": len(self.events) + 1,
            "tick": self.clock,
            "kind": kind,
            "ticket": job.ticket,
            "label": job.label,
            "detail": detail,
        })

    def _submit(self, command):
        views = tuple(self.memory.find(label) for label in command.view_names)
        input_views = views[:len(command.inputs)]
        output = views[-1] if command.output is not None else None
        accesses = [item.describe("read") for item in input_views]
        if output is not None:
            accesses.append(output.describe("write"))
        unique = []
        for item in accesses:
            if item not in unique:
                unique.append(item)
        live = self._live()
        live_evidence = (self.admissions[item.ticket - 1] for item in live)
        ticket = len(self.jobs) + 1
        conflicts, probes = hazard_rows(ticket, unique, live_evidence)
        self.hazard_probes += probes
        self.conflict_relations.update(row["relation"] for row in conflicts)
        self.active_peak = max(self.active_peak, len(live) + 1)
        engine, scratch, ticks = schedule_shape(command, input_views, output)
        job = ExpectedJob(command, ticket, input_views, output, engine, scratch, ticks, self.clock)
        tails = [item for item in live if item.command.stream == command.stream]
        if tails:
            job.dependencies.setdefault(tails[-1].ticket, set()).add("stream")
        barriers = [item for item in live if item.command.scope is Scope.DEVICE]
        if barriers:
            job.dependencies.setdefault(barriers[-1].ticket, set()).add("barrier")
        if command.scope is Scope.DEVICE:
            for prior in live:
                job.dependencies.setdefault(prior.ticket, set()).add("barrier")
        for label in command.after:
            job.dependencies.setdefault(self.labels[label], set()).add("explicit")
        for record in conflicts:
            job.dependencies.setdefault(record["prior_ticket"], set()).add("hazard")
        self.memory.hold(ticket, views)
        self.jobs[ticket] = job
        self.labels[job.label] = ticket
        self.admissions.append({
            "ticket": ticket, "command": command.to_dict(), "accesses": unique, "conflicts": conflicts,
        })
        self._record_event(job, "submit", {
            "stream": command.stream,
            "engine": engine,
            "scratch": scratch,
            "dependencies": job.dependency_rows(),
        })

    def _terminal(self, job, state, error=None):
        job.state = state
        job.ended = self.clock
        job.error = error
        self.memory.unhold(job.ticket)
        self._record_event(job, "terminal", {"state": state, "error": error})

    def _usage(self):
        lane_counts = Counter()
        engine_counts = Counter()
        scratch = 0
        for job in self.jobs.values():
            if job.state == "running":
                lane_counts[self.streams[job.command.stream].lane] += 1
                if job.engine is not None:
                    engine_counts[job.engine] += 1
                scratch += job.scratch
        return lane_counts, engine_counts, scratch

    def _start(self, job, lane):
        job.state = "running"
        job.started = self.clock
        job.due = self.clock + job.ticks
        self._record_event(job, "start", {
            "stream": job.command.stream, "lane": lane, "engine": job.engine,
            "scratch": job.scratch, "due": job.due,
        })
        _, _, scratch = self._usage()
        self.scratch_peak = max(self.scratch_peak, scratch)
        fault = job.command.fault
        if fault and fault.phase is Phase.START:
            self._terminal(job, "failed", fault.message)
            return
        try:
            job.values = tuple(self.memory.read(view) for view in job.inputs)
        except ReferenceFault:
            self._terminal(job, "failed", None)

    def _complete(self, job):
        fault = job.command.fault
        if fault and fault.phase is Phase.COMPUTE:
            self._terminal(job, "failed", fault.message)
            return
        try:
            if job.output is not None:
                values = tuple(evaluate(job.command, job.inputs, job.output, job.values))
                if fault and fault.phase is Phase.COMMIT:
                    # Evaluate and encode before the injected commit failure.
                    from struct import pack
                    from .memory import FORMATS
                    for value in values:
                        pack(FORMATS[job.output.dtype][0], value)
                else:
                    self.memory.write(job.output, values)
        except (OverflowError, StructError, ReferenceFault):
            self._terminal(job, "failed", None)
            return
        if fault and fault.phase is Phase.COMMIT:
            self._terminal(job, "failed", fault.message)
        else:
            self._terminal(job, "succeeded")

    def _ready_order(self):
        return sorted(
            (item for item in self.jobs.values() if item.state == "queued"),
            key=lambda item: (-self.streams[item.command.stream].priority, item.ticket),
        )

    @staticmethod
    def _released(job, prior):
        """A cancelled prerequisite frees a dependent that only waited on storage."""
        return prior.state == "cancelled" and job.dependencies[prior.ticket] == {"hazard"}

    def _pump(self):
        for job in self.jobs.values():
            if job.state == "running" and job.due == self.clock:
                self._complete(job)
        changed = True
        while changed:
            changed = False
            for job in self._ready_order():
                priors = [self.jobs[ticket] for ticket in sorted(job.dependencies)]
                failure = next(
                    (
                        old for old in priors
                        if old.state in TERMINAL - {"succeeded"} and not self._released(job, old)
                    ),
                    None,
                )
                if failure is not None:
                    self._terminal(job, "blocked", f"dependency {failure.label!r} {failure.state}")
                    changed = True
                    continue
                if any(old.state != "succeeded" and not self._released(job, old) for old in priors):
                    continue
                lanes, engines, scratch = self._usage()
                lane = self.streams[job.command.stream].lane
                if lanes[lane] >= self.scenario.lanes[lane]:
                    continue
                if job.engine is not None and engines[job.engine] >= self.scenario.engine_slots[job.engine]:
                    continue
                if scratch + job.scratch > self.scenario.scratch_bytes:
                    continue
                self._start(job, lane)
                changed = True

    def _next(self):
        return min((item.due for item in self.jobs.values() if item.state == "running"), default=None)

    def _step(self):
        self._pump()
        due = self._next()
        if due is None:
            if self._live():
                raise ReferenceFault("reference scheduling stopped with pending work")
            return False
        self.clock = due
        self._pump()
        return True

    def _advance(self, target):
        self._pump()
        due = self._next()
        while due is not None and due <= target:
            self.clock = due
            self._pump()
            due = self._next()
        self.clock = target

    def _apply_device_action(self, kind, fields, index):
        match kind:
            case "submit":
                self._submit(fields["command"])
            case "cancel":
                job = self.jobs[self.labels[fields["label"]]]
                if job.state not in TERMINAL:
                    self._terminal(job, "cancelled", "cancelled")
            case "advance":
                self._advance(fields["tick"])
            case "step":
                for _ in range(fields.get("count", 1)):
                    if not self._step():
                        break
            case "wait":
                self._pump()
                job = self.jobs[self.labels[fields["label"]]]
                while job.state not in TERMINAL:
                    if not self._step():
                        raise ReferenceFault("reference wait stopped early")
            case "drain":
                while self._step():
                    pass
            case "observe":
                view = self.memory.find(fields["view"])
                self.observations.append({
                    "action": index, "name": fields["name"], "view": fields["view"],
                    "tick": self.clock, "values": list(self.memory.read(view)),
                })

    def apply(self, action):
        mark = {
            "kind": action.kind,
            "index": len(self.marks),
            "before": self.clock,
            "events_before": len(self.events),
            "arena_before": len(self.memory.events),
        }
        self.memory.apply(action)
        self._apply_device_action(action.kind, action.data, mark["index"])
        mark.update(after=self.clock, events_after=len(self.events), arena_after=len(self.memory.events))
        self.marks.append(mark)

    def document(self):
        from tensorqueue.commands import Action

        self.apply(Action("drain", {}))
        lanes, engines, scratch = self._usage()
        return {
            "version": 1,
            "clock": self.clock,
            "outputs": {
                label: list(self.memory.read(self.memory.find(label))) for label in self.scenario.outputs
            },
            "observations": self.observations,
            "actions": self.marks,
            "jobs": [job.record() for job in self.jobs.values()],
            "events": self.events,
            "arena_events": self.memory.events,
            "admissions": self.admissions,
            "summary": {
                "scheduler": {
                    "clock": self.clock,
                    "counts": dict(Counter(job.state for job in self.jobs.values())),
                    "pending": [],
                    "running": [],
                    "resources": {
                        "lanes": {lane: lanes[lane] for lane in self.scenario.lanes},
                        "engines": {engine: engines[engine] for engine in self.scenario.engine_slots},
                        "scratch_capacity": self.scenario.scratch_bytes,
                        "scratch_used": scratch,
                        "scratch_peak": self.scratch_peak,
                    },
                },
                "hazards": {
                    "live": [],
                    "indexed_allocations": 0,
                    "active_accesses": 0,
                    "peak_live": self.active_peak,
                    "access_probes": self.hazard_probes,
                    "relations": dict(self.conflict_relations),
                },
                "storage": {
                    "arena": self.memory.arena_summary(),
                    "views": self.memory.view_summary(),
                },
            },
        }

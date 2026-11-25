"""The device controller binds immutable plans to queue tickets and storage leases."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping

from tensorqueue.commands import Command, Phase, Scope
from tensorqueue.hazards import Access, AccessMode, Conflict, Footprint, HazardTracker
from tensorqueue.queues import Dependency, Job, JobState, Reason, Scheduler, Stream
from tensorqueue.queues.state import Request
from tensorqueue.storage import AllocationKey, Lease, StorageError, TensorStore, View

from .kernels import KernelError, KernelPlan, Scalar, build_plan, compute
from .diagnostics import DispatchInspection


class DeviceError(ValueError):
    pass


@dataclass(slots=True)
class Ticket:
    plan: KernelPlan
    lease: Lease
    footprint: Footprint
    inputs: tuple[tuple[Scalar, ...], ...] | None = None


@dataclass(frozen=True, slots=True)
class Admission:
    command: Command
    footprint: Footprint
    conflicts: tuple[Conflict, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "ticket": self.footprint.ticket,
            "command": self.command.to_dict(),
            "accesses": [access.to_dict() for access in self.footprint.accesses],
            "conflicts": [record.to_dict() for record in self.conflicts],
        }


class Engine:
    """Single-controller CPU device. Host operations interleave through explicit ticks."""

    def __init__(
        self,
        *,
        arena_bytes: int = 2**20,
        scratch_bytes: int = 2**20,
        lanes: Mapping[str, int] | None = None,
        engine_slots: Mapping[str, int] | None = None,
        streams: Iterable[Stream] | None = None,
    ) -> None:
        self.storage = TensorStore(arena_bytes)
        self.hazards = HazardTracker()
        self.queues = Scheduler(
            {"device": 2} if lanes is None else lanes,
            {"compute": 1, "copy": 1} if engine_slots is None else engine_slots,
            scratch_bytes,
            self,
        )
        if streams is None:
            streams = (Stream("main", next(iter(self.queues.resources.lanes))),)
        for stream in streams:
            self.queues.register(stream)
        self._ticket = 0
        self._live: dict[int, Ticket] = {}
        self._admissions: dict[int, Admission] = {}
        self._by_stream: dict[str, dict[int, None]] = defaultdict(dict)
        self._device_barriers: dict[int, None] = {}

    @property
    def clock(self) -> int:
        return self.queues.clock

    @staticmethod
    def _footprint(ticket: int, plan: KernelPlan) -> Footprint:
        accesses = [Access.from_view(view, AccessMode.READ) for view in plan.inputs]
        if plan.output is not None:
            accesses.append(Access.from_view(plan.output, AccessMode.WRITE))
        return Footprint.create(ticket, accesses)

    def _dependencies(
        self,
        command: Command,
        conflicts: tuple[Conflict, ...],
        explicit: tuple[int, ...],
    ) -> tuple[Dependency, ...]:
        evidence: dict[int, set[Reason]] = defaultdict(set)
        stream_tickets = self._by_stream[command.stream]
        if stream_tickets:
            evidence[next(reversed(stream_tickets))].add(Reason.STREAM)
        if self._device_barriers:
            evidence[next(reversed(self._device_barriers))].add(Reason.BARRIER)
        if command.scope is Scope.DEVICE:
            for ticket in self._live:
                evidence[ticket].add(Reason.BARRIER)
        for ticket in explicit:
            evidence[ticket].add(Reason.EXPLICIT)
        for record in conflicts:
            evidence[record.prior_ticket].add(Reason.HAZARD)
        return tuple(Dependency(ticket, frozenset(reasons)) for ticket, reasons in sorted(evidence.items()))

    def submit(self, command: Command) -> Job:
        if not isinstance(command, Command):
            raise DeviceError("submit requires a Command")
        self.queues.stream(command.stream)
        explicit = tuple(self.queues.job(label).ticket for label in command.after)
        views = tuple(self.storage.view(label) for label in command.view_names)
        plan = build_plan(command, views)
        ticket = self._ticket + 1
        footprint = self._footprint(ticket, plan)
        conflicts = self.hazards.conflicts(footprint)
        dependencies = self._dependencies(command, conflicts, explicit)
        request = Request(ticket, command.label, command.stream, plan.engine, plan.ticks, dependencies, plan.scratch)
        self.queues.check_submit(request)
        lease = self.storage.arena.pin(view.allocation for view in views)
        accepted_conflicts = self.hazards.admit(footprint, conflicts=conflicts)
        job = self.queues.enqueue(request)
        self._live[ticket] = Ticket(plan, lease, footprint)
        self._admissions[ticket] = Admission(command, footprint, accepted_conflicts)
        self._by_stream[command.stream][ticket] = None
        if command.scope is Scope.DEVICE:
            self._device_barriers[ticket] = None
        self._ticket = ticket
        return job

    def start(self, job: Job) -> str | None:
        runtime = self._live[job.ticket]
        fault = runtime.plan.command.fault
        if fault and fault.phase is Phase.START:
            return fault.message
        try:
            runtime.inputs = tuple(self.storage.read(view, runtime.lease) for view in runtime.plan.inputs)
        except StorageError as exc:
            return str(exc)
        return None

    def finish(self, job: Job) -> str | None:
        runtime = self._live[job.ticket]
        plan = runtime.plan
        fault = plan.command.fault
        if fault and fault.phase is Phase.COMPUTE:
            return fault.message
        staged = ()
        try:
            if plan.output is not None:
                if runtime.inputs is None:
                    raise DeviceError("running kernel has no input snapshot")
                staged = (self.storage.stage(plan.output, compute(plan, runtime.inputs), runtime.lease),)
            if fault and fault.phase is Phase.COMMIT:
                return fault.message
            if staged:
                self.storage.commit(staged, runtime.lease)
        except (KernelError, StorageError, OverflowError) as exc:
            return str(exc)
        return None

    def settled(self, job: Job) -> None:
        runtime = self._live.pop(job.ticket)
        del self._by_stream[job.request.stream][job.ticket]
        self._device_barriers.pop(job.ticket, None)
        self.hazards.release(job.ticket)
        self.storage.arena.unpin(runtime.lease)

    def cancel(self, label: str) -> bool:
        return self.queues.cancel(label)

    def wait(self, label: str) -> Job:
        return self.queues.wait(label)

    def wait_group(
        self, labels: Iterable[str], *, any_terminal: bool = False, until: int | None = None
    ) -> tuple[Job, ...]:
        return self.queues.wait_group(labels, any_terminal=any_terminal, until=until)

    def step(self) -> bool:
        return self.queues.step()

    def advance(self, tick: int) -> None:
        self.queues.advance(tick)

    def drain(self) -> None:
        self.queues.drain()

    def output(self, name: str) -> tuple[Scalar, ...]:
        """Read currently committed bytes at the current device tick."""
        return self.storage.read_named(name)

    def dispatch_status(self, label: str | None = None) -> dict[str, object]:
        inspection = DispatchInspection(self.queues)
        if label is None:
            return inspection.report()
        return inspection.explain(self.queues.job(label)).to_dict()

    def retire(self, name: str) -> AllocationKey:
        return self.storage.retire(name)

    def inspect(self) -> dict[str, object]:
        return {
            "scheduler": self.queues.inspect(),
            "hazards": self.hazards.inspect(),
            "storage": self.storage.describe(),
        }

    def admissions(self) -> tuple[Admission, ...]:
        return tuple(self._admissions.values())

    def assert_idle(self) -> None:
        if self._live:
            raise DeviceError("device still has unsettled tickets")
        if self.storage.arena.inspect()["leases"]:
            raise DeviceError("idle device has an active allocation lease")
        if self.hazards.inspect()["live"]:
            raise DeviceError("idle device has an active hazard footprint")
        if any(job.state is JobState.RUNNING for job in self.queues.jobs()):
            raise DeviceError("idle device reports a running job")
        self.storage.check_consistency()
        resources = self.queues.resources.inspect()
        if resources["scratch_used"] or any(
            used for category in ("engines", "lanes") for used in resources[category].values()
        ):
            raise DeviceError("idle device retains a resource reservation")

"""Execute typed scenarios and expose the version-one device evidence document."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from tensorqueue.commands import Action, CommandError, Scenario
from tensorqueue.queues import SchedulerError, Stream
from tensorqueue.storage import DType, Layout, StorageError

from .device import DeviceError, Engine
from .kernels import KernelError, Scalar


@dataclass(frozen=True, slots=True)
class Observation:
    action: int
    name: str
    view: str
    tick: int
    values: tuple[Scalar, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "action": self.action,
            "name": self.name,
            "view": self.view,
            "tick": self.tick,
            "values": list(self.values),
        }


@dataclass(frozen=True, slots=True)
class ActionMark:
    index: int
    kind: str
    before: int
    after: int
    events_before: int
    events_after: int
    arena_before: int
    arena_after: int

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "kind": self.kind,
            "before": self.before,
            "after": self.after,
            "events_before": self.events_before,
            "events_after": self.events_after,
            "arena_before": self.arena_before,
            "arena_after": self.arena_after,
        }


@dataclass(frozen=True, slots=True)
class Outcome:
    clock: int
    outputs: Mapping[str, tuple[Scalar, ...]]
    observations: tuple[Observation, ...]
    marks: tuple[ActionMark, ...]
    jobs: tuple[dict[str, object], ...]
    events: tuple[dict[str, object], ...]
    arena_events: tuple[dict[str, object], ...]
    admissions: tuple[dict[str, object], ...]
    summary: dict[str, object]

    @property
    def failed(self) -> tuple[str, ...]:
        return tuple(row["label"] for row in self.jobs if row["state"] in {"failed", "blocked"})

    def to_dict(self) -> dict[str, object]:
        return {
            "version": 1,
            "clock": self.clock,
            "outputs": {name: list(values) for name, values in self.outputs.items()},
            "observations": [row.to_dict() for row in self.observations],
            "actions": [mark.to_dict() for mark in self.marks],
            "jobs": list(self.jobs),
            "events": list(self.events),
            "arena_events": list(self.arena_events),
            "admissions": list(self.admissions),
            "summary": self.summary,
        }


class Session:
    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.engine = Engine(
            arena_bytes=scenario.arena_bytes,
            scratch_bytes=scenario.scratch_bytes,
            lanes=scenario.lanes,
            engine_slots=scenario.engine_slots,
            streams=(Stream(row.name, row.lane, row.priority) for row in scenario.streams),
        )
        self._observations: dict[str, Observation] = {}
        self._marks: list[ActionMark] = []

    def apply(self, action: Action) -> None:
        engine = self.engine
        index = len(self._marks)
        before = engine.clock
        events_before = engine.queues.event_count
        arena_before = engine.storage.arena.event_count
        try:
            self._execute(index, action)
        except (CommandError, DeviceError, SchedulerError, StorageError, KernelError) as exc:
            raise DeviceError(f"action {index} ({action.kind}): {exc}") from exc
        self._marks.append(ActionMark(
            index, action.kind, before, engine.clock, events_before,
            engine.queues.event_count, arena_before, engine.storage.arena.event_count,
        ))

    def _execute(self, index: int, action: Action) -> None:
        engine = self.engine
        store = engine.storage
        fields = action.data
        match action.kind:
            case "tensor":
                store.define_tensor(fields["name"], fields["shape"], DType.parse(fields["dtype"]), fields.get("values"))
            case "allocation":
                initial = bytes(fields["initial"]) if "initial" in fields else None
                store.arena.allocate(fields["name"], fields["size"], initial)
            case "view":
                dtype = DType.parse(fields["dtype"])
                shape = fields["shape"]
                offset = fields.get("offset", 0)
                if "strides" in fields:
                    layout = Layout(shape, fields["strides"], offset, dtype)
                else:
                    layout = Layout.dense(shape, dtype, offset)
                store.add_view(fields["name"], fields["allocation"], layout)
            case "transpose":
                store.transpose(fields["name"], fields["parent"], fields["axes"])
            case "slice":
                store.slice_view(fields["name"], fields["parent"], fields["selectors"])
            case "broadcast":
                store.broadcast(fields["name"], fields["parent"], fields["shape"])
            case "reshape":
                store.reshape(fields["name"], fields["parent"], fields["shape"])
            case "remove_view":
                store.remove_view(fields["name"])
            case "retire":
                engine.retire(fields["name"])
            case "submit":
                engine.submit(fields["command"])
            case "cancel":
                engine.cancel(fields["label"])
            case "step":
                for _ in range(fields.get("count", 1)):
                    if not engine.step():
                        break
            case "advance":
                engine.advance(fields["tick"])
            case "wait":
                engine.wait(fields["label"])
            case "drain":
                engine.drain()
            case "observe":
                label = fields["name"]
                if label in self._observations:
                    raise DeviceError(f"duplicate observation {label!r}")
                view = fields["view"]
                self._observations[label] = Observation(index, label, view, engine.clock, engine.output(view))
            case _:
                raise DeviceError(f"unsupported action {action.kind!r}")

    def finish(self) -> Outcome:
        engine = self.engine
        self.apply(Action("drain", {}))
        engine.assert_idle()
        outputs = {label: engine.output(label) for label in self.scenario.outputs}
        return Outcome(
            engine.clock,
            outputs,
            tuple(self._observations.values()),
            tuple(self._marks),
            tuple(job.to_dict() for job in engine.queues.jobs()),
            tuple(event.to_dict() for event in engine.queues.events()),
            tuple(event.to_dict() for event in engine.storage.arena.events()),
            tuple(row.to_dict() for row in engine.admissions()),
            engine.inspect(),
        )


def run_scenario(scenario: Scenario) -> Outcome:
    session = Session(scenario)
    for action in scenario.actions:
        session.apply(action)
    return session.finish()

"""Versioned offline workloads with bounded input and strict validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Iterable, Mapping

from .model import Command, CommandError, command_from_dict, integer, name, names, number, object_fields


DEFAULT_ARENA_BYTES = 2**20
DEFAULT_SCRATCH_BYTES = 2**20
MAX_PROGRAM_BYTES = 16 * 2**20


def signed_integer(value: object, field: str) -> int:
    if type(value) is not int:
        raise CommandError(f"{field} must be an integer")
    return value


def ints(values: object, field: str, *, signed: bool = False) -> tuple[int, ...]:
    if not isinstance(values, (tuple, list)):
        raise CommandError(f"{field} must be an array")
    convert = signed_integer if signed else integer
    return tuple(convert(value, field) for value in values)


def scalars(values: object, field: str) -> tuple[int | float, ...]:
    if not isinstance(values, (tuple, list)):
        raise CommandError(f"{field} must be an array")
    return tuple(number(value, field) for value in values)


def selectors(values: object) -> tuple[int | slice, ...]:
    if not isinstance(values, (tuple, list)):
        raise CommandError("selectors must be an array")
    result = []
    for value in values:
        if value is None:
            result.append(slice(None))
            continue
        if type(value) is int:
            result.append(value)
            continue
        bounds = object_fields(
            value, required=set(), optional={"start", "stop", "step"}, label="slice"
        )
        result.append(slice(*(
            signed_integer(bounds[key], f"slice {key}") if key in bounds else None
            for key in ("start", "stop", "step")
        )))
    return tuple(result)


def selector_json(selector: int | slice) -> object:
    if type(selector) is int:
        return selector
    return {
        key: getattr(selector, key)
        for key in ("start", "stop", "step")
        if getattr(selector, key) is not None
    }


@dataclass(frozen=True, slots=True)
class Action:
    kind: str
    data: Mapping[str, object]

    def to_dict(self) -> dict[str, object]:
        result = {"action": self.kind}
        for key, value in self.data.items():
            if isinstance(value, Command):
                value = value.to_dict()
            elif key == "selectors":
                value = [selector_json(selector) for selector in value]
            elif isinstance(value, tuple):
                value = list(value)
            result[key] = value
        return result


@dataclass(frozen=True, slots=True)
class StreamSpec:
    name: str
    lane: str
    priority: int

    def to_dict(self) -> dict[str, str | int]:
        return {"name": self.name, "lane": self.lane, "priority": self.priority}


@dataclass(frozen=True, slots=True)
class Scenario:
    arena_bytes: int
    scratch_bytes: int
    engine_slots: Mapping[str, int]
    lanes: Mapping[str, int]
    streams: tuple[StreamSpec, ...]
    actions: tuple[Action, ...]
    outputs: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "version": 1,
            "arena_bytes": self.arena_bytes,
            "scratch_bytes": self.scratch_bytes,
            "engine_slots": dict(self.engine_slots),
            "lanes": dict(self.lanes),
            "streams": [stream.to_dict() for stream in self.streams],
            "actions": [action.to_dict() for action in self.actions],
            "outputs": list(self.outputs),
        }


# Fields are validated in the parser so the device can treat a Scenario as typed input.
ACTION_SCHEMA = MappingProxyType({
    "tensor": ({"name", "shape", "dtype"}, {"values"}),
    "allocation": ({"name", "size"}, {"initial"}),
    "view": ({"name", "allocation", "shape", "dtype"}, {"strides", "offset"}),
    "transpose": ({"name", "parent", "axes"}, set()),
    "slice": ({"name", "parent", "selectors"}, set()),
    "broadcast": ({"name", "parent", "shape"}, set()),
    "reshape": ({"name", "parent", "shape"}, set()),
    "remove_view": ({"name"}, set()),
    "retire": ({"name"}, set()),
    "submit": ({"command"}, set()),
    "cancel": ({"label"}, set()),
    "step": (set(), {"count"}),
    "advance": ({"tick"}, set()),
    "wait": ({"label"}, set()),
    "drain": (set(), set()),
    "observe": ({"name", "view"}, set()),
})


def action_from_dict(source: object) -> Action:
    if not isinstance(source, dict):
        raise CommandError("action must be an object")
    kind = name(source.get("action"), "action")
    if kind not in ACTION_SCHEMA:
        raise CommandError(f"unknown action {kind!r}")
    required, optional = ACTION_SCHEMA[kind]
    values = object_fields(
        source, required=required | {"action"}, optional=optional, label=kind
    )
    data = {}
    for key, value in values.items():
        if key == "action":
            continue
        if key == "command":
            data[key] = command_from_dict(value)
        elif key in {"shape", "axes", "strides", "initial"}:
            data[key] = ints(value, key, signed=key == "strides")
            if key == "initial" and any(item > 255 for item in data[key]):
                raise CommandError("initial byte exceeds 255")
        elif key == "selectors":
            data[key] = selectors(value)
        elif key == "values":
            data[key] = scalars(value, key)
        elif key in {"size", "offset", "tick", "count"}:
            data[key] = integer(value, key, minimum=1 if key == "count" else 0)
        else:
            data[key] = name(value, key)
    return Action(kind, MappingProxyType(data))


def capacities(source: object, field: str) -> Mapping[str, int]:
    if not isinstance(source, dict) or not source:
        raise CommandError(f"{field} must be a nonempty object")
    return MappingProxyType({
        name(key, field): integer(value, field, minimum=1) for key, value in source.items()
    })


def stream_from_dict(value: object, lanes: Mapping[str, int]) -> StreamSpec:
    fields = object_fields(
        value, required={"name", "lane"}, optional={"priority"}, label="stream"
    )
    stream = StreamSpec(
        name(fields["name"], "stream name"),
        name(fields["lane"], "stream lane"),
        signed_integer(fields.get("priority", 0), "stream priority"),
    )
    if stream.lane not in lanes:
        raise CommandError(f"unknown lane {stream.lane!r}")
    return stream


def array(value: object, field: str) -> Iterable[object]:
    if not isinstance(value, (list, tuple)):
        raise CommandError(f"{field} must be an array")
    return value


def scenario_from_dict(value: object) -> Scenario:
    fields = object_fields(
        value,
        required={"version", "actions"},
        optional={"arena_bytes", "scratch_bytes", "engine_slots", "lanes", "streams", "outputs"},
        label="scenario",
    )
    if integer(fields["version"], "version", minimum=1) != 1:
        raise CommandError("unsupported scenario version")
    arena = integer(fields.get("arena_bytes", DEFAULT_ARENA_BYTES), "arena_bytes")
    scratch = integer(fields.get("scratch_bytes", DEFAULT_SCRATCH_BYTES), "scratch_bytes")
    resources = capacities(fields.get("engine_slots", {"compute": 1, "copy": 1}), "engine_slots")
    if set(resources) != {"compute", "copy"}:
        raise CommandError("engine_slots must provide compute and copy")
    lanes = capacities(fields.get("lanes", {"device": 2}), "lanes")
    streams_raw = fields.get("streams")
    if streams_raw is None:
        streams_raw = [{"name": "main", "lane": next(iter(lanes))}]
    streams = tuple(stream_from_dict(row, lanes) for row in array(streams_raw, "streams"))
    if not streams or len({stream.name for stream in streams}) != len(streams):
        raise CommandError("streams must have distinct names")
    actions = []
    for index, row in enumerate(array(fields["actions"], "actions")):
        try:
            actions.append(action_from_dict(row))
        except CommandError as exc:
            raise CommandError(f"action {index}: {exc}") from exc
    outputs = names(fields.get("outputs", []), "outputs")
    if len(set(outputs)) != len(outputs):
        raise CommandError("outputs contain duplicate views")
    return Scenario(arena, scratch, resources, lanes, streams, tuple(actions), outputs)


def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise CommandError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_scenario(path: str | Path) -> Scenario:
    try:
        with Path(path).open("rb") as handle:
            raw = handle.read(MAX_PROGRAM_BYTES + 1)
        if len(raw) > MAX_PROGRAM_BYTES:
            raise CommandError("scenario exceeds input size limit")
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise CommandError(f"cannot read scenario: {exc}") from exc
    return scenario_from_dict(value)

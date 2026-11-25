"""Commands accepted by the device runtime and their public argument contract."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from types import MappingProxyType
from typing import Mapping


class CommandError(ValueError):
    """Invalid command or scenario format."""


class Opcode(str, Enum):
    COPY = "copy"
    FILL = "fill"
    ADD = "add"
    MULTIPLY = "multiply"
    AXPY = "axpy"
    CLAMP = "clamp"
    REDUCE_SUM = "reduce_sum"
    MATMUL = "matmul"
    GATHER = "gather"
    SCATTER_ADD = "scatter_add"
    COMPARE_SELECT = "compare_select"
    SOFTMAX = "softmax"
    TRANSPOSE_COPY = "transpose_copy"
    CONVOLVE1D = "convolve1d"
    BARRIER = "barrier"


class Scope(str, Enum):
    STREAM = "stream"
    DEVICE = "device"


class Phase(str, Enum):
    START = "start"
    COMPUTE = "compute"
    COMMIT = "commit"


@dataclass(frozen=True, slots=True)
class Fault:
    phase: Phase
    message: str

    def __post_init__(self) -> None:
        if not isinstance(self.phase, Phase):
            raise CommandError("fault phase is invalid")
        if not isinstance(self.message, str) or not self.message:
            raise CommandError("fault message is empty")


@dataclass(frozen=True, slots=True)
class Signature:
    inputs: int
    output: bool
    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()


SIGNATURES = MappingProxyType({
    Opcode.COPY: Signature(1, True),
    Opcode.FILL: Signature(0, True, ("value",)),
    Opcode.ADD: Signature(2, True),
    Opcode.MULTIPLY: Signature(2, True),
    Opcode.AXPY: Signature(2, True, ("alpha",)),
    Opcode.CLAMP: Signature(1, True, ("lower", "upper")),
    Opcode.REDUCE_SUM: Signature(1, True, optional=("axis",)),
    Opcode.MATMUL: Signature(2, True),
    Opcode.GATHER: Signature(2, True),
    Opcode.SCATTER_ADD: Signature(3, True),
    Opcode.COMPARE_SELECT: Signature(3, True),
    Opcode.SOFTMAX: Signature(1, True, optional=("axis",)),
    Opcode.TRANSPOSE_COPY: Signature(1, True, ("first", "second")),
    Opcode.CONVOLVE1D: Signature(2, True, optional=("stride", "padding", "dilation")),
    Opcode.BARRIER: Signature(0, False, optional=("scope",)),
})


def name(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise CommandError(f"{field} must be a nonempty, trimmed string")
    return value


def names(values: object, field: str) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple)):
        raise CommandError(f"{field} must be an array")
    return tuple(name(value, field) for value in values)


def integer(value: object, field: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise CommandError(f"{field} must be an integer >= {minimum}")
    return value


def number(value: object, field: str) -> int | float:
    if type(value) not in (int, float):
        raise CommandError(f"{field} must be a number")
    if type(value) is float and not isfinite(value):
        raise CommandError(f"{field} must be finite")
    return value


def object_fields(
    data: object, *, required: set[str], optional: set[str], label: str
) -> dict[str, object]:
    if not isinstance(data, dict) or any(not isinstance(key, str) for key in data):
        raise CommandError(f"{label} must be an object with string keys")
    missing = required - data.keys()
    unknown = data.keys() - (required | optional)
    if missing:
        raise CommandError(f"{label} lacks {', '.join(sorted(missing))}")
    if unknown:
        raise CommandError(f"{label} has unknown fields {', '.join(sorted(unknown))}")
    return data


@dataclass(frozen=True, slots=True)
class Command:
    label: str
    opcode: Opcode
    stream: str
    inputs: tuple[str, ...] = ()
    output: str | None = None
    after: tuple[str, ...] = ()
    ticks: int | None = None
    attrs: Mapping[str, object] | None = None
    fault: Fault | None = None

    def __post_init__(self) -> None:
        name(self.label, "label")
        name(self.stream, "stream")
        if not isinstance(self.opcode, Opcode):
            raise CommandError("opcode is invalid")
        signature = SIGNATURES[self.opcode]
        args = names(self.inputs, "inputs")
        if len(args) != signature.inputs:
            raise CommandError(f"{self.opcode.value} requires {signature.inputs} inputs")
        if signature.output:
            name(self.output, "output")
        elif self.output is not None:
            raise CommandError("barrier cannot have an output")
        after = names(self.after, "after")
        if len(set(after)) != len(after) or self.label in after:
            raise CommandError("dependencies contain duplicate or self labels")
        if self.ticks is not None:
            integer(self.ticks, "ticks", minimum=1)
        if self.fault is not None and not isinstance(self.fault, Fault):
            raise CommandError("invalid fault")
        if self.attrs is not None and not isinstance(self.attrs, Mapping):
            raise CommandError("attrs must be a mapping")
        attrs = object_fields(
            {} if self.attrs is None else dict(self.attrs),
            required=set(signature.required),
            optional=set(signature.optional),
            label="attrs",
        )
        normalized = self._normalize_attrs(attrs)
        object.__setattr__(self, "inputs", args)
        object.__setattr__(self, "after", after)
        object.__setattr__(self, "attrs", MappingProxyType(normalized))

    def _normalize_attrs(self, attrs: dict[str, object]) -> dict[str, object]:
        if self.opcode is Opcode.BARRIER:
            try:
                scope = Scope(attrs.get("scope", Scope.STREAM))
            except (ValueError, TypeError) as exc:
                raise CommandError("unknown barrier scope") from exc
            return {"scope": scope.value}
        if self.opcode in {Opcode.REDUCE_SUM, Opcode.SOFTMAX}:
            if "axis" in attrs:
                integer(attrs["axis"], "axis")
            return attrs
        if self.opcode is Opcode.TRANSPOSE_COPY:
            return {key: integer(value, key) for key, value in attrs.items()}
        if self.opcode is Opcode.CONVOLVE1D:
            return {
                "stride": integer(attrs.get("stride", 1), "stride", minimum=1),
                "padding": integer(attrs.get("padding", 0), "padding"),
                "dilation": integer(attrs.get("dilation", 1), "dilation", minimum=1),
            }
        for key, value in attrs.items():
            number(value, key)
        if self.opcode is Opcode.CLAMP and attrs["lower"] > attrs["upper"]:
            raise CommandError("clamp lower bound exceeds upper bound")
        return attrs

    @property
    def scope(self) -> Scope | None:
        if self.opcode is Opcode.BARRIER:
            return Scope(self.attrs["scope"])
        return None

    @property
    def view_names(self) -> tuple[str, ...]:
        if self.output is None:
            return self.inputs
        return (*self.inputs, self.output)

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "label": self.label,
            "opcode": self.opcode.value,
            "stream": self.stream,
        }
        if self.inputs:
            result["inputs"] = list(self.inputs)
        if self.output is not None:
            result["output"] = self.output
        if self.after:
            result["after"] = list(self.after)
        if self.ticks is not None:
            result["ticks"] = self.ticks
        if self.attrs:
            result["attrs"] = dict(self.attrs)
        if self.fault:
            result["fault"] = {"phase": self.fault.phase.value, "message": self.fault.message}
        return result


def command_from_dict(value: object) -> Command:
    fields = object_fields(
        value,
        required={"label", "opcode", "stream"},
        optional={"inputs", "output", "after", "ticks", "attrs", "fault"},
        label="command",
    )
    try:
        opcode = Opcode(fields["opcode"])
    except (ValueError, TypeError) as exc:
        raise CommandError(f"unknown opcode {fields['opcode']!r}") from exc
    fault = None
    if "fault" in fields:
        raw = object_fields(
            fields["fault"], required={"phase", "message"}, optional=set(), label="fault"
        )
        try:
            phase = Phase(raw["phase"])
        except (ValueError, TypeError) as exc:
            raise CommandError("unknown fault phase") from exc
        fault = Fault(phase, raw["message"])
    return Command(
        fields["label"], opcode, fields["stream"],
        fields.get("inputs", ()), fields.get("output"), fields.get("after", ()),
        fields.get("ticks"), fields.get("attrs"), fault,
    )

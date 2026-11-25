"""Scalar interpreter independent of the CPU kernel implementation."""

from __future__ import annotations

from itertools import repeat
from math import exp, isfinite, prod

from tensorqueue.commands import Command, Opcode

from .memory import Descriptor, ReferenceFault, Scalar, coordinates


class Arrays:
    def __init__(self, inputs, values):
        self.shapes = tuple(descriptor.shape for descriptor in inputs)
        self.data = tuple(dict(zip(coordinates(shape), vector, strict=True)) for shape, vector in zip(self.shapes, values))

    def broadcast(self, slot, index):
        shape = self.shapes[slot]
        start = len(index) - len(shape)
        local = tuple(index[start + axis] if extent > 1 else 0 for axis, extent in enumerate(shape))
        return self.data[slot][local]

    def axis0(self, slot, value):
        width = self.shapes[slot][0]
        if type(value) is not int or value < -width or value >= width:
            raise ReferenceFault(f"invalid index value {value}")
        return value % width

    def at(self, slot, *index):
        return self.data[slot][index]


def element(command, arrays, index):
    left = arrays.broadcast(0, index)
    match command.opcode:
        case Opcode.CLAMP:
            lower = command.attrs["lower"]
            upper = command.attrs["upper"]
            if left < lower:
                return lower
            if left > upper:
                return upper
            return left
        case Opcode.ADD:
            return left + arrays.broadcast(1, index)
        case Opcode.MULTIPLY:
            return left * arrays.broadcast(1, index)
        case Opcode.AXPY:
            return command.attrs["alpha"] * left + arrays.broadcast(1, index)
        case Opcode.COMPARE_SELECT:
            return arrays.broadcast(1 if left else 2, index)
        case _:
            raise ReferenceFault("invalid scalar arithmetic operation")


def accumulate(values):
    result = 0
    for value in values:
        result += value
    return result


def reduction(command, arrays, target):
    axis = command.attrs.get("axis")
    if axis is None:
        yield accumulate(arrays.data[0].values())
        return
    buckets = {index: 0 for index in coordinates(target.shape)}
    for index, value in arrays.data[0].items():
        reduced = index[:axis] + index[axis + 1:]
        buckets[reduced] += value
    yield from buckets.values()


def matrix(arrays, target):
    rows, columns = target.shape
    inner = arrays.shapes[0][1]
    for row in range(rows):
        for col in range(columns):
            yield accumulate(arrays.at(0, row, index) * arrays.at(1, index, col) for index in range(inner))


def gather(arrays):
    tail = arrays.shapes[0][1:]
    for raw in arrays.data[1].values():
        index = arrays.axis0(0, raw)
        for suffix in coordinates(tail):
            yield arrays.at(0, index, *suffix)


def scatter(arrays):
    result = dict(arrays.data[0])
    tail = arrays.shapes[0][1:]
    for prefix, raw in arrays.data[1].items():
        row = arrays.axis0(0, raw)
        for suffix in coordinates(tail):
            result[(row, *suffix)] += arrays.at(2, *prefix, *suffix)
    return result.values()


def softmax(command, arrays, target):
    rank = len(target.shape)
    axis = command.attrs.get("axis", rank - 1)
    slices = {}
    for index, value in arrays.data[0].items():
        group = index[:axis] + index[axis + 1:]
        slices.setdefault(group, []).append(value)
    normalized = {}
    for group, values in slices.items():
        peak = max(values)
        parts = [exp(value - peak) for value in values]
        denominator = accumulate(parts)
        normalized[group] = tuple(part / denominator for part in parts)
    for index in coordinates(target.shape):
        group = index[:axis] + index[axis + 1:]
        yield normalized[group][index[axis]]


def interchange(command, arrays, target):
    first, second = command.attrs["first"], command.attrs["second"]
    axes = list(range(len(target.shape)))
    axes[first], axes[second] = axes[second], axes[first]
    for index in coordinates(target.shape):
        yield arrays.at(0, *(index[axis] for axis in axes))


def convolution(command, arrays, target):
    length, channels = arrays.shapes[0]
    _, taps, _ = arrays.shapes[1]
    attrs = command.attrs
    for position, filter_index in coordinates(target.shape):
        pairs = []
        for tap in range(taps):
            frame = position * attrs["stride"] + tap * attrs["dilation"] - attrs["padding"]
            if 0 <= frame < length:
                pairs.extend(
                    arrays.at(0, frame, channel) * arrays.at(1, filter_index, tap, channel)
                    for channel in range(channels)
                )
        yield accumulate(pairs)


def convert_copy(target, values):
    if target.dtype.startswith(("u", "i")):
        for value in values:
            if int(value) != value:
                raise ReferenceFault("fractional cast")
            yield int(value)
    else:
        yield from values


def checked(values, target):
    for value in values:
        if target.dtype in {"f32", "f64"} and not isfinite(value):
            raise ReferenceFault("non-finite output")
        yield value


def evaluate(
    command: Command,
    inputs: tuple[Descriptor, ...],
    target: Descriptor,
    values: tuple[tuple[Scalar, ...], ...],
):
    opcode = command.opcode
    if opcode is Opcode.FILL:
        yield from checked(repeat(command.attrs["value"], prod(target.shape)), target)
        return
    if opcode is Opcode.COPY:
        yield from checked(convert_copy(target, values[0]), target)
        return
    arrays = Arrays(inputs, values)
    if opcode is Opcode.REDUCE_SUM:
        result = reduction(command, arrays, target)
    elif opcode is Opcode.MATMUL:
        result = matrix(arrays, target)
    elif opcode is Opcode.GATHER:
        result = gather(arrays)
    elif opcode is Opcode.SCATTER_ADD:
        result = scatter(arrays)
    elif opcode is Opcode.SOFTMAX:
        result = softmax(command, arrays, target)
    elif opcode is Opcode.TRANSPOSE_COPY:
        result = interchange(command, arrays, target)
    elif opcode is Opcode.CONVOLVE1D:
        result = convolution(command, arrays, target)
    else:
        result = (element(command, arrays, index) for index in coordinates(target.shape))
    yield from checked(result, target)

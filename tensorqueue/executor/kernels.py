"""Shape checking, logical work estimates, and numeric CPU device kernels."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import exp, prod
from typing import Iterable, Iterator

from tensorqueue.commands import Command, Opcode
from tensorqueue.storage import Layout, View


class KernelError(ValueError):
    pass


Scalar = int | float


@dataclass(frozen=True, slots=True)
class KernelPlan:
    command: Command
    inputs: tuple[View, ...]
    output: View | None
    engine: str | None
    ticks: int
    scratch: int


def _broadcast_shapes(*shapes: tuple[int, ...]) -> tuple[int, ...]:
    rank = max(map(len, shapes), default=0)
    axes = [1] * rank
    for shape in shapes:
        for axis, extent in enumerate(shape, start=rank - len(shape)):
            if axes[axis] == 1:
                axes[axis] = extent
            elif extent not in (1, axes[axis]):
                raise KernelError("input shapes cannot be broadcast")
    return tuple(axes)


def _same_dtype(inputs: Iterable[Layout], output: Layout) -> None:
    if any(layout.dtype is not output.dtype for layout in inputs):
        raise KernelError("input and output dtypes differ")


def _shape(output: Layout, expected: tuple[int, ...]) -> None:
    if output.shape != expected:
        raise KernelError(f"expected output shape {expected}, got {output.shape}")


def _axis(command: Command, rank: int) -> int | None:
    axis = command.attrs.get("axis")
    if axis is not None and not 0 <= axis < rank:
        raise KernelError("reduction axis is out of range")
    return axis


def _indices_layout(layout: Layout) -> None:
    if not layout.dtype.integral:
        raise KernelError("index tensor must be integral")


def _check_copy(source: Layout, output: Layout) -> int:
    _shape(output, source.shape)
    return output.elements


def _check_elementwise(command: Command, sources: tuple[Layout, ...], output: Layout) -> int:
    data = sources[1:] if command.opcode is Opcode.COMPARE_SELECT else sources
    _same_dtype(data, output)
    _shape(output, _broadcast_shapes(*(view.shape for view in sources)))
    return output.elements


def _check_reduce(command: Command, source: Layout, output: Layout) -> int:
    axis = _axis(command, source.rank)
    _same_dtype((source,), output)
    target = () if axis is None else source.shape[:axis] + source.shape[axis + 1:]
    _shape(output, target)
    return source.elements + output.elements


def _check_matmul(left: Layout, right: Layout, output: Layout) -> int:
    if left.rank != 2 or right.rank != 2 or left.shape[1] != right.shape[0]:
        raise KernelError("matmul requires compatible rank-two inputs")
    _same_dtype((left, right), output)
    _shape(output, (left.shape[0], right.shape[1]))
    return output.elements * max(1, left.shape[1])


def _check_gather(source: Layout, indices: Layout, output: Layout) -> int:
    if source.rank == 0:
        raise KernelError("gather requires an axis zero")
    _indices_layout(indices)
    _same_dtype((source,), output)
    _shape(output, indices.shape + source.shape[1:])
    return output.elements


def _check_scatter_add(
    base: Layout, indices: Layout, updates: Layout, output: Layout,
) -> int:
    if base.rank == 0:
        raise KernelError("scatter_add requires an axis zero")
    _indices_layout(indices)
    _same_dtype((base, updates), output)
    _shape(output, base.shape)
    if updates.shape != indices.shape + base.shape[1:]:
        raise KernelError("scatter_add update shape does not match indices and base")
    return output.elements + updates.elements


def _softmax_axis(command: Command, source: Layout) -> int:
    if not source.rank:
        raise KernelError("softmax requires a tensor axis")
    return command.attrs["axis"] if "axis" in command.attrs else source.rank - 1


def _check_softmax(command: Command, source: Layout, output: Layout) -> int:
    axis = _softmax_axis(command, source)
    if axis >= source.rank or source.dtype.integral:
        raise KernelError("softmax requires a valid axis and floating dtype")
    _same_dtype((source,), output)
    _shape(output, source.shape)
    return source.elements * 3


def _transpose_axes(command: Command, source: Layout) -> tuple[int, int]:
    first, second = command.attrs["first"], command.attrs["second"]
    if max(first, second) >= source.rank:
        raise KernelError("transpose-copy axis is out of range")
    return first, second


def _check_transpose_copy(command: Command, source: Layout, output: Layout) -> int:
    first, second = _transpose_axes(command, source)
    dimensions = list(source.shape)
    dimensions[first], dimensions[second] = dimensions[second], dimensions[first]
    _same_dtype((source,), output)
    _shape(output, tuple(dimensions))
    return output.elements


def _check_convolve(command: Command, source: Layout, weights: Layout, output: Layout) -> int:
    if source.rank != 2 or weights.rank != 3:
        raise KernelError("convolve1d expects [length, channels] and [filters, taps, channels]")
    length, channels = source.shape
    filters, taps, depth = weights.shape
    if channels != depth or taps < 1:
        raise KernelError("convolve1d channels or tap count are invalid")
    _same_dtype((source, weights), output)
    receptive = (taps - 1) * command.attrs["dilation"] + 1
    padded = length + command.attrs["padding"] * 2
    positions = max(0, (padded - receptive) // command.attrs["stride"] + 1)
    _shape(output, (positions, filters))
    return output.elements * max(1, taps * channels)


def _work(command: Command, sources: tuple[Layout, ...], output: Layout) -> int:
    opcode = command.opcode
    if opcode is Opcode.FILL:
        return output.elements
    if opcode is Opcode.COPY:
        return _check_copy(sources[0], output)
    if opcode in {
        Opcode.ADD, Opcode.MULTIPLY, Opcode.AXPY, Opcode.CLAMP, Opcode.COMPARE_SELECT,
    }:
        return _check_elementwise(command, sources, output)
    if opcode is Opcode.REDUCE_SUM:
        return _check_reduce(command, sources[0], output)
    if opcode is Opcode.MATMUL:
        return _check_matmul(*sources, output)
    if opcode is Opcode.GATHER:
        return _check_gather(*sources, output)
    if opcode is Opcode.SCATTER_ADD:
        return _check_scatter_add(*sources, output)
    if opcode is Opcode.SOFTMAX:
        return _check_softmax(command, sources[0], output)
    if opcode is Opcode.TRANSPOSE_COPY:
        return _check_transpose_copy(command, sources[0], output)
    if opcode is Opcode.CONVOLVE1D:
        return _check_convolve(command, *sources, output)
    raise KernelError(f"unsupported kernel {opcode.value}")


def build_plan(command: Command, views: tuple[View, ...]) -> KernelPlan:
    if command.opcode is Opcode.BARRIER:
        return KernelPlan(command, (), None, None, command.ticks or 1, 0)
    *reads, output = views
    if not output.layout.write_disjoint:
        raise KernelError(f"output {output.name!r} aliases its own elements")
    inputs = tuple(reads)
    work = _work(command, tuple(view.layout for view in inputs), output.layout)
    if command.opcode in (Opcode.COPY, Opcode.FILL, Opcode.TRANSPOSE_COPY):
        engine = "copy"
        ticks = max(1, (work * output.layout.dtype.size + 63) // 64)
    else:
        engine = "compute"
        ticks = max(1, (work + 15) // 16)
    scratch = sum(view.layout.nbytes for view in inputs) + output.layout.nbytes
    return KernelPlan(command, inputs, output, engine, command.ticks or ticks, scratch)


def _coordinates(shape: tuple[int, ...]) -> Iterator[tuple[int, ...]]:
    if 0 in shape:
        return
    yield from product(*(range(size) for size in shape))


def _flat(index: Iterable[int], shape: Iterable[int]) -> int:
    flat = 0
    for position, extent in zip(index, shape):
        flat = flat * extent + position
    return flat


def _at(values: tuple[Scalar, ...], shape: tuple[int, ...], index: tuple[int, ...]) -> Scalar:
    if not shape:
        return values[0]
    paddings = len(index) - len(shape)
    position = (0 if extent == 1 else index[paddings + i] for i, extent in enumerate(shape))
    return values[_flat(position, shape)]


def _convert_copy(values: tuple[Scalar, ...], output: Layout) -> Iterator[Scalar]:
    if output.dtype.integral:
        for value in values:
            if type(value) is float and not value.is_integer():
                raise KernelError("copy would truncate a fractional value")
            yield int(value)
    else:
        yield from values


def _elementwise(plan: KernelPlan, inputs: tuple[tuple[Scalar, ...], ...]) -> Iterator[Scalar]:
    shapes = [view.layout.shape for view in plan.inputs]
    command = plan.command
    for index in _coordinates(plan.output.layout.shape):
        args = tuple(_at(values, shape, index) for values, shape in zip(inputs, shapes))
        match command.opcode:
            case Opcode.ADD:
                yield args[0] + args[1]
            case Opcode.MULTIPLY:
                yield args[0] * args[1]
            case Opcode.AXPY:
                yield command.attrs["alpha"] * args[0] + args[1]
            case Opcode.CLAMP:
                yield min(command.attrs["upper"], max(command.attrs["lower"], args[0]))
            case Opcode.COMPARE_SELECT:
                yield args[1] if args[0] != 0 else args[2]


def _reduce(plan: KernelPlan, values: tuple[Scalar, ...]) -> Iterator[Scalar]:
    shape = plan.inputs[0].layout.shape
    axis = _axis(plan.command, len(shape))
    if axis is None:
        yield _sum_ordered(values)
        return
    for reduced in _coordinates(plan.output.layout.shape):
        yield _sum_ordered(
            values[_flat((*reduced[:axis], position, *reduced[axis:]), shape)]
            for position in range(shape[axis])
        )


def _sum_ordered(values: Iterable[Scalar]) -> Scalar:
    total = 0
    for value in values:
        total += value
    return total


def _matmul(
    plan: KernelPlan, left: tuple[Scalar, ...], right: tuple[Scalar, ...],
) -> Iterator[Scalar]:
    rows, shared = plan.inputs[0].layout.shape
    _, columns = plan.inputs[1].layout.shape
    for row in range(rows):
        for column in range(columns):
            yield _sum_ordered(
                left[row * shared + index] * right[index * columns + column]
                for index in range(shared)
            )


def _resolve_indices(values: tuple[Scalar, ...], extent: int) -> Iterator[int]:
    for value in values:
        if not -extent <= value < extent:
            raise KernelError(f"index {value} outside axis of length {extent}")
        yield value if value >= 0 else extent + value


def _gather(plan: KernelPlan, data: tuple[Scalar, ...], indices: tuple[Scalar, ...]) -> Iterator[Scalar]:
    extent, *tail = plan.inputs[0].layout.shape
    width = prod(tail)
    for index in _resolve_indices(indices, extent):
        yield from data[index * width:(index + 1) * width]


def _scatter_add(
    plan: KernelPlan,
    data: tuple[Scalar, ...],
    indices: tuple[Scalar, ...],
    updates: tuple[Scalar, ...],
) -> Iterator[Scalar]:
    extent, *tail = plan.inputs[0].layout.shape
    width = prod(tail)
    result = list(data)
    for row, index in enumerate(_resolve_indices(indices, extent)):
        for column in range(width):
            result[index * width + column] += updates[row * width + column]
    yield from result


def _softmax(plan: KernelPlan, values: tuple[Scalar, ...]) -> Iterator[Scalar]:
    source = plan.inputs[0].layout
    if not source.elements:
        return
    axis = _softmax_axis(plan.command, source)
    extent = source.shape[axis]
    inner = prod(source.shape[axis + 1:])
    outer = prod(source.shape[:axis])
    for block in range(outer):
        offset = block * extent * inner
        sums = []
        maxima = []
        for index in range(inner):
            column = values[offset + index:offset + extent * inner:inner]
            peak = max(column)
            maxima.append(peak)
            sums.append(_sum_ordered(exp(value - peak) for value in column))
        for coordinate in range(extent):
            for index, (peak, total) in enumerate(zip(maxima, sums)):
                value = values[offset + coordinate * inner + index]
                yield exp(value - peak) / total


def _transpose_copy(plan: KernelPlan, values: tuple[Scalar, ...]) -> Iterator[Scalar]:
    source = plan.inputs[0].layout
    first, second = _transpose_axes(plan.command, source)
    for index in _coordinates(plan.output.layout.shape):
        coords = list(index)
        coords[second], coords[first] = coords[first], coords[second]
        yield values[_flat(coords, source.shape)]


def _convolve(plan: KernelPlan, source: tuple[Scalar, ...], filters: tuple[Scalar, ...]) -> Iterator[Scalar]:
    length, channels = plan.inputs[0].layout.shape
    _, taps, _ = plan.inputs[1].layout.shape
    attrs = plan.command.attrs
    for pos, filter_index in _coordinates(plan.output.layout.shape):
        total = 0
        begin = pos * attrs["stride"] - attrs["padding"]
        for tap in range(taps):
            frame = begin + tap * attrs["dilation"]
            if 0 <= frame < length:
                source_offset = frame * channels
                filter_offset = (filter_index * taps + tap) * channels
                for channel in range(channels):
                    total += source[source_offset + channel] * filters[filter_offset + channel]
        yield total


def compute(plan: KernelPlan, inputs: tuple[tuple[Scalar, ...], ...]) -> Iterator[Scalar]:
    opcode = plan.command.opcode
    if opcode is Opcode.FILL:
        yield from (plan.command.attrs["value"] for _ in range(plan.output.layout.elements))
    elif opcode is Opcode.COPY:
        yield from _convert_copy(inputs[0], plan.output.layout)
    elif opcode is Opcode.REDUCE_SUM:
        yield from _reduce(plan, inputs[0])
    elif opcode is Opcode.MATMUL:
        yield from _matmul(plan, *inputs)
    elif opcode is Opcode.GATHER:
        yield from _gather(plan, *inputs)
    elif opcode is Opcode.SCATTER_ADD:
        yield from _scatter_add(plan, *inputs)
    elif opcode is Opcode.SOFTMAX:
        yield from _softmax(plan, inputs[0])
    elif opcode is Opcode.TRANSPOSE_COPY:
        yield from _transpose_copy(plan, inputs[0])
    elif opcode is Opcode.CONVOLVE1D:
        yield from _convolve(plan, *inputs)
    elif opcode is not Opcode.BARRIER:
        yield from _elementwise(plan, inputs)

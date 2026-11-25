"""Tensor layouts and the physical byte ranges they can address."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from itertools import product
from math import isfinite, prod
from struct import Struct
from typing import Iterable, Iterator


class StorageError(ValueError):
    """An invalid or unavailable tensor storage operation."""


MAX_EXTENT = 2**31 - 1


class DType(Enum):
    U8 = ("u8", "<B", 0, 255)
    I16 = ("i16", "<h", -(2**15), 2**15 - 1)
    I32 = ("i32", "<i", -(2**31), 2**31 - 1)
    F32 = ("f32", "<f", None, None)
    F64 = ("f64", "<d", None, None)

    def __init__(self, label: str, encoding: str, lo: int | None, hi: int | None):
        self.label = label
        self.codec = Struct(encoding)
        self.minimum = lo
        self.maximum = hi

    @classmethod
    def parse(cls, text: str) -> DType:
        for dtype in cls:
            if text == dtype.label:
                return dtype
        raise StorageError(f"unknown dtype {text!r}")

    @property
    def size(self) -> int:
        return self.codec.size

    @property
    def integral(self) -> bool:
        return self.minimum is not None

    def encode(self, value: int | float) -> bytes:
        if type(value) not in (int, float):
            raise StorageError(f"{self.label} requires a number")
        if self.integral:
            if type(value) is not int:
                raise StorageError(f"{self.label} requires an integer")
            if not self.minimum <= value <= self.maximum:
                raise StorageError(f"{value!r} is outside {self.label}")
        else:
            try:
                if not isfinite(value):
                    raise StorageError(f"non-finite {self.label} value")
            except OverflowError as exc:
                raise StorageError(f"{value!r} is outside {self.label}") from exc
        try:
            return self.codec.pack(value)
        except OverflowError as exc:
            raise StorageError(f"{value!r} is outside {self.label}") from exc

    def decode(self, backing: bytes | bytearray, offset: int) -> int | float:
        value = self.codec.unpack_from(backing, offset)[0]
        if not self.integral and not isfinite(value):
            raise StorageError(f"non-finite {self.label} value")
        return value


@dataclass(frozen=True, order=True, slots=True)
class ByteSpan:
    """A half-open interval in a single allocation."""

    start: int
    stop: int

    def __post_init__(self) -> None:
        if type(self.start) is not int or type(self.stop) is not int:
            raise StorageError("span bounds must be integers")
        if self.start < 0 or self.stop < self.start:
            raise StorageError("invalid byte span")

    @property
    def size(self) -> int:
        return self.stop - self.start

    def intersects(self, other: ByteSpan) -> bool:
        return (
            self.size > 0
            and other.size > 0
            and self.start < other.stop
            and other.start < self.stop
        )

    def intersection(self, other: ByteSpan) -> ByteSpan | None:
        if not self.intersects(other):
            return None
        return ByteSpan(max(self.start, other.start), min(self.stop, other.stop))

    def contains(self, other: ByteSpan) -> bool:
        return self.start <= other.start and other.stop <= self.stop


def dense_strides(shape: tuple[int, ...], itemsize: int) -> tuple[int, ...]:
    running = itemsize
    strides = []
    for extent in reversed(shape):
        strides.append(running)
        running *= max(1, extent)
    return tuple(reversed(strides))


@dataclass(frozen=True, slots=True)
class Layout:
    """A row-major logical tensor mapped to a byte allocation."""

    shape: tuple[int, ...]
    strides: tuple[int, ...]
    offset: int
    dtype: DType

    def __post_init__(self) -> None:
        if not isinstance(self.dtype, DType):
            raise StorageError("dtype must be a DType")
        if not isinstance(self.shape, tuple) or not isinstance(self.strides, tuple):
            raise StorageError("shape and strides must be tuples")
        if len(self.shape) != len(self.strides):
            raise StorageError("shape and stride ranks differ")
        if len(self.shape) > 8:
            raise StorageError("layout rank exceeds eight")
        if any(type(extent) is not int or not 0 <= extent <= MAX_EXTENT for extent in self.shape):
            raise StorageError(f"shape extents must be integers between 0 and {MAX_EXTENT}")
        if any(type(stride) is not int for stride in self.strides):
            raise StorageError("strides must be integers")
        if type(self.offset) is not int or self.offset < 0:
            raise StorageError("offset must be a nonnegative integer")
        if self.offset % self.dtype.size:
            raise StorageError("offset is not aligned to dtype")
        if any(stride % self.dtype.size for stride in self.strides):
            raise StorageError("stride is not aligned to dtype")

    @classmethod
    def dense(cls, shape: Iterable[int], dtype: DType, offset: int = 0) -> Layout:
        dims = tuple(shape)
        if any(type(extent) is not int or extent < 0 for extent in dims):
            raise StorageError("shape extents must be nonnegative integers")
        return cls(dims, dense_strides(dims, dtype.size), offset, dtype)

    @property
    def rank(self) -> int:
        return len(self.shape)

    @property
    def elements(self) -> int:
        return prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.elements * self.dtype.size

    @property
    def span(self) -> ByteSpan:
        if not self.elements:
            return ByteSpan(self.offset, self.offset)
        low = self.offset
        high = self.offset
        for size, stride in zip(self.shape, self.strides):
            delta = (size - 1) * stride
            low += min(0, delta)
            high += max(0, delta)
        return ByteSpan(low, high + self.dtype.size)

    @property
    def dense_forward(self) -> bool:
        return all(
            extent <= 1 or actual == expected
            for extent, actual, expected in zip(
                self.shape, self.strides, dense_strides(self.shape, self.dtype.size)
            )
        )

    @property
    def write_disjoint(self) -> bool:
        if not self.elements:
            return True
        axes = sorted(
            (abs(stride), extent)
            for extent, stride in zip(self.shape, self.strides)
            if extent > 1
        )
        extent_bytes = self.dtype.size
        for stride, extent in axes:
            if stride < extent_bytes:
                return False
            extent_bytes += stride * (extent - 1)
        return True

    def validate_backing(self, size: int) -> None:
        if self.span.stop > size:
            raise StorageError("layout extends beyond allocation")
        if self.elements > max(1, size) * 64:
            raise StorageError("logical view expands beyond storage limit")

    def address(self, coordinate: Iterable[int]) -> int:
        index = tuple(coordinate)
        if len(index) != self.rank:
            raise StorageError("coordinate rank differs from layout")
        if any(
            type(pos) is not int or pos < 0 or pos >= extent
            for pos, extent in zip(index, self.shape)
        ):
            raise StorageError("coordinate outside layout")
        return self.offset + sum(pos * stride for pos, stride in zip(index, self.strides))

    def addresses(self) -> Iterator[int]:
        if not self.elements:
            return
        if self.dense_forward:
            yield from range(self.offset, self.offset + self.nbytes, self.dtype.size)
            return
        for index in product(*(range(extent) for extent in self.shape)):
            yield self.offset + sum(pos * stride for pos, stride in zip(index, self.strides))

    def transpose(self, axes: Iterable[int]) -> Layout:
        order = tuple(axes)
        if any(type(axis) is not int for axis in order) or sorted(order) != list(range(self.rank)):
            raise StorageError("transpose axes must be a permutation")
        return Layout(
            tuple(self.shape[axis] for axis in order),
            tuple(self.strides[axis] for axis in order),
            self.offset,
            self.dtype,
        )

    def sliced(self, selectors: Iterable[int | slice]) -> Layout:
        keys = tuple(selectors)
        if len(keys) > self.rank:
            raise StorageError("too many slice selectors")
        keys += (slice(None),) * (self.rank - len(keys))
        offset = self.offset
        shape = []
        strides = []
        for extent, stride, key in zip(self.shape, self.strides, keys):
            if type(key) is int:
                index = key if key >= 0 else key + extent
                if not 0 <= index < extent:
                    raise StorageError("slice index out of range")
                offset += index * stride
                continue
            if not isinstance(key, slice):
                raise StorageError("invalid slice selector")
            try:
                start, stop, step = key.indices(extent)
            except (TypeError, ValueError) as exc:
                raise StorageError("invalid slice bounds") from exc
            length = len(range(start, stop, step))
            if length:
                offset += start * stride
            shape.append(length)
            strides.append(stride * step)
        if 0 in shape:
            offset = self.offset
        return Layout(tuple(shape), tuple(strides), offset, self.dtype)

    def broadcast_to(self, target: Iterable[int]) -> Layout:
        shape = tuple(target)
        if len(shape) < self.rank:
            raise StorageError("cannot broadcast to lower rank")
        pad = len(shape) - self.rank
        extents = (1,) * pad + self.shape
        sources = (0,) * pad + self.strides
        strides = []
        for extent, requested, stride in zip(extents, shape, sources):
            if extent == requested:
                strides.append(stride)
            elif extent == 1:
                strides.append(0)
            else:
                raise StorageError("broadcast extents are incompatible")
        return Layout(shape, tuple(strides), self.offset, self.dtype)

    def reshape(self, shape: Iterable[int]) -> Layout:
        dims = tuple(shape)
        result = Layout.dense(dims, self.dtype, self.offset)
        if result.elements != self.elements:
            raise StorageError("reshape changes element count")
        if self.elements > 1 and not self.dense_forward:
            raise StorageError("reshape requires a dense forward layout")
        return result

    def describe(self) -> dict[str, object]:
        return {
            "shape": list(self.shape),
            "strides": list(self.strides),
            "offset": self.offset,
            "dtype": self.dtype.label,
        }

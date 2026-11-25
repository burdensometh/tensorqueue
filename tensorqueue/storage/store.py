"""Named views and staged, generation-checked byte writes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .arena import AllocationKey, Arena, Lease
from .layout import ByteSpan, DType, Layout, StorageError


@dataclass(frozen=True, slots=True)
class View:
    name: str
    allocation: AllocationKey
    layout: Layout

    @property
    def span(self) -> ByteSpan:
        return self.layout.span


@dataclass(frozen=True, slots=True)
class ByteWrite:
    span: ByteSpan
    data: bytes

    def __post_init__(self) -> None:
        if len(self.data) != self.span.size:
            raise StorageError("byte write size differs from span")


@dataclass(frozen=True, slots=True)
class WriteSet:
    allocation: AllocationKey
    writes: tuple[ByteWrite, ...]

    @property
    def nbytes(self) -> int:
        return sum(write.span.size for write in self.writes)


class TensorStore:
    def __init__(self, capacity: int):
        self.arena = Arena(capacity)
        self._views: dict[str, View] = {}

    @staticmethod
    def _validate_name(name: str) -> None:
        if not isinstance(name, str) or not name:
            raise StorageError("view name must be a nonempty string")

    def _check_name_available(self, name: str) -> None:
        self._validate_name(name)
        if name in self._views:
            raise StorageError(f"view {name!r} already exists")

    def define_tensor(
        self,
        name: str,
        shape: Iterable[int],
        dtype: DType,
        values: Iterable[int | float] | None = None,
    ) -> View:
        self._check_name_available(name)
        layout = Layout.dense(shape, dtype)
        if layout.nbytes > self.arena.capacity - self.arena.used:
            raise StorageError(f"tensor {name!r} exceeds arena capacity")
        initial = None
        if values is not None:
            initial = b"".join(self._encoded(layout, values))
        item = self.arena.allocate(name, layout.nbytes, initial)
        view = View(name, item.key, layout)
        self._views[name] = view
        return view

    def add_view(self, name: str, allocation: str, layout: Layout) -> View:
        self._check_name_available(name)
        key = self.arena.key(allocation)
        item = self.arena.get(key)
        layout.validate_backing(item.size)
        view = View(name, key, layout)
        self._views[name] = view
        return view

    def derive(self, name: str, parent: str, layout: Layout) -> View:
        original = self.view(parent)
        current = self.arena.get(original.allocation)
        self._check_name_available(name)
        layout.validate_backing(current.size)
        child = View(name, original.allocation, layout)
        self._views[name] = child
        return child

    def transpose(self, name: str, parent: str, axes: Iterable[int]) -> View:
        return self.derive(name, parent, self.view(parent).layout.transpose(axes))

    def slice_view(self, name: str, parent: str, selectors: Iterable[int | slice]) -> View:
        return self.derive(name, parent, self.view(parent).layout.sliced(selectors))

    def broadcast(self, name: str, parent: str, shape: Iterable[int]) -> View:
        return self.derive(name, parent, self.view(parent).layout.broadcast_to(shape))

    def reshape(self, name: str, parent: str, shape: Iterable[int]) -> View:
        return self.derive(name, parent, self.view(parent).layout.reshape(shape))

    def view(self, name: str) -> View:
        try:
            view = self._views[name]
        except KeyError as exc:
            raise StorageError(f"unknown view {name!r}") from exc
        self.arena.get(view.allocation)
        return view

    def remove_view(self, name: str) -> View:
        try:
            return self._views.pop(name)
        except KeyError as exc:
            raise StorageError(f"unknown view {name!r}") from exc

    def retire(self, name: str) -> AllocationKey:
        key = self.arena.retire(name)
        self._views = {
            label: view for label, view in self._views.items() if view.allocation != key
        }
        return key

    def capture(self, labels: Iterable[str]) -> tuple[tuple[View, ...], Lease]:
        views = tuple(self.view(label) for label in labels)
        return views, self.arena.pin(view.allocation for view in views)

    def read(self, view: View, lease: Lease | None = None) -> tuple[int | float, ...]:
        backing = self.arena.get(view.allocation, lease)
        view.layout.validate_backing(backing.size)
        return tuple(view.layout.dtype.decode(backing.bytes, offset) for offset in view.layout.addresses())

    def read_named(self, name: str) -> tuple[int | float, ...]:
        return self.read(self.view(name))

    @staticmethod
    def _encoded(layout: Layout, values: Iterable[int | float]) -> Iterable[bytes]:
        source = iter(values)
        for _ in range(layout.elements):
            try:
                value = next(source)
            except StopIteration as exc:
                raise StorageError("not enough values for tensor") from exc
            yield layout.dtype.encode(value)
        try:
            next(source)
        except StopIteration:
            return
        raise StorageError("too many values for tensor")

    def stage(
        self, view: View, values: Iterable[int | float], lease: Lease | None = None
    ) -> WriteSet:
        backing = self.arena.get(view.allocation, lease)
        layout = view.layout
        layout.validate_backing(backing.size)
        if not layout.write_disjoint:
            raise StorageError(f"view {view.name!r} does not support disjoint writes")
        encoded = self._encoded(layout, values)
        if not layout.elements:
            tuple(encoded)
            return WriteSet(view.allocation, ())
        if layout.dense_forward:
            return WriteSet(view.allocation, (ByteWrite(layout.span, b"".join(encoded)),))
        size = layout.dtype.size
        writes = tuple(
            ByteWrite(ByteSpan(offset, offset + size), value)
            for offset, value in zip(layout.addresses(), encoded, strict=True)
        )
        return WriteSet(view.allocation, writes)

    def commit(self, write_sets: Iterable[WriteSet], lease: Lease | None = None) -> None:
        targets = []
        for write_set in write_sets:
            item = self.arena.get(write_set.allocation, lease)
            for write in write_set.writes:
                item.check_span(write.span)
                targets.append((item, write))
        for item, write in targets:
            item.bytes[write.span.start:write.span.stop] = write.data

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._views))

    def check_consistency(self) -> None:
        self.arena.check_consistency()
        for name, view in self._views.items():
            if view.name != name:
                raise StorageError(f"view name differs from its binding {name!r}")
            backing = self.arena.get(view.allocation)
            view.layout.validate_backing(backing.size)

    def describe(self, *, include_values: bool = False) -> dict[str, object]:
        result = {}
        for label in self.names():
            view = self.view(label)
            row = {
                "allocation": view.allocation.name,
                "generation": view.allocation.generation,
                **view.layout.describe(),
            }
            if include_values:
                row["values"] = list(self.read(view))
            result[label] = row
        return {"arena": self.arena.inspect(), "views": result}

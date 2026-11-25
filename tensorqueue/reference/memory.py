"""Byte-level memory model used by the sequential verifier."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import isfinite, prod
from struct import pack, unpack_from

from tensorqueue.commands import Action


class ReferenceFault(ValueError):
    """Reference evaluation was unable to perform a declared action."""


FORMATS = {"u8": ("<B", 1), "i16": ("<h", 2), "i32": ("<i", 4), "f32": ("<f", 4), "f64": ("<d", 8)}
Scalar = int | float


def coordinates(shape):
    if 0 in shape:
        return iter(())
    return product(*(range(length) for length in shape))


def strides(shape, size):
    return tuple(size * prod(max(1, length) for length in shape[axis + 1:]) for axis in range(len(shape)))


@dataclass(frozen=True, slots=True)
class Descriptor:
    label: str
    key: tuple[str, int]
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    offset: int
    dtype: str

    @property
    def cell(self):
        return FORMATS[self.dtype][1]

    @property
    def nbytes(self):
        return prod(self.shape) * self.cell

    def addresses(self):
        for index in coordinates(self.shape):
            yield self.offset + sum(left * right for left, right in zip(index, self.stride))

    def interval(self):
        if not self.nbytes:
            return self.offset, self.offset
        extents = tuple((extent - 1) * delta for extent, delta in zip(self.shape, self.stride))
        return (
            self.offset + sum(delta for delta in extents if delta < 0),
            self.offset + self.cell + sum(delta for delta in extents if delta > 0),
        )

    def describe(self, mode):
        start, stop = self.interval()
        return {
            "view": self.label,
            "allocation": self.key[0],
            "generation": self.key[1],
            "start": start,
            "stop": stop,
            "mode": mode,
        }


class Memory:
    """Keeps retired bytes only while a reference ticket still holds them."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.generation = {}
        self.current = {}
        self.data = {}
        self.views = {}
        self.holders = {}
        self.tickets = {}
        self.events = []
        self.used = 0
        self.peak = 0
        self.next_lease = 1

    def find(self, label):
        if label not in self.views:
            raise ReferenceFault(f"unknown view {label!r}")
        return self.views[label]

    def _event(self, kind, key, lease_id=None):
        self.events.append({
            "action": kind, "allocation": key[0], "generation": key[1],
            "bytes": len(self.data[key]), "lease_id": lease_id,
        })

    def _allocate(self, name, initial):
        if name in self.current:
            raise ReferenceFault(f"duplicate allocation {name!r}")
        if len(initial) + self.used > self.capacity:
            raise ReferenceFault("reference arena exhausted")
        generation = self.generation.get(name, 0) + 1
        self.generation[name] = generation
        key = (name, generation)
        self.current[name] = key
        self.data[key] = bytearray(initial)
        self.holders[key] = set()
        self.used += len(initial)
        self.peak = max(self.peak, self.used)
        self._event("allocate", key)
        return key

    def _release(self, key):
        self._event("release", key)
        self.used -= len(self.data.pop(key))
        del self.holders[key]

    def _define(self, descriptor):
        if descriptor.label in self.views:
            raise ReferenceFault(f"duplicate view {descriptor.label!r}")
        lower, upper = descriptor.interval()
        if lower < 0 or upper > len(self.data[descriptor.key]):
            raise ReferenceFault("descriptor exceeds allocation")
        self.views[descriptor.label] = descriptor

    def _tensor(self, fields):
        name = fields["name"]
        shape = tuple(fields["shape"])
        dtype = fields["dtype"]
        fmt, itemsize = FORMATS[dtype]
        if "values" in fields:
            contents = b"".join(pack(fmt, item) for item in fields["values"])
        else:
            contents = bytes(prod(shape) * itemsize)
        key = self._allocate(name, contents)
        self._define(Descriptor(name, key, shape, strides(shape, itemsize), 0, dtype))

    def _view(self, fields):
        shape = tuple(fields["shape"])
        dtype = fields["dtype"]
        self._define(Descriptor(
            fields["name"],
            self.current[fields["allocation"]],
            shape,
            tuple(fields.get("strides", strides(shape, FORMATS[dtype][1]))),
            fields.get("offset", 0),
            dtype,
        ))

    @staticmethod
    def _slice(parent, selectors):
        shape = []
        stride = []
        offset = parent.offset
        for axis, (length, delta) in enumerate(zip(parent.shape, parent.stride)):
            selector = selectors[axis] if axis < len(selectors) else slice(None)
            if isinstance(selector, int):
                position = selector % length
                offset += position * delta
                continue
            selected = range(length)[selector]
            if selected:
                offset += selected.start * delta
            shape.append(len(selected))
            stride.append(delta * selected.step)
        if 0 in shape:
            offset = parent.offset
        return tuple(shape), tuple(stride), offset

    @staticmethod
    def _broadcast(parent, shape):
        padding = len(shape) - len(parent.shape)
        aligned = (1,) * padding + parent.shape
        delta = (0,) * padding + parent.stride
        result = tuple(step if size == extent else 0 for size, extent, step in zip(aligned, shape, delta))
        return tuple(shape), result, parent.offset

    def _derived(self, kind, fields):
        parent = self.find(fields["parent"])
        offset = parent.offset
        if kind == "slice":
            shape, stride, offset = self._slice(parent, fields["selectors"])
        elif kind == "transpose":
            axes = fields["axes"]
            shape = tuple(parent.shape[axis] for axis in axes)
            stride = tuple(parent.stride[axis] for axis in axes)
        elif kind == "broadcast":
            shape, stride, offset = self._broadcast(parent, fields["shape"])
        else:
            shape = tuple(fields["shape"])
            stride = strides(shape, parent.cell)
        self._define(Descriptor(fields["name"], parent.key, shape, stride, offset, parent.dtype))

    def _retire(self, name):
        key = self.current.pop(name)
        self.views = {label: view for label, view in self.views.items() if view.key != key}
        self._event("retire", key)
        if not self.holders[key]:
            self._release(key)

    def apply(self, action: Action) -> None:
        data = action.data
        if action.kind == "tensor":
            self._tensor(data)
        elif action.kind == "allocation":
            contents = bytes(data["initial"]) if "initial" in data else bytes(data["size"])
            self._allocate(data["name"], contents)
        elif action.kind == "view":
            self._view(data)
        elif action.kind in {"slice", "transpose", "broadcast", "reshape"}:
            self._derived(action.kind, data)
        elif action.kind == "remove_view":
            del self.views[data["name"]]
        elif action.kind == "retire":
            self._retire(data["name"])

    def read(self, descriptor: Descriptor) -> tuple[Scalar, ...]:
        backing = self.data[descriptor.key]
        fmt = FORMATS[descriptor.dtype][0]
        values = tuple(unpack_from(fmt, backing, address)[0] for address in descriptor.addresses())
        if descriptor.dtype in {"f32", "f64"} and any(not isfinite(value) for value in values):
            raise ReferenceFault("non-finite input")
        return values

    def write(self, target: Descriptor, values) -> None:
        fmt = FORMATS[target.dtype][0]
        effects = [(address, pack(fmt, value)) for address, value in zip(target.addresses(), values, strict=True)]
        backing = self.data[target.key]
        for address, encoded in effects:
            backing[address:address + target.cell] = encoded

    def hold(self, ticket, descriptors):
        lease = self.next_lease
        self.next_lease += 1
        keys = sorted({descriptor.key for descriptor in descriptors})
        self.tickets[ticket] = lease, keys
        for key in keys:
            self.holders[key].add(lease)
            self._event("pin", key, lease)

    def unhold(self, ticket):
        lease, keys = self.tickets.pop(ticket)
        for key in keys:
            self.holders[key].remove(lease)
            self._event("unpin", key, lease)
            if key != self.current.get(key[0]) and not self.holders[key]:
                self._release(key)

    def arena_summary(self):
        return {
            "capacity": self.capacity,
            "used": self.used,
            "peak": self.peak,
            "leases": len(self.tickets),
            "live": [
                {
                    "name": key[0],
                    "generation": key[1],
                    "size": len(data),
                    "life": "live" if key == self.current.get(key[0]) else "retiring",
                    "holders": sorted(self.holders[key]),
                }
                for key, data in sorted(self.data.items())
            ],
        }

    def view_summary(self):
        return {
            name: {
                "allocation": view.key[0], "generation": view.key[1],
                "shape": list(view.shape), "strides": list(view.stride),
                "offset": view.offset, "dtype": view.dtype,
            }
            for name, view in sorted(self.views.items())
        }

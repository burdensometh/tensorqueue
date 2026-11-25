"""Version-one dense tensor bundles for moving host data between runs."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from struct import Struct
import tempfile
from typing import BinaryIO, Iterable

from .layout import DType, Layout, StorageError
from .store import TensorStore


MAGIC = b"TQBNDL1\0"
HEADER = Struct("<8sIQ")
MAX_HEADER = 1 << 20
MAX_PAYLOAD = 1 << 29


@dataclass(frozen=True, slots=True)
class TensorRecord:
    name: str
    layout: Layout
    offset: int
    size: int
    digest: str

    def metadata(self):
        return {
            "name": self.name,
            "dtype": self.layout.dtype.label,
            "shape": list(self.layout.shape),
            "offset": self.offset,
            "length": self.size,
            "sha256": self.digest,
        }


@dataclass(frozen=True, slots=True)
class Bundle:
    records: tuple[TensorRecord, ...]
    payload: bytes

    def values(self, name: str) -> tuple[int | float, ...]:
        for entry in self.records:
            if entry.name == name:
                dtype = entry.layout.dtype
                return tuple(
                    dtype.decode(self.payload, address)
                    for address in range(entry.offset, entry.offset + entry.size, dtype.size)
                )
        raise StorageError(f"unknown bundled tensor {name!r}")

    def install(self, store: TensorStore, prefix: str = "") -> tuple[str, ...]:
        if not isinstance(prefix, str):
            raise StorageError("bundle prefix must be a string")
        existing_views = set(store.names())
        existing_backings = {
            item["name"] for item in store.arena.inspect()["live"] if item["life"] == "live"
        }
        names = tuple(f"{prefix}{item.name}" for item in self.records)
        if any(not name or "@" in name for name in names):
            raise StorageError("bundle installation name is empty or contains @")
        if (existing_views | existing_backings).intersection(names):
            raise StorageError("bundle installation collides with a live name")
        if sum(item.size for item in self.records) > store.arena.capacity - store.arena.used:
            raise StorageError("bundle exceeds remaining arena capacity")
        payloads = tuple(self.values(item.name) for item in self.records)
        for name, item, values in zip(names, self.records, payloads, strict=True):
            store.define_tensor(name, item.layout.shape, item.layout.dtype, values)
        return names


def collect(store: TensorStore, labels: Iterable[str]) -> Bundle:
    entries = []
    payload = bytearray()
    names = set()
    for label in labels:
        if label in names:
            raise StorageError(f"duplicate bundled name {label!r}")
        names.add(label)
        view = store.view(label)
        layout = Layout.dense(view.layout.shape, view.layout.dtype)
        if layout.nbytes + len(payload) > MAX_PAYLOAD:
            raise StorageError("bundle payload exceeds limit")
        values = store.read(view)
        raw = b"".join(layout.dtype.encode(value) for value in values)
        entries.append(TensorRecord(label, layout, len(payload), len(raw), sha256(raw).hexdigest()))
        payload.extend(raw)
    return Bundle(tuple(entries), bytes(payload))


def _read_exact(handle: BinaryIO, size: int, label: str) -> bytes:
    data = handle.read(size)
    if len(data) != size:
        raise StorageError(f"incomplete bundle {label}")
    return data


def _metadata_entries(data, payload_size):
    if not isinstance(data, list):
        raise StorageError("bundle header must contain a list of tensors")
    entries = []
    names = set()
    offset = 0
    fields = {"name", "dtype", "shape", "offset", "length", "sha256"}
    for index, row in enumerate(data):
        if not isinstance(row, dict) or row.keys() != fields:
            raise StorageError(f"invalid bundle tensor metadata at index {index}")
        name = row["name"]
        if not isinstance(name, str) or not name or name in names:
            raise StorageError("bundle tensor names must be unique nonempty strings")
        names.add(name)
        if not isinstance(row["shape"], list):
            raise StorageError(f"invalid bundle shape for {name!r}")
        layout = Layout.dense(row["shape"], DType.parse(row["dtype"]))
        length = row["length"]
        if type(length) is not int or length != layout.nbytes:
            raise StorageError(f"invalid bundle length for {name!r}")
        if type(row["offset"]) is not int or row["offset"] != offset:
            raise StorageError(f"invalid bundle offset for {name!r}")
        if offset + length > payload_size:
            raise StorageError(f"tensor {name!r} extends beyond bundle payload")
        digest = row["sha256"]
        if not isinstance(digest, str) or len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise StorageError(f"invalid bundle digest for {name!r}")
        entries.append(TensorRecord(name, layout, offset, length, digest))
        offset += length
    if offset != payload_size:
        raise StorageError("unassigned bytes in bundle payload")
    return tuple(entries)


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise StorageError(f"duplicate bundle metadata field {key!r}")
        result[key] = value
    return result


def _verify(bundle: Bundle) -> None:
    for item in bundle.records:
        start = item.offset
        stop = start + item.size
        raw = memoryview(bundle.payload)[start:stop]
        if sha256(raw).hexdigest() != item.digest:
            raise StorageError(f"bundle digest mismatch for {item.name!r}")
        dtype = item.layout.dtype
        if not dtype.integral:
            for offset in range(start, stop, dtype.size):
                dtype.decode(bundle.payload, offset)


def read_bundle(path: str | Path) -> Bundle:
    try:
        with Path(path).open("rb") as handle:
            magic, length, payload_size = HEADER.unpack(_read_exact(handle, HEADER.size, "prefix"))
            if magic != MAGIC:
                raise StorageError("unsupported tensor bundle format")
            if length > MAX_HEADER or payload_size > MAX_PAYLOAD:
                raise StorageError("tensor bundle exceeds size limit")
            header = _read_exact(handle, length, "metadata")
            entries = _metadata_entries(
                json.loads(header.decode("utf-8"), object_pairs_hook=_unique_fields), payload_size
            )
            payload = _read_exact(handle, payload_size, "payload")
            if handle.read(1):
                raise StorageError("trailing bytes after bundle payload")
    except (UnicodeError, json.JSONDecodeError, OSError, RecursionError) as exc:
        raise StorageError(f"cannot read bundle: {exc}") from exc
    bundle = Bundle(entries, payload)
    _verify(bundle)
    return bundle


def write_bundle(path: str | Path, bundle: Bundle) -> None:
    target = Path(path)
    metadata = [item.metadata() for item in bundle.records]
    header = json.dumps(metadata, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    if len(header) > MAX_HEADER or len(bundle.payload) > MAX_PAYLOAD:
        raise StorageError("tensor bundle exceeds size limit")
    _metadata_entries(metadata, len(bundle.payload))
    _verify(bundle)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=target.parent, delete=False) as handle:
            temp = Path(handle.name)
            handle.write(HEADER.pack(MAGIC, len(header), len(bundle.payload)))
            handle.write(header)
            handle.write(bundle.payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, target)
    except OSError as exc:
        raise StorageError(f"cannot write bundle: {exc}") from exc
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)

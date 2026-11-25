"""Read and write interoperable TensorQueue evidence documents."""

from __future__ import annotations

import json
from math import isfinite
import os
from pathlib import Path
import tempfile
from typing import Mapping


class EvidenceError(ValueError):
    pass


MAX_EVIDENCE_BYTES = 128 * 2**20
TERMINAL = {"succeeded", "failed", "blocked", "cancelled"}
QUEUE_KINDS = {"submit", "start", "terminal"}
ARENA_KINDS = {"allocate", "pin", "unpin", "retire", "release"}
REASONS = {"stream", "explicit", "hazard", "barrier"}
RELATIONS = {"read-after-write", "write-after-read", "write-after-write"}


def _object(value, path, keys=None):
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise EvidenceError(f"{path} must be an object")
    if keys is not None and set(value) != set(keys):
        missing = sorted(set(keys) - set(value))
        extra = sorted(set(value) - set(keys))
        raise EvidenceError(f"{path} has missing fields {missing} and extra fields {extra}")
    return value


def _array(value, path):
    if not isinstance(value, (list, tuple)):
        raise EvidenceError(f"{path} must be an array")
    return value


def _uint(value, path, minimum=0):
    if type(value) is not int or value < minimum:
        raise EvidenceError(f"{path} must be an integer >= {minimum}")
    return value


def _maybe_uint(value, path):
    return None if value is None else _uint(value, path)


def _name(value, path):
    if not isinstance(value, str) or not value:
        raise EvidenceError(f"{path} must be a nonempty string")
    return value


def _maybe_name(value, path):
    return None if value is None else _name(value, path)


def _choice(value, allowed, path):
    value = _name(value, path)
    if value not in allowed:
        raise EvidenceError(f"{path} contains unknown value {value!r}")
    return value


def _numeric_vector(value, path):
    for index, item in enumerate(_array(value, path)):
        if type(item) is int:
            continue
        if type(item) is not float or not isfinite(item):
            raise EvidenceError(f"{path}[{index}] must be a finite number")


def _dependencies(value, path):
    tickets = []
    for index, item in enumerate(_array(value, path)):
        here = f"{path}[{index}]"
        row = _object(item, here, {"ticket", "reasons"})
        tickets.append(_uint(row["ticket"], f"{here}.ticket", 1))
        reasons = [_choice(reason, REASONS, f"{here}.reason") for reason in _array(row["reasons"], f"{here}.reasons")]
        if not reasons or reasons != sorted(set(reasons)):
            raise EvidenceError(f"{here}.reasons must be nonempty, unique and sorted")
    if tickets != sorted(set(tickets)):
        raise EvidenceError(f"{path} tickets must be unique and sorted")
    return tickets


def _job(value, path):
    fields = {
        "ticket", "label", "stream", "engine", "ticks", "scratch", "dependencies",
        "submitted", "started", "ended", "state", "error",
    }
    row = _object(value, path, fields)
    ticket = _uint(row["ticket"], f"{path}.ticket", 1)
    _name(row["label"], f"{path}.label")
    _name(row["stream"], f"{path}.stream")
    _maybe_name(row["engine"], f"{path}.engine")
    _uint(row["ticks"], f"{path}.ticks", 1)
    _uint(row["scratch"], f"{path}.scratch")
    if any(prior >= ticket for prior in _dependencies(row["dependencies"], f"{path}.dependencies")):
        raise EvidenceError(f"{path} includes a dependency on a non-prior ticket")
    _uint(row["submitted"], f"{path}.submitted")
    _maybe_uint(row["started"], f"{path}.started")
    _uint(row["ended"], f"{path}.ended")
    _choice(row["state"], TERMINAL, f"{path}.state")
    _maybe_name(row["error"], f"{path}.error")
    return row


def _queue(value, path):
    row = _object(value, path, {"serial", "tick", "kind", "ticket", "label", "detail"})
    _uint(row["serial"], f"{path}.serial", 1)
    _uint(row["tick"], f"{path}.tick")
    kind = _choice(row["kind"], QUEUE_KINDS, f"{path}.kind")
    _uint(row["ticket"], f"{path}.ticket", 1)
    _name(row["label"], f"{path}.label")
    child = f"{path}.detail"
    if kind == "terminal":
        detail = _object(row["detail"], child, {"state", "error"})
        _choice(detail["state"], TERMINAL, f"{child}.state")
        _maybe_name(detail["error"], f"{child}.error")
    else:
        extra = {"dependencies"} if kind == "submit" else {"lane", "due"}
        detail = _object(row["detail"], child, {"stream", "engine", "scratch"} | extra)
        _name(detail["stream"], f"{child}.stream")
        _maybe_name(detail["engine"], f"{child}.engine")
        _uint(detail["scratch"], f"{child}.scratch")
        if kind == "submit":
            _dependencies(detail["dependencies"], f"{child}.dependencies")
        else:
            _name(detail["lane"], f"{child}.lane")
            _uint(detail["due"], f"{child}.due")
    return row


def _arena(value, path):
    row = _object(value, path, {"action", "allocation", "generation", "bytes", "lease_id"})
    action = _choice(row["action"], ARENA_KINDS, f"{path}.action")
    _name(row["allocation"], f"{path}.allocation")
    _uint(row["generation"], f"{path}.generation", 1)
    _uint(row["bytes"], f"{path}.bytes")
    if action in {"pin", "unpin"}:
        _uint(row["lease_id"], f"{path}.lease_id", 1)
    elif row["lease_id"] is not None:
        raise EvidenceError(f"{path}.lease_id only applies to pin and unpin")


def _byte_interval(row, path):
    _name(row["allocation"], f"{path}.allocation")
    _uint(row["generation"], f"{path}.generation", 1)
    start = _uint(row["start"], f"{path}.start")
    _uint(row["stop"], f"{path}.stop", start)


def _admission(value, path):
    row = _object(value, path, {"ticket", "command", "accesses", "conflicts"})
    ticket = _uint(row["ticket"], f"{path}.ticket", 1)
    _object(row["command"], f"{path}.command")
    backing = {"allocation", "generation", "start", "stop"}
    for index, item in enumerate(_array(row["accesses"], f"{path}.accesses")):
        here = f"{path}.accesses[{index}]"
        access = _object(item, here, backing | {"view", "mode"})
        _byte_interval(access, here)
        _name(access["view"], f"{here}.view")
        _choice(access["mode"], {"read", "write"}, f"{here}.mode")
    for index, item in enumerate(_array(row["conflicts"], f"{path}.conflicts")):
        here = f"{path}.conflicts[{index}]"
        conflict = _object(item, here, backing | {
            "prior_ticket", "current_ticket", "relation", "prior_view", "current_view",
        })
        _byte_interval(conflict, here)
        prior = _uint(conflict["prior_ticket"], f"{here}.prior_ticket", 1)
        current = _uint(conflict["current_ticket"], f"{here}.current_ticket", 1)
        if current != ticket or prior >= ticket or conflict["start"] == conflict["stop"]:
            raise EvidenceError(f"{here} has an invalid conflict interval or ticket")
        _choice(conflict["relation"], RELATIONS, f"{here}.relation")
        _name(conflict["prior_view"], f"{here}.prior_view")
        _name(conflict["current_view"], f"{here}.current_view")
    return row


def _mark(value, path):
    fields = {"index", "kind", "before", "after", "events_before", "events_after", "arena_before", "arena_after"}
    row = _object(value, path, fields)
    _name(row["kind"], f"{path}.kind")
    for field in fields - {"kind"}:
        _uint(row[field], f"{path}.{field}")
    for before, after in (
        ("before", "after"), ("events_before", "events_after"), ("arena_before", "arena_after"),
    ):
        if row[after] < row[before]:
            raise EvidenceError(f"{path}.{after} goes backwards")
    return row


def _observation(value, path):
    row = _object(value, path, {"action", "name", "view", "tick", "values"})
    _uint(row["action"], f"{path}.action")
    _uint(row["tick"], f"{path}.tick")
    _name(row["name"], f"{path}.name")
    _name(row["view"], f"{path}.view")
    _numeric_vector(row["values"], f"{path}.values")


def validate_evidence(value):
    keys = {"version", "clock", "outputs", "observations", "actions", "jobs", "events", "arena_events", "admissions", "summary"}
    result = _object(value, "$", keys)
    if _uint(result["version"], "$.version", 1) != 1:
        raise EvidenceError("unsupported evidence version")
    _uint(result["clock"], "$.clock")
    for name, values in _object(result["outputs"], "$.outputs").items():
        _name(name, "$.outputs key")
        _numeric_vector(values, f"$.outputs.{name}")
    validators = {
        "observations": _observation, "actions": _mark, "jobs": _job,
        "events": _queue, "arena_events": _arena, "admissions": _admission,
    }
    for key, validate in validators.items():
        for index, row in enumerate(_array(result[key], f"$.{key}")):
            validate(row, f"$.{key}[{index}]")
    _object(result["summary"], "$.summary", {"scheduler", "storage", "hazards"})
    return result


def _unique(pairs):
    values = {}
    for key, value in pairs:
        if key in values:
            raise EvidenceError(f"duplicate evidence key {key!r}")
        values[key] = value
    return values


def _bad_constant(value):
    raise EvidenceError(f"invalid JSON constant {value!r}")


def read_evidence(path: str | Path):
    try:
        with Path(path).open("rb") as handle:
            data = handle.read(MAX_EVIDENCE_BYTES + 1)
        if len(data) > MAX_EVIDENCE_BYTES:
            raise EvidenceError("evidence exceeds input size limit")
        value = json.loads(
            data.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_bad_constant
        )
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise EvidenceError(f"cannot read evidence: {exc}") from exc
    return validate_evidence(value)


def write_evidence(path: str | Path, value: Mapping[str, object]) -> None:
    target = Path(path)
    validate_evidence(value)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=target.parent,
            prefix=f".{target.name}.", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, allow_nan=False, sort_keys=True, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            if handle.tell() > MAX_EVIDENCE_BYTES:
                raise EvidenceError("encoded evidence exceeds size limit")
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except (OSError, TypeError, ValueError) as exc:
        raise EvidenceError(f"cannot write evidence: {exc}") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

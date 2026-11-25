"""Controlled model-kernel workloads and their independent result checks."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from random import Random
from typing import Iterable

from tensorqueue.commands import Scenario, scenario_from_dict


@dataclass(frozen=True, slots=True)
class Workload:
    scenario: Scenario
    expected: dict[str, tuple[int, ...]]
    labels: tuple[str, ...]

    def check(self, outputs):
        issues = {}
        for name, expected in self.expected.items():
            observed = outputs.get(name)
            if observed is None or tuple(observed) != expected:
                issues[name] = {"expected": list(expected), "observed": observed}
        for name in outputs.keys() - self.expected.keys():
            issues[name] = {"expected": None, "observed": outputs[name]}
        return issues


def _tensor(name, shape, values=None, dtype="i32"):
    action = {"action": "tensor", "name": name, "shape": list(shape), "dtype": dtype}
    if values is not None:
        action["values"] = list(values)
    return action


def _command(label, opcode, stream, inputs=(), output=None, attrs=None, ticks=None):
    command = {"label": label, "opcode": opcode, "stream": stream}
    if inputs:
        command["inputs"] = list(inputs)
    if output is not None:
        command["output"] = output
    if attrs is not None:
        command["attrs"] = attrs
    if ticks is not None:
        command["ticks"] = ticks
    return {"action": "submit", "command": command}


def _dimensions(*values):
    if any(type(size) is not int or not 1 <= size <= 128 for size in values):
        raise ValueError("workload dimensions must be integers between 1 and 128")


def _matrix(rng, rows, columns):
    return [[rng.randint(-4, 4) for _ in range(columns)] for _ in range(rows)]


def _flatten(rows):
    return tuple(chain.from_iterable(rows))


def _scores(queries, keys):
    return tuple(sum(left * right for left, right in zip(query, key)) for query in queries for key in keys)


def pair_scores(*, tokens=4, width=4, seed=0):
    """Score two batches using a shared weight matrix and an overlapping output view."""
    _dimensions(tokens, width)
    rng = Random(seed)
    queries0 = _matrix(rng, tokens, width)
    queries1 = _matrix(rng, tokens, width)
    keys = _matrix(rng, tokens, width)
    shape = (tokens, width)
    square = (tokens, tokens)
    actions = [
        _tensor("q0.host", shape, _flatten(queries0)),
        _tensor("q1.host", shape, _flatten(queries1)),
        _tensor("weights", shape, _flatten(keys)),
        _tensor("q0", shape),
        _tensor("q1", shape),
        _tensor("score0", square),
        _tensor("score1", square),
        _tensor("score_sum", (tokens,)),
        _tensor("score_readback", square),
        {"action": "transpose", "name": "weights.t", "parent": "weights", "axes": [1, 0]},
        _command("upload-0", "copy", "transfer", ("q0.host",), "q0", ticks=2),
        _command("upload-1", "copy", "transfer", ("q1.host",), "q1", ticks=2),
        _command("score-0", "matmul", "inference-a", ("q0", "weights.t"), "score0"),
        _command("score-1", "matmul", "inference-b", ("q1", "weights.t"), "score1"),
        {"action": "slice", "name": "score0.reverse", "parent": "score0", "selectors": [None, {"step": -1}]},
        _command("reduce-0", "reduce_sum", "inference-a", ("score0.reverse",), "score_sum", {"axis": 1}),
        _command("publish-fence", "barrier", "transfer", attrs={"scope": "device"}),
        _command("readback-1", "copy", "transfer", ("score1",), "score_readback"),
        {"action": "observe", "name": "not-yet-complete", "view": "score_readback"},
        {"action": "step"},
        {"action": "retire", "name": "q0.host"},
        {"action": "retire", "name": "q1.host"},
    ]
    expected0 = _scores(queries0, keys)
    expected1 = _scores(queries1, keys)
    expected = {
        "score0": expected0,
        "score_sum": tuple(sum(expected0[row:row + tokens]) for row in range(0, len(expected0), tokens)),
        "score_readback": expected1,
    }
    lanes = {"transfer-lane": 1, "compute-lane": 2}
    streams = [
        {"name": "transfer", "lane": "transfer-lane"},
        {"name": "inference-a", "lane": "compute-lane"},
        {"name": "inference-b", "lane": "compute-lane"},
    ]
    scenario = scenario_from_dict({
        "version": 1, "lanes": lanes, "streams": streams,
        "engine_slots": {"compute": 2, "copy": 1},
        "arena_bytes": 4 * (5 * tokens * width + 3 * tokens**2 + tokens),
        "scratch_bytes": 4 * (4 * tokens * width + 2 * tokens**2 + tokens),
        "actions": actions, "outputs": list(expected),
    })
    return Workload(scenario, expected, tuple(
        action["command"]["label"] for action in actions if action["action"] == "submit"
    ))


def fan_in(*, reads=64, width=32, overlap_every=8):
    """Schedule overlapping and disjoint read footprints on the same allocation."""
    if type(reads) is not int or not 1 <= reads <= 8192:
        raise ValueError("reads must be between 1 and 8192")
    _dimensions(width, overlap_every)
    total = (reads + 1) * width
    actions = [_tensor("weights", (total,))]
    focus = {"action": "view", "name": "focus", "allocation": "weights", "shape": [width], "dtype": "i32"}
    actions.append(focus)
    streams = [{"name": "update", "lane": "device", "priority": 1}]
    expected = {"focus": (7,) * width}
    for index in range(reads):
        name = f"read-{index}"
        alias = f"region-{index}"
        target = f"dest-{index}"
        offset = 0 if index % overlap_every == 0 else (index + 1) * width * 4
        streams.append({"name": name, "lane": "device"})
        actions.extend((
            _tensor(target, (width,)),
            {"action": "view", "name": alias, "allocation": "weights", "shape": [width], "dtype": "i32", "offset": offset},
            _command(name, "copy", name, (alias,), target, ticks=1),
        ))
        expected[target] = (0,) * width
    actions.append(_command("update-focus", "fill", "update", output="focus", attrs={"value": 7}))
    scenario = scenario_from_dict({
        "version": 1, "lanes": {"device": 8}, "streams": streams,
        "engine_slots": {"compute": 1, "copy": 8},
        "arena_bytes": 4 * (total + reads * width),
        "scratch_bytes": width * 4 * 16,
        "actions": actions, "outputs": list(expected),
    })
    return Workload(scenario, expected, tuple(f"read-{index}" for index in range(reads)) + ("update-focus",))


def _bucket(groups, key):
    current = groups.get(key)
    if current is None:
        current = {"jobs": 0, "started": 0, "failed": 0, "ended": 0, "dispatch_wait": 0, "device_ticks": 0}
        groups[key] = current
    return current


def summarize_workload(jobs: Iterable[dict], admissions: Iterable[dict]):
    """Attribute direct execution time, queue time and conflict fan-out by operator."""
    rows = tuple(jobs)
    ops = {}
    streams = {}
    statuses = {}
    conflict_by_kind = {}
    max_prerequisites = 0
    max_conflicts = 0
    for job, admission in zip(rows, admissions, strict=True):
        if job["ticket"] != admission["ticket"]:
            raise ValueError("job and admission records have different tickets")
        opcode = admission["command"]["opcode"]
        state = job["state"]
        statuses[state] = statuses.get(state, 0) + 1
        max_prerequisites = max(max_prerequisites, len(job["dependencies"]))
        conflicts = admission["conflicts"]
        max_conflicts = max(max_conflicts, len(conflicts))
        for conflict in conflicts:
            kind = conflict["relation"]
            conflict_by_kind[kind] = conflict_by_kind.get(kind, 0) + 1
        for group in (_bucket(ops, opcode), _bucket(streams, job["stream"])):
            group["jobs"] += 1
            group["failed"] += int(state in {"failed", "blocked"})
            if job["ended"] is not None:
                group["ended"] += 1
            if job["started"] is not None:
                group["started"] += 1
                group["dispatch_wait"] += job["started"] - job["submitted"]
                if job["ended"] is not None:
                    group["device_ticks"] += job["ended"] - job["started"]
    return {
        "jobs": len(rows),
        "states": dict(sorted(statuses.items())),
        "operators": dict(sorted(ops.items())),
        "streams": dict(sorted(streams.items())),
        "conflicts": dict(sorted(conflict_by_kind.items())),
        "max_prerequisites": max_prerequisites,
        "max_conflicts": max_conflicts,
    }

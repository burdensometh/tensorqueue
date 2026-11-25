"""Compare version-one device evidence with the independent interpreter."""

from __future__ import annotations

from dataclasses import dataclass
from math import copysign
from typing import Iterable, Mapping

from tensorqueue.commands import Scenario

from .memory import ReferenceFault
from .oracle import Oracle


class AuditError(ValueError):
    """The evidence could not be compared with the workload."""


@dataclass(frozen=True, slots=True)
class Difference:
    path: str
    expected: object
    observed: object

    def to_dict(self):
        return {"path": self.path, "expected": self.expected, "observed": self.observed}


@dataclass(frozen=True, slots=True)
class AuditReport:
    differences: tuple[Difference, ...]
    jobs: int
    queue_events: int
    allocator_events: int

    @property
    def ok(self):
        return not self.differences

    def to_dict(self):
        return {
            "ok": self.ok,
            "jobs": self.jobs,
            "queue_events": self.queue_events,
            "allocator_events": self.allocator_events,
            "differences": [row.to_dict() for row in self.differences],
        }


def describe_paths(expected, observed, path="$") -> Iterable[Difference]:
    if isinstance(expected, dict) and isinstance(observed, dict):
        for key in sorted(expected.keys() | observed.keys()):
            child = f"{path}.{key}"
            if key not in observed:
                yield Difference(child, expected[key], "<missing>")
            elif key not in expected:
                yield Difference(child, "<missing>", observed[key])
            else:
                yield from describe_paths(expected[key], observed[key], child)
    elif isinstance(expected, (list, tuple)) and isinstance(observed, (list, tuple)):
        if len(expected) != len(observed):
            yield Difference(f"{path}.length", len(expected), len(observed))
        for index, pair in enumerate(zip(expected, observed)):
            yield from describe_paths(*pair, f"{path}[{index}]")
    elif type(expected) is not type(observed) or expected != observed:
        yield Difference(path, expected, observed)
    elif type(expected) is float and expected == 0 and copysign(1, expected) != copysign(1, observed):
        yield Difference(path, expected, observed)


def _expected(scenario):
    oracle = Oracle(scenario)
    for index, action in enumerate(scenario.actions):
        try:
            oracle.apply(action)
        except (ReferenceFault, KeyError, ArithmeticError, ValueError) as exc:
            raise AuditError(f"reference action {index} ({action.kind}): {exc}") from exc
    return oracle.document()


def _runtime_error_message(path, expected, observed):
    if expected is not None or not isinstance(observed, str) or not observed:
        return False
    if path.startswith("$.jobs[") and path.endswith(".error"):
        return True
    return path.startswith("$.events[") and path.endswith(".detail.error")


def audit(scenario: Scenario, evidence: Mapping[str, object], limit: int = 20) -> AuditReport:
    if type(limit) is not int or limit < 1:
        raise AuditError("difference limit must be positive")
    if not isinstance(evidence, Mapping) or evidence.get("version") != 1:
        raise AuditError("expected version-one device evidence")
    expected = _expected(scenario)
    # Only non-fault kernel errors intentionally have unspecified messages.
    unspecified = {
        f"$.jobs[{index}].error"
        for index, job in enumerate(expected["jobs"])
        if job["state"] == "failed" and job["error"] is None
    }
    unspecified.update(
        f"$.events[{index}].detail.error"
        for index, event in enumerate(expected["events"])
        if event["kind"] == "terminal"
        and event["detail"]["state"] == "failed"
        and event["detail"]["error"] is None
    )
    # The abstract reference enumerates pairs. Production indices may count other work.
    del expected["summary"]["hazards"]["access_probes"]
    comparable = dict(evidence)
    if isinstance(comparable.get("summary"), dict):
        comparable["summary"] = dict(comparable["summary"])
        if isinstance(comparable["summary"].get("hazards"), dict):
            comparable["summary"]["hazards"] = dict(comparable["summary"]["hazards"])
            comparable["summary"]["hazards"].pop("access_probes", None)
    differences = []
    for item in describe_paths(expected, comparable):
        if item.path in unspecified and _runtime_error_message(item.path, item.expected, item.observed):
            continue
        differences.append(item)
        if len(differences) >= limit:
            break
    return AuditReport(
        tuple(differences),
        len(expected["jobs"]),
        len(expected["events"]),
        len(expected["arena_events"]),
    )

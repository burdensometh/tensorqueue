"""Explain prerequisite chains and off-critical-path queue time."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .document import EvidenceError, validate_evidence


@dataclass(slots=True)
class Node:
    row: dict
    preceding: tuple[int, ...]
    path_weight: int = 0
    path_parent: int | None = None
    ready_tick: int | None = None
    failed_roots: set[int] = field(default_factory=set)
    immediate_dependents: int = 0

    @property
    def ticket(self):
        return self.row["ticket"]

    @property
    def label(self):
        return self.row["label"]

    @property
    def elapsed(self):
        started = self.row["started"]
        return 0 if started is None else self.row["ended"] - started


class DependencyAnalysis:
    """Operates on the admitted graph and terminal facts, preserving role evidence."""

    def __init__(self, evidence):
        self.evidence = validate_evidence(evidence)
        self.nodes = {}
        self.by_label = {}
        self.reasons = Counter()
        self.edge_count = 0

    def _node(self, row):
        ticket = row["ticket"]
        if ticket != len(self.nodes) + 1 or row["label"] in self.by_label:
            raise EvidenceError("invalid job ordering in dependency graph")
        if row["ended"] < row["submitted"] or (
            row["started"] is not None and not row["submitted"] <= row["started"] <= row["ended"]
        ):
            raise EvidenceError(f"invalid timing for {row['label']!r}")
        priors = []
        for dependency in row["dependencies"]:
            prior = self.nodes.get(dependency["ticket"])
            if prior is None:
                raise EvidenceError(f"unknown prerequisite {dependency['ticket']}")
            prior.immediate_dependents += 1
            self.edge_count += 1
            self.reasons.update(dependency["reasons"])
            priors.append(prior)
        node = Node(row, tuple(prior.ticket for prior in priors))
        self._calculate_path(node, priors)
        self._calculate_status(node, priors)
        self.nodes[ticket] = node
        self.by_label[node.label] = ticket

    @staticmethod
    def _calculate_path(node, priors):
        if not priors:
            node.path_weight = node.elapsed
            return
        heaviest = max(priors, key=lambda prior: (prior.path_weight, -prior.ticket))
        node.path_weight = heaviest.path_weight + node.elapsed
        node.path_parent = heaviest.ticket

    @staticmethod
    def _calculate_status(node, priors):
        state = node.row["state"]
        roles = {item["ticket"]: item["reasons"] for item in node.row["dependencies"]}

        def released(prior):
            return prior.row["state"] == "cancelled" and roles[prior.ticket] == ["hazard"]

        if state == "blocked":
            for prior in priors:
                observed = prior.row["ended"] <= node.row["ended"]
                if observed and prior.row["state"] in {"blocked", "cancelled", "failed"} and not released(prior):
                    node.failed_roots.update(prior.failed_roots)
            if not node.failed_roots:
                raise EvidenceError(f"blocked job {node.label!r} has no observed failure cause")
        elif state in {"cancelled", "failed"}:
            node.failed_roots.add(node.ticket)
        if all(prior.row["state"] == "succeeded" or released(prior) for prior in priors):
            submitted = node.row["submitted"]
            node.ready_tick = max([submitted] + [prior.row["ended"] for prior in priors])
            started = node.row["started"]
            if started is not None and started < node.ready_tick:
                raise EvidenceError(f"job {node.label!r} started before its dependencies settled")

    def _path(self, ticket):
        chain = []
        while ticket is not None:
            node = self.nodes[ticket]
            chain.append(node.label)
            ticket = node.path_parent
        return list(reversed(chain))

    def _graph_summary(self):
        if not self.nodes:
            return 0, []
        winner = max(self.nodes.values(), key=lambda node: (node.path_weight, -node.ticket))
        return winner.path_weight, self._path(winner.ticket)

    def _describe(self, node):
        ready = node.ready_tick
        started = node.row["started"]
        delay = None if ready is None or started is None else started - ready
        return {
            "ticket": node.ticket,
            "label": node.label,
            "state": node.row["state"],
            "ready_tick": ready,
            "ready_queue_ticks": delay,
            "device_ticks": node.elapsed,
            "direct_dependents": node.immediate_dependents,
            "failed_roots": [self.nodes[ticket].label for ticket in sorted(node.failed_roots)],
        }

    def _detail(self, label):
        if label not in self.by_label:
            raise EvidenceError(f"unknown job label {label!r}")
        target = self.nodes[self.by_label[label]]
        waiting = list(target.preceding)
        ancestors = set(waiting)
        while waiting:
            ticket = waiting.pop()
            for prior in self.nodes[ticket].preceding:
                if prior not in ancestors:
                    ancestors.add(prior)
                    waiting.append(prior)
        roles = {
            item["ticket"]: item["reasons"] for item in target.row["dependencies"]
        }
        return {
            **self._describe(target),
            "longest_work_chain": self._path(target.ticket),
            "ancestors": [
                {
                    "label": self.nodes[ticket].label,
                    "direct_roles": roles.get(ticket, []),
                    "terminal": self.nodes[ticket].row["state"],
                }
                for ticket in sorted(ancestors)
            ],
        }

    def run(self, label=None):
        for row in self.evidence["jobs"]:
            self._node(row)
        weight, chain = self._graph_summary()
        return {
            "jobs": len(self.nodes),
            "edges": self.edge_count,
            "roles": dict(sorted(self.reasons.items())),
            "longest_work_ticks": weight,
            "longest_work_chain": chain,
            "job_timing": [self._describe(node) for node in self.nodes.values()],
            "focus": None if label is None else self._detail(label),
        }


def analyze_dependencies(document, label=None):
    return DependencyAnalysis(document).run(label)

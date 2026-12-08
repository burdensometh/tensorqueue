"""A scenario-independent check and analysis of device evidence chronology."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .document import EvidenceError, validate_evidence


@dataclass(frozen=True, slots=True)
class BusyInterval:
    begin: int
    end: int
    lanes: tuple[tuple[str, int], ...]
    engines: tuple[tuple[str, int], ...]
    scratch: int

    def as_row(self):
        return {
            "begin": self.begin,
            "end": self.end,
            "lanes": dict(self.lanes),
            "engines": dict(self.engines),
            "scratch": self.scratch,
        }


@dataclass(frozen=True, slots=True)
class Running:
    lane: str
    engine: str | None
    scratch: int
    due: int


def _peak(current, maximum):
    for label, count in current.items():
        maximum[label] = max(maximum[label], count)


def _released(terminal, dependency):
    """A cancelled prerequisite frees a pure storage wait recorded in the evidence."""
    return (
        terminal.get(dependency["ticket"]) == "cancelled"
        and dependency["reasons"] == ["hazard"]
    )


class Timeline:
    def __init__(self, document):
        self.document = validate_evidence(document)
        self.jobs = {}
        self.submitted = set()
        self.running = {}
        self.terminal = {}
        self.intervals = []
        self.lanes = Counter()
        self.engines = Counter()
        self.lane_peaks = Counter()
        self.engine_peaks = Counter()
        self.lane_ticks = Counter()
        self.engine_ticks = Counter()
        self.scratch = 0
        self.scratch_peak = 0
        self.scratch_ticks = 0
        self.clock = 0
        self.max_queue_delay = 0

    def _span(self, until):
        if until < self.clock:
            raise EvidenceError("queue event clock goes backwards")
        duration = until - self.clock
        if not duration:
            return
        active_lanes = tuple(sorted((name, count) for name, count in self.lanes.items() if count))
        active_engines = tuple(sorted((name, count) for name, count in self.engines.items() if count))
        interval = BusyInterval(self.clock, until, active_lanes, active_engines, self.scratch)
        if self.intervals:
            previous = self.intervals[-1]
            if (previous.lanes, previous.engines, previous.scratch) == (active_lanes, active_engines, self.scratch):
                interval = BusyInterval(previous.begin, until, active_lanes, active_engines, self.scratch)
                self.intervals.pop()
        self.intervals.append(interval)
        for lane, count in active_lanes:
            self.lane_ticks[lane] += duration * count
        for engine, count in active_engines:
            self.engine_ticks[engine] += duration * count
        self.scratch_ticks += duration * self.scratch
        self.clock = until

    def _check_job_table(self):
        labels = set()
        for index, row in enumerate(self.document["jobs"], start=1):
            if row["ticket"] != index or row["label"] in labels:
                raise EvidenceError("job table ticket order or label uniqueness is invalid")
            labels.add(row["label"])
            self.jobs[index] = row
        admissions = self.document["admissions"]
        if len(admissions) != len(self.jobs):
            raise EvidenceError("admission count differs from job count")
        for ticket, row in enumerate(admissions, start=1):
            command = row["command"]
            job = self.jobs[ticket]
            if row["ticket"] != ticket or command.get("label") != job["label"] or command.get("stream") != job["stream"]:
                raise EvidenceError(f"admission differs from job {ticket}")
            hazard_priors = {
                dep["ticket"] for dep in job["dependencies"] if "hazard" in dep["reasons"]
            }
            if {record["prior_ticket"] for record in row["conflicts"]} != hazard_priors:
                raise EvidenceError(f"hazard prerequisites differ from admission {ticket}")

    def _submit(self, ticket, job, detail):
        if ticket in self.submitted or self.clock != job["submitted"]:
            raise EvidenceError(f"duplicate or misplaced submit for {ticket}")
        if any(dep["ticket"] not in self.submitted for dep in job["dependencies"]):
            raise EvidenceError(f"unsubmitted prerequisite for {ticket}")
        expected = {key: job[key] for key in ("stream", "engine", "scratch", "dependencies")}
        if detail != expected:
            raise EvidenceError(f"submit event differs from job {ticket}")
        self.submitted.add(ticket)

    def _start(self, ticket, job, detail):
        if ticket in self.running or ticket in self.terminal or self.clock != job["started"]:
            raise EvidenceError(f"invalid start of {ticket}")
        if any(
            self.terminal.get(dep["ticket"]) != "succeeded" and not _released(self.terminal, dep)
            for dep in job["dependencies"]
        ):
            raise EvidenceError(f"start before successful prerequisites for {ticket}")
        if detail["due"] != self.clock + job["ticks"]:
            raise EvidenceError(f"wrong completion tick for {ticket}")
        if any(detail[key] != job[key] for key in ("stream", "engine", "scratch")):
            raise EvidenceError(f"start resources differ from job {ticket}")
        run = Running(detail["lane"], detail["engine"], detail["scratch"], detail["due"])
        self.running[ticket] = run
        self.lanes[run.lane] += 1
        if run.engine is not None:
            self.engines[run.engine] += 1
        self.scratch += run.scratch
        self.scratch_peak = max(self.scratch_peak, self.scratch)
        _peak(self.lanes, self.lane_peaks)
        _peak(self.engines, self.engine_peaks)
        self.max_queue_delay = max(self.max_queue_delay, self.clock - job["submitted"])

    def _finish(self, ticket, job, detail):
        if ticket in self.terminal or self.clock != job["ended"]:
            raise EvidenceError(f"duplicate or misplaced terminal for {ticket}")
        if any(detail[key] != job[key] for key in ("state", "error")):
            raise EvidenceError(f"terminal detail differs from job {ticket}")
        state = detail["state"]
        run = self.running.pop(ticket, None)
        if state in {"succeeded", "failed"} and run is None:
            raise EvidenceError(f"terminal execution has no start for {ticket}")
        if state == "succeeded" and self.clock != run.due:
            raise EvidenceError(f"success outside its completion tick for {ticket}")
        if state == "failed" and self.clock not in {run.due, job["started"]}:
            raise EvidenceError(f"failure outside a device fault point for {ticket}")
        if state == "blocked":
            causes = (
                self.terminal.get(dep["ticket"])
                for dep in job["dependencies"]
                if not _released(self.terminal, dep)
            )
            if run is not None or not any(cause in {"blocked", "failed", "cancelled"} for cause in causes):
                raise EvidenceError(f"unexplained block of {ticket}")
        if run is not None:
            self.lanes[run.lane] -= 1
            if run.engine is not None:
                self.engines[run.engine] -= 1
            self.scratch -= run.scratch
        elif job["started"] is not None:
            raise EvidenceError(f"job {ticket} declares an absent start")
        self.terminal[ticket] = state

    def _verify_queue(self):
        for serial, event in enumerate(self.document["events"], start=1):
            if event["serial"] != serial:
                raise EvidenceError(f"invalid event serial {event['serial']}")
            self._span(event["tick"])
            ticket = event["ticket"]
            job = self.jobs.get(ticket)
            if job is None or job["label"] != event["label"]:
                raise EvidenceError(f"event {serial} does not match a known ticket and label")
            kind = event["kind"]
            detail = event["detail"]
            if kind == "submit":
                self._submit(ticket, job, detail)
                continue
            if ticket not in self.submitted:
                raise EvidenceError(f"event before submit for {ticket}")
            if kind == "start":
                self._start(ticket, job, detail)
            else:
                self._finish(ticket, job, detail)
        if self.running or self.jobs.keys() != self.terminal.keys():
            raise EvidenceError("evidence ends with unsettled jobs")
        self._span(self.document["clock"])

    def _verify_marks(self):
        tick = queue = arena = 0
        events = self.document["events"]
        allocation_events = self.document["arena_events"]
        marks = self.document["actions"]
        for index, mark in enumerate(marks):
            if (mark["index"], mark["before"], mark["events_before"], mark["arena_before"]) != (index, tick, queue, arena):
                raise EvidenceError(f"action {index} does not resume the previous action")
            limit = mark["events_after"]
            if limit > len(events) or mark["arena_after"] > len(allocation_events):
                raise EvidenceError(f"action {index} contains an out-of-range event count")
            if any(not tick <= event["tick"] <= mark["after"] for event in events[queue:limit]):
                raise EvidenceError(f"action {index} encloses events outside its tick range")
            tick, queue, arena = mark["after"], limit, mark["arena_after"]
        if (tick, queue, arena) != (self.document["clock"], len(events), len(allocation_events)):
            raise EvidenceError("final action does not account for all evidence")
        names = set()
        for observation in self.document["observations"]:
            index = observation["action"]
            if index >= len(marks) or marks[index]["kind"] != "observe" or marks[index]["after"] != observation["tick"]:
                raise EvidenceError("observation is not bound to an observe action")
            if observation["name"] in names:
                raise EvidenceError("duplicate observation name")
            names.add(observation["name"])

    def run(self):
        self._check_job_table()
        self._verify_queue()
        self._verify_marks()
        return {
            "ticks": self.clock,
            "max_queue_delay": self.max_queue_delay,
            "lane_slot_ticks": dict(sorted(self.lane_ticks.items())),
            "engine_slot_ticks": dict(sorted(self.engine_ticks.items())),
            "scratch_byte_ticks": self.scratch_ticks,
            "peak_lane_use": dict(sorted(self.lane_peaks.items())),
            "peak_engine_use": dict(sorted(self.engine_peaks.items())),
            "scratch_peak": self.scratch_peak,
            "intervals": [row.as_row() for row in self.intervals],
        }


def analyze_timeline(document):
    return Timeline(document).run()

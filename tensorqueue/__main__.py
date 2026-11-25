"""Run a workload, compare its evidence, or inspect a frozen device trace."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from tensorqueue.commands import CommandError, read_scenario
from tensorqueue.executor import DeviceError, run_scenario
from tensorqueue.executor.replay import PrefixReplay, build_range, changes
from tensorqueue.executor.workloads import fan_in, pair_scores, summarize_workload
from tensorqueue.reference import AuditError, EvidenceError, audit, read_evidence, write_evidence
from tensorqueue.reference.allocator import analyze_allocator
from tensorqueue.reference.dependencies import analyze_dependencies
from tensorqueue.reference.regression import Limits, compare
from tensorqueue.reference.timeline import analyze_timeline
from tensorqueue.reference.visibility import Region, analyze_visibility


def _print(document):
    json.dump(document, sys.stdout, sort_keys=True, ensure_ascii=True, allow_nan=False)
    sys.stdout.write("\n")


def _report(outcome):
    return {
        "clock": outcome.clock,
        "outputs": {name: list(values) for name, values in outcome.outputs.items()},
        "observations": [item.to_dict() for item in outcome.observations],
        "states": {row["label"]: row["state"] for row in outcome.jobs},
        "failed": list(outcome.failed),
    }


def _run(options):
    scenario = read_scenario(options.scenario)
    outcome = run_scenario(scenario)
    evidence = outcome.to_dict()
    if options.evidence:
        write_evidence(options.evidence, evidence)
    result = _report(outcome)
    if options.check:
        result["audit"] = audit(scenario, evidence).to_dict()
    _print(result)
    if options.check and not result["audit"]["ok"]:
        return 3
    if options.strict and outcome.failed:
        return 1
    return 0


def _verify(options):
    scenario = read_scenario(options.scenario)
    result = audit(scenario, read_evidence(options.evidence), options.limit)
    _print(result.to_dict())
    return 0 if result.ok else 3


def _inspect(options):
    evidence = read_evidence(options.evidence)
    timeline = analyze_timeline(evidence)
    if not options.intervals:
        timeline.pop("intervals")
    _print({
        "timeline": timeline,
        "allocator": analyze_allocator(evidence),
        "graph": analyze_dependencies(evidence, options.label),
        "workload": summarize_workload(evidence["jobs"], evidence["admissions"]),
    })
    return 0


def _workload(options):
    if options.mode == "scores":
        workload = pair_scores(tokens=options.tokens, width=options.width, seed=options.seed)
    else:
        workload = fan_in(reads=options.reads, width=options.width, overlap_every=options.overlap_every)
    if options.scenario:
        with options.scenario.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(workload.scenario.to_dict(), handle, ensure_ascii=True, sort_keys=True)
            handle.write("\n")
    outcome = run_scenario(workload.scenario)
    evidence = outcome.to_dict()
    if options.evidence:
        write_evidence(options.evidence, evidence)
    issues = workload.check(outcome.outputs)
    result = {
        "clock": outcome.clock,
        "jobs": len(outcome.jobs),
        "hazard_probes": evidence["summary"]["hazards"]["access_probes"],
        "values_ok": not issues,
        "value_errors": issues,
        "failed": list(outcome.failed),
    }
    if options.check:
        result["audit"] = audit(workload.scenario, evidence).to_dict()
    _print(result)
    if issues or outcome.failed or options.check and not result["audit"]["ok"]:
        return 3
    return 0


def _visibility(options):
    evidence = read_evidence(options.evidence)
    region = Region(options.allocation, options.generation, options.start, options.stop)
    _print(analyze_visibility(evidence, region, options.action))
    return 0


def _compare(options):
    result = compare(
        read_evidence(options.before),
        read_evidence(options.after),
        Limits(options.ticks, options.queue_delay, options.scratch, options.arena),
        difference_limit=options.limit,
    )
    _print(result)
    return 0 if result["ok"] else 3


def _replay(options):
    scenario = read_scenario(options.scenario)
    if options.changes:
        points = changes(scenario, options.view)
    else:
        positions = build_range(options.positions, len(scenario.actions))
        points = PrefixReplay(scenario).scan(positions, options.view)
    for point in points:
        _print(point.to_dict())
    return 0


def _parsers():
    parser = argparse.ArgumentParser(prog="python -m tensorqueue")
    subs = parser.add_subparsers(dest="subcommand", required=True)
    run = subs.add_parser("run", help="execute a v1 tensor program")
    run.add_argument("scenario", type=Path)
    run.add_argument("--evidence", type=Path)
    run.add_argument("--check", action="store_true", help="audit with the sequential model")
    run.add_argument("--strict", action="store_true", help="exit unsuccessfully on a failed or blocked job")
    run.set_defaults(handler=_run)
    verify = subs.add_parser("verify", help="audit v1 evidence against a program")
    verify.add_argument("scenario", type=Path)
    verify.add_argument("evidence", type=Path)
    verify.add_argument("--limit", default=20, type=int)
    verify.set_defaults(handler=_verify)
    inspect = subs.add_parser("inspect", help="read resource and dependency evidence")
    inspect.add_argument("evidence", type=Path)
    inspect.add_argument("--label", help="explain a specific command's prerequisites")
    inspect.add_argument("--intervals", action="store_true")
    inspect.set_defaults(handler=_inspect)
    visible = subs.add_parser("visibility", help="inspect the writers of an allocation region")
    visible.add_argument("evidence", type=Path)
    visible.add_argument("allocation")
    visible.add_argument("generation", type=int)
    visible.add_argument("start", type=int)
    visible.add_argument("stop", type=int)
    visible.add_argument("--action", type=int)
    visible.set_defaults(handler=_visibility)
    regression = subs.add_parser("compare", help="compare two version-one traces")
    regression.add_argument("before", type=Path)
    regression.add_argument("after", type=Path)
    regression.add_argument("--ticks", type=int)
    regression.add_argument("--queue-delay", type=int)
    regression.add_argument("--scratch", type=int)
    regression.add_argument("--arena", type=int)
    regression.add_argument("--limit", default=20, type=int)
    regression.set_defaults(handler=_compare)
    replay = subs.add_parser("replay", help="inspect the live device after selected host actions")
    replay.add_argument("scenario", type=Path)
    replay.add_argument("positions", nargs="?", default="0")
    replay.add_argument("--view", action="append", default=[])
    replay.add_argument("--changes", action="store_true")
    replay.set_defaults(handler=_replay)
    workload = subs.add_parser("workload", help="generate and run a deterministic CPU workload")
    workload.add_argument("mode", choices=("scores", "fan-in"))
    workload.add_argument("--tokens", type=int, default=4)
    workload.add_argument("--width", type=int, default=4)
    workload.add_argument("--seed", type=int, default=0)
    workload.add_argument("--reads", type=int, default=64)
    workload.add_argument("--overlap-every", type=int, default=8)
    workload.add_argument("--scenario", type=Path)
    workload.add_argument("--evidence", type=Path)
    workload.add_argument("--check", action="store_true")
    workload.set_defaults(handler=_workload)
    return parser


def main(argv=None):
    parser = _parsers()
    options = parser.parse_args(argv)
    try:
        return options.handler(options)
    except (CommandError, DeviceError, EvidenceError, AuditError, OSError, ValueError) as exc:
        print(f"tensorqueue: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

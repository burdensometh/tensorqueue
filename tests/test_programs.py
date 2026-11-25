from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from tensorqueue import read_scenario, run_scenario
from tensorqueue.commands import CommandError, scenario_from_dict
from tensorqueue.executor.workloads import fan_in, pair_scores
from tensorqueue.executor.replay import PrefixReplay, build_range
from tensorqueue.reference import EvidenceError, audit, read_evidence, write_evidence
from tensorqueue.reference.allocator import analyze_allocator
from tensorqueue.reference.dependencies import analyze_dependencies
from tensorqueue.reference.regression import compare
from tensorqueue.reference.timeline import analyze_timeline
from tensorqueue.reference.visibility import Region, analyze_visibility


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class ScenarioTests(unittest.TestCase):
    def test_lifecycle_and_frozen_old_trace(self):
        scenario = read_scenario(EXAMPLES / "lifecycle.v1.json")
        outcome = run_scenario(scenario)
        self.assertEqual(outcome.outputs, {"buffer": (12, 12, 12, 12), "response": (9, 9)})
        expected = {"before-complete": (0, 0), "new-generation": (12, 12, 12, 12), "complete-old": (9, 9)}
        self.assertEqual({item.name: item.values for item in outcome.observations}, expected)
        self.assertTrue(audit(scenario, outcome.to_dict()).ok)
        stored = read_evidence(EXAMPLES / "lifecycle.evidence-v1.json")
        self.assertTrue(audit(scenario, stored).ok)
        self.assertTrue(compare(stored, outcome.to_dict())["ok"])
        storage = analyze_allocator(stored)
        self.assertEqual(storage["peak"], 40)
        self.assertEqual(storage["retained"], 24)

    def test_fault_releases_old_tickets_and_keeps_committed_bytes(self):
        scenario = read_scenario(EXAMPLES / "fault.v1.json")
        outcome = run_scenario(scenario)
        self.assertEqual(outcome.outputs, {"one": (1, 2, 3), "out": (1, 2, 3), "independent": (7, 7, 7)})
        self.assertEqual([row["state"] for row in outcome.jobs], [
            "failed", "blocked", "succeeded", "succeeded", "cancelled"
        ])
        self.assertTrue(audit(scenario, outcome.to_dict()).ok)
        focus = analyze_dependencies(outcome.to_dict(), "blocked-copy")["focus"]
        self.assertEqual(focus["failed_roots"], ["failed-write"])
        self.assertGreater(analyze_timeline(outcome.to_dict())["scratch_peak"], 0)

    def test_evidence_checks_detect_removed_starts_and_value_changes(self):
        scenario = read_scenario(EXAMPLES / "lifecycle.v1.json")
        outcome = run_scenario(scenario).to_dict()
        altered = deepcopy(outcome)
        altered["outputs"]["response"][0] = 17
        report = audit(scenario, altered)
        self.assertFalse(report.ok)
        self.assertEqual(report.differences[0].path, "$.outputs.response[0]")
        altered = deepcopy(outcome)
        altered["events"].pop(1)
        with self.assertRaises(EvidenceError):
            analyze_timeline(altered)

    def test_visibility_checks_generation_before_and_after_write(self):
        scenario = read_scenario(EXAMPLES / "lifecycle.v1.json")
        outcome = run_scenario(scenario).to_dict()
        new = analyze_visibility(outcome, Region("buffer", 2, 0, 8), 9)
        self.assertEqual(new["pending_writers"][0]["label"], "touch-new")
        self.assertEqual(new["last_writers"][0]["writer"], None)
        done = analyze_visibility(outcome, Region("buffer", 2, 0, 8))
        self.assertEqual(done["last_writers"][0]["writer"], "touch-new")
        self.assertFalse(analyze_visibility(outcome, Region("buffer", 1, 0, 8))["allocation_exists"])

    def test_parse_round_trip_and_duplicate_keys(self):
        scenario = read_scenario(EXAMPLES / "lifecycle.v1.json")
        self.assertEqual(scenario_from_dict(scenario.to_dict()), scenario)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.json"
            path.write_text('{"version":1,"actions":[],"version":1}', encoding="utf-8")
            with self.assertRaisesRegex(CommandError, "duplicate JSON key"):
                read_scenario(path)

    def test_evidence_round_trip(self):
        scenario = read_scenario(EXAMPLES / "fault.v1.json")
        outcome = run_scenario(scenario).to_dict()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "out.json"
            write_evidence(path, outcome)
            self.assertEqual(read_evidence(path), outcome)

    def test_controlled_workloads_match_known_outputs(self):
        for workload in (pair_scores(tokens=4, width=3, seed=6), fan_in(reads=32, width=2)):
            with self.subTest(labels=workload.labels):
                outcome = run_scenario(workload.scenario)
                self.assertEqual(workload.check(outcome.outputs), {})
                self.assertTrue(audit(workload.scenario, outcome.to_dict()).ok)

    def test_replay_stops_at_a_live_prefix_and_permits_forward_scan(self):
        scenario = read_scenario(EXAMPLES / "lifecycle.v1.json")
        replay = PrefixReplay(scenario)
        first, second = replay.scan(build_range("6,12", len(scenario.actions)), ("response", "buffer"))
        self.assertEqual(first.running, ("replace-tail",))
        self.assertEqual(first.queued, ("read-old",))
        self.assertEqual(first.values["response"], (0, 0))
        self.assertEqual(second.values["buffer"], (12, 12, 12, 12))
        self.assertEqual(second.next_completion, 3)
        self.assertNotEqual(first.history_sha256, second.history_sha256)

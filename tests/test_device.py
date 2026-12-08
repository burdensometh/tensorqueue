import unittest

from tensorqueue import Command, DType, Engine, Opcode, scenario_from_dict
from tensorqueue.executor import run_scenario
from tensorqueue.queues import JobState, Reason, SchedulerError, Stream
from tensorqueue.reference import audit
from tensorqueue.storage import Layout, StorageError


def fill(label, stream, output, value, ticks=1, after=()):
    return Command(label, Opcode.FILL, stream, output=output, attrs={"value": value}, ticks=ticks, after=after)


def copy(label, stream, source, output, ticks=1, after=()):
    return Command(label, Opcode.COPY, stream, (source,), output, after=after, ticks=ticks)


class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.device = Engine(
            arena_bytes=64, scratch_bytes=32, lanes={"sim": 4},
            engine_slots={"copy": 4, "compute": 2},
            streams=[Stream("a", "sim"), Stream("b", "sim"), Stream("c", "sim", 1)],
        )
        self.store = self.device.storage

    def test_raw_war_waw_keep_correct_values_and_reasons(self):
        for label in ("x", "y", "z"):
            self.store.define_tensor(label, (4,), DType.U8)
        self.store.add_view("x-even", "x", Layout((2,), (2,), 0, DType.U8))
        self.store.add_view("x-odd", "x", Layout((2,), (2,), 1, DType.U8))
        first = self.device.submit(fill("first", "a", "x-even", 8, ticks=3))
        reader = self.device.submit(copy("reader", "b", "x", "y"))
        second = self.device.submit(fill("second", "c", "x-odd", 6))
        self.device.advance(2)
        self.assertEqual(self.device.output("x"), (0, 0, 0, 0))
        self.assertIs(reader.state, JobState.QUEUED)
        self.device.drain()
        self.assertEqual(self.device.output("x"), (8, 6, 8, 6))
        self.assertEqual(self.device.output("y"), (8, 0, 8, 0))
        self.assertEqual((first.ended, reader.ended, second.ended), (3, 4, 5))
        evidence = self.device.admissions()
        self.assertEqual({item.relation.value for item in evidence[2].conflicts}, {"write-after-write", "write-after-read"})

    def test_cancellation_releases_ticket_and_preserves_prior_stream_tail(self):
        for label in ("one", "two", "three"):
            self.store.define_tensor(label, (4,), DType.U8)
        first = self.device.submit(fill("first", "a", "one", 9, ticks=6))
        discarded = self.device.submit(fill("discarded", "a", "two", 3))
        self.device.cancel("discarded")
        later = self.device.submit(fill("later", "a", "three", 7))
        self.device.advance(4)
        self.assertIs(first.state, JobState.RUNNING)
        self.assertIs(discarded.state, JobState.CANCELLED)
        self.assertIs(later.state, JobState.QUEUED)
        self.assertEqual(self.device.dispatch_status("later")["earliest_tick"], 6)
        self.device.drain()
        self.assertEqual(later.started, 6)
        self.assertEqual(self.device.output("two"), (0, 0, 0, 0))
        self.device.assert_idle()

    def test_scratch_rejection_has_no_pin_or_job(self):
        self.store.define_tensor("a", (17,), DType.U8)
        self.store.define_tensor("b", (17,), DType.U8)
        with self.assertRaisesRegex(SchedulerError, "needs 34 scratch"):
            self.device.submit(copy("oversize", "a", "a", "b"))
        self.assertEqual(self.device.queues.jobs(), ())
        self.assertEqual(self.device.admissions(), ())
        self.device.assert_idle()

    def test_barrier_orders_unrelated_jobs(self):
        self.store.define_tensor("a", (1,), DType.U8)
        self.store.define_tensor("b", (1,), DType.U8)
        left = self.device.submit(fill("left", "a", "a", 1, ticks=4))
        fence = self.device.submit(Command("fence", Opcode.BARRIER, "b", attrs={"scope": "device"}))
        right = self.device.submit(fill("right", "c", "b", 2))
        self.device.drain()
        self.assertEqual((left.ended, fence.started, fence.ended, right.started), (4, 4, 5, 5))

    def test_cancelled_running_job_never_commits_and_stale_timer_is_ignored(self):
        self.store.define_tensor("a", (1,), DType.I32, [4])
        job = self.device.submit(fill("stopped", "a", "a", 9, ticks=100))
        self.device.advance(1)
        self.assertIs(job.state, JobState.RUNNING)
        self.assertTrue(self.device.cancel("stopped"))
        self.device.drain()
        self.assertEqual(self.device.clock, 1)
        self.assertEqual(self.device.output("a"), (4,))
        self.device.assert_idle()

    def test_cancellation_releases_pure_storage_waits_only(self):
        self.store.define_tensor("one", (2,), DType.U8, [1, 2])
        self.store.define_tensor("two", (2,), DType.U8, [3, 4])
        long = self.device.submit(fill("long", "a", "one", 9, ticks=100))
        reader = self.device.submit(copy("reader", "b", "one", "two"))
        writer = self.device.submit(fill("writer", "c", "one", 5))
        tail = self.device.submit(fill("tail", "a", "one", 8))
        explicit = self.device.submit(fill("explicit", "b", "two", 7, after=("long",)))
        roles = {
            job.label: {dep.ticket: set(dep.reasons) for dep in job.request.dependencies}
            for job in (reader, writer, tail, explicit)
        }
        self.assertEqual(roles["reader"][long.ticket], {Reason.HAZARD})
        self.assertEqual(roles["writer"][long.ticket], {Reason.HAZARD})
        self.assertEqual(roles["tail"][long.ticket], {Reason.STREAM, Reason.HAZARD})
        self.assertEqual(roles["explicit"][long.ticket], {Reason.EXPLICIT})
        self.device.advance(1)
        self.assertIs(long.state, JobState.RUNNING)
        busy = self.device.queues.resources.inspect()
        self.assertEqual((busy["scratch_used"], busy["lanes"]["sim"], busy["engines"]["copy"]), (2, 1, 1))
        self.assertTrue(self.device.cancel("long"))
        # The cancellation frees the lane, engine slot, scratch, lease and footprint.
        released = self.device.queues.resources.inspect()
        self.assertEqual((released["scratch_used"], released["lanes"]["sim"], released["engines"]["copy"]), (0, 0, 0))
        self.assertNotIn(long.ticket, self.device.hazards.inspect()["live"])
        self.assertEqual(self.device.output("one"), (1, 2))
        self.device.drain()
        # Storage waiters ran on the last committed bytes; the stale completion at
        # tick 101 was ignored, so the clock stops at the last real completion.
        self.assertIs(reader.state, JobState.SUCCEEDED)
        self.assertIs(writer.state, JobState.SUCCEEDED)
        self.assertEqual((reader.started, reader.ended, writer.ended), (1, 2, 3))
        self.assertEqual(self.device.clock, 3)
        self.assertEqual(self.device.output("one"), (5, 5))
        self.assertEqual(self.device.output("two"), (1, 2))
        # Stream and explicit edges still observe the cancellation.
        self.assertIs(tail.state, JobState.BLOCKED)
        self.assertEqual(tail.error, "dependency 'long' cancelled")
        self.assertIs(explicit.state, JobState.BLOCKED)
        self.assertEqual(explicit.error, "dependency 'long' cancelled")
        self.device.assert_idle()

    def test_cancelled_queued_command_releases_storage_waits(self):
        self.store.define_tensor("one", (2,), DType.U8, [1, 2])
        self.store.define_tensor("two", (2,), DType.U8)
        blocker = self.device.submit(fill("blocker", "a", "two", 4, ticks=10))
        discarded = self.device.submit(fill("discarded", "a", "one", 9))
        reader = self.device.submit(copy("reader", "b", "one", "two"))
        self.assertIs(discarded.state, JobState.QUEUED)
        self.assertTrue(self.device.cancel("discarded"))
        status = self.device.dispatch_status("reader")
        self.assertEqual([item["name"] for item in status["blockers"]], ["blocker"])
        self.device.drain()
        self.assertIs(reader.state, JobState.SUCCEEDED)
        self.assertEqual(self.device.output("two"), (1, 2))
        self.assertIs(blocker.state, JobState.SUCCEEDED)
        self.device.assert_idle()

    def test_broadcast_as_output_is_rejected(self):
        self.store.define_tensor("a", (1,), DType.U8)
        self.store.broadcast("open", "a", (4,))
        with self.assertRaisesRegex(ValueError, "aliases"):
            self.device.submit(fill("bad", "a", "open", 8))

    def test_group_wait_respects_deadline_and_ignores_unselected_completion(self):
        for label in ("one", "two", "three"):
            self.store.define_tensor(label, (1,), DType.U8)
        self.device.submit(fill("late", "a", "one", 1, ticks=8))
        self.device.submit(fill("wanted", "b", "two", 2, ticks=5))
        self.device.submit(fill("other", "c", "three", 3, ticks=2))
        self.assertEqual(self.device.wait_group(("late", "wanted"), any_terminal=True, until=3), ())
        self.assertEqual(self.device.clock, 3)
        results = self.device.wait_group(("late", "wanted"), any_terminal=True)
        self.assertEqual([item.label for item in results], ["wanted"])
        self.assertEqual(self.device.clock, 5)
        self.assertEqual([item.label for item in self.device.wait_group(("late", "wanted"))], ["late", "wanted"])

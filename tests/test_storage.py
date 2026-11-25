import tempfile
import unittest
from pathlib import Path

from tensorqueue.storage import Arena, ByteSpan, DType, Layout, StorageError, TensorStore
from tensorqueue.storage.archive import collect, read_bundle, write_bundle


class LayoutTests(unittest.TestCase):
    def test_signed_layout_preserves_logical_order(self):
        original = Layout.dense((2, 3), DType.I16)
        reversed_columns = original.sliced((slice(None), slice(None, None, -1)))
        self.assertEqual(reversed_columns.span, ByteSpan(0, 12))
        self.assertEqual(tuple(reversed_columns.addresses()), (4, 2, 0, 10, 8, 6))
        self.assertEqual(tuple(reversed_columns.transpose((1, 0)).addresses()), (4, 10, 2, 8, 0, 6))

    def test_empty_and_scalar_are_distinct(self):
        vacant = Layout.dense((2, 0), DType.F32)
        scalar = Layout.dense((), DType.F32)
        self.assertEqual(vacant.span, ByteSpan(0, 0))
        self.assertEqual(list(vacant.addresses()), [])
        self.assertEqual(list(scalar.addresses()), [0])
        self.assertFalse(ByteSpan(0, 0).intersects(scalar.span))

    def test_invalid_alias_and_reshape(self):
        open_view = Layout.dense((1, 3), DType.U8).broadcast_to((3, 3))
        self.assertFalse(open_view.write_disjoint)
        self.assertRaises(StorageError, open_view.reshape, (9,))
        with self.assertRaises(StorageError):
            Layout((2,), (-4,), 0, DType.I32).validate_backing(8)


class StorageTests(unittest.TestCase):
    def test_retirement_retains_generation_until_last_unpin(self):
        arena = Arena(20)
        old = arena.allocate("x", 8, b"a" * 8)
        first = arena.pin((old.key, old.key))
        second = arena.pin((old.key,))
        arena.retire("x")
        new = arena.allocate("x", 8, b"b" * 8)
        self.assertNotEqual(old.key, new.key)
        self.assertEqual(arena.get(old.key, first).view_bytes(ByteSpan(0, 4)), b"aaaa")
        arena.unpin(first)
        self.assertEqual(arena.used, 16)
        arena.unpin(second)
        self.assertEqual(arena.used, 8)
        self.assertEqual(arena.get(new.key).view_bytes(ByteSpan(0, 4)), b"bbbb")
        with self.assertRaises(StorageError):
            arena.unpin(second)

    def test_stage_validation_never_changes_live_data(self):
        store = TensorStore(8)
        view = store.define_tensor("x", (4,), DType.U8, (0, 1, 2, 3))
        reverse = store.slice_view("reverse", "x", (slice(None, None, -1),))
        for data in [(10, 11), (10, 11, 12, 256), (10, 11, 12, 13, 14)]:
            with self.subTest(data=data), self.assertRaises(StorageError):
                store.stage(reverse, data)
            self.assertEqual(store.read(view), (0, 1, 2, 3))
        store.commit((store.stage(reverse, (8, 9, 10, 11)),))
        self.assertEqual(store.read(view), (11, 10, 9, 8))

    def test_archive_round_trip_and_corruption(self):
        source = TensorStore(32)
        source.define_tensor("matrix", (2, 2), DType.I16, (1, 2, 3, 4))
        source.transpose("transpose", "matrix", (1, 0))
        source.define_tensor("scalar", (), DType.F32, (0.125,))
        target = TensorStore(32)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bundle.tqb"
            write_bundle(path, collect(source, ("transpose", "scalar")))
            bundle = read_bundle(path)
            bundle.install(target, "loaded.")
            self.assertEqual(target.read_named("loaded.transpose"), (1, 3, 2, 4))
            self.assertEqual(target.read_named("loaded.scalar"), (0.125,))
            with self.assertRaises(StorageError):
                bundle.install(target, "loaded.")
            contents = path.read_bytes()
            path.write_bytes(contents[:-1] + bytes([contents[-1] ^ 1]))
            with self.assertRaisesRegex(StorageError, "digest"):
                read_bundle(path)

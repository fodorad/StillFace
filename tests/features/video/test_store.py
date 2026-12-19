"""Tests of the append-only raw store, the manifest, claims, pause and the disk check."""

import json
import os
import socket
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from stillface.features.video.store import (
    Claim,
    Manifest,
    SessionStore,
    free_gb,
    identity_hash,
    pause_requested,
)


class StoreCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.store = SessionStore(self.root, "605317")

    def tearDown(self) -> None:
        self.tmp.cleanup()


class TestParts(StoreCase):
    def test_done_is_the_union_of_parts(self) -> None:
        self.store.write_part("pose", "baby_play", [0, 30], [{"v": 1.0}, {"v": 2.0}])
        self.store.write_part("pose", "baby_play", [60], [{"v": 3.0}])
        self.assertEqual(self.store.done("pose", "baby_play"), {0, 30, 60})
        self.assertEqual(self.store.done("pose", "door_play"), set())

    def test_interrupted_write_leaves_only_a_hidden_file_that_is_ignored(self) -> None:
        folder = self.store.clip_dir("pose", "baby_play")
        folder.mkdir(parents=True)
        (folder / ".part-00000090-00000120.partial.parquet").write_bytes(b"half")
        (folder / "._part-00000000-00000030.parquet").write_bytes(b"exfat")
        self.store.write_part("pose", "baby_play", [0], [{"v": 1.0}])
        self.assertEqual(self.store.done("pose", "baby_play"), {0})
        self.assertEqual(len(self.store.parts("pose", "baby_play")), 1)

    def test_records_round_trip_scalars_strings_none_and_arrays(self) -> None:
        heat = np.arange(6, dtype=np.uint8)
        self.store.write_part(
            "gazelle",
            "window_play",
            [5, 7],
            [
                {"x": 0.5, "label": "a", "heat": heat, "miss": None},
                {"x": 1.5, "label": "b", "heat": heat, "miss": None},
            ],
        )
        records = self.store.records("gazelle", "window_play", [7, 5])
        self.assertEqual([r["x"] for r in records], [1.5, 0.5])
        self.assertEqual(records[1]["label"], "a")
        np.testing.assert_array_equal(np.asarray(records[0]["heat"]), heat)

    def test_missing_record_is_an_error(self) -> None:
        self.store.write_part("pose", "baby_play", [0], [{"v": 1.0}])
        with self.assertRaises(KeyError):
            self.store.records("pose", "baby_play", [0, 6])

    def test_mismatched_lengths_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.store.write_part("pose", "baby_play", [0, 1], [{"v": 1.0}])

    def test_read_sorts_frames_across_parts(self) -> None:
        self.store.write_part("pose", "baby_play", [6], [{"v": 2.0}])
        self.store.write_part("pose", "baby_play", [0], [{"v": 1.0}])
        self.assertEqual(self.store.read("pose", "baby_play")["frame_idx"].tolist(), [0, 6])
        self.assertTrue(self.store.read("pose", "door_play").empty)

    def test_retire_moves_outputs_to_stale(self) -> None:
        self.store.write_part("pose", "baby_play", [0], [{"v": 1.0}])
        target = self.store.retire("pose")
        self.assertIsNotNone(target)
        self.assertEqual(self.store.done("pose", "baby_play"), set())
        self.assertTrue(any(target.rglob("part-*.parquet")))
        self.assertIsNone(self.store.retire("pose"))


class TestManifest(StoreCase):
    def test_identity_change_is_detected_and_git_sha_is_not_part_of_it(self) -> None:
        manifest = Manifest("605317")
        identity = {"model": "rtmw-x", "version": "1"}
        self.assertTrue(manifest.is_current("pose", identity))
        manifest.record_identity("pose", identity)
        self.assertTrue(manifest.is_current("pose", dict(reversed(list(identity.items())))))
        self.assertFalse(manifest.is_current("pose", {**identity, "version": "2"}))

    def test_save_and_load(self) -> None:
        path = self.store.root / "manifest.json"
        manifest = Manifest("605317")
        manifest.record_identity("pose", {"model": "m"})
        manifest.levels["2hz"] = {"status": "done", "git_sha": "abc"}
        manifest.unavailable["2hz"] = ["headpose360"]
        manifest.add_error("door_play", RuntimeError("boom"))
        manifest.save(path)
        loaded = Manifest.load(path, "605317")
        self.assertEqual(loaded.steps["pose"]["hash"], identity_hash({"model": "m"}))
        self.assertEqual(loaded.levels["2hz"]["status"], "done")
        self.assertEqual(loaded.unavailable["2hz"], ["headpose360"])
        self.assertIn("boom", loaded.errors[0]["error"])
        self.assertEqual(Manifest.load(self.root / "none.json", "1").steps, {})


class TestClaim(StoreCase):
    def test_claim_is_exclusive_while_its_owner_lives(self) -> None:
        path = self.store.root / "claim.json"
        first = Claim.acquire(path, stale_s=60)
        self.assertIsNotNone(first)
        self.assertIsNone(Claim.acquire(path, stale_s=60))
        first.heartbeat()
        first.release()
        self.assertIsNotNone(Claim.acquire(path, stale_s=60))

    def test_dead_owner_or_old_heartbeat_is_taken_over(self) -> None:
        path = self.store.root / "claim.json"
        path.parent.mkdir(parents=True)
        dead = {"host": socket.gethostname(), "pid": 2**22 + 12345, "heartbeat": time.time()}
        path.write_text(json.dumps(dead))
        self.assertIsNotNone(Claim.acquire(path, stale_s=60))
        old = {"host": "other-host", "pid": os.getpid(), "heartbeat": time.time() - 120}
        path.write_text(json.dumps(old))
        self.assertIsNotNone(Claim.acquire(path, stale_s=60))
        path.write_text("{broken")
        self.assertIsNotNone(Claim.acquire(path, stale_s=60))

    def test_live_claim_of_another_host_is_respected(self) -> None:
        path = self.store.root / "claim.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"host": "other-host", "pid": 1, "heartbeat": time.time()}))
        self.assertIsNone(Claim.acquire(path, stale_s=60))


class TestRunControls(StoreCase):
    def test_pause_file(self) -> None:
        self.assertFalse(pause_requested(self.root))
        (self.root / "PAUSE").touch()
        self.assertTrue(pause_requested(self.root))

    def test_free_space_of_a_not_yet_created_folder(self) -> None:
        self.assertGreater(free_gb(self.root / "a" / "b"), 0.0)


if __name__ == "__main__":
    unittest.main()

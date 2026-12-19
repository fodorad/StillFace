import csv
import re
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from stillface.cli import main
from stillface.config import DatasetPaths
from stillface.features.audio import mother
from stillface.features.audio.infer import raw_path
from stillface.features.audio.lanes import Event, write_events
from stillface.features.audio.media import write_wav
from stillface.features.audio.models import (
    FrameScores,
    InferenceRequest,
    InferenceResult,
    save_result,
)
from stillface.features.audio.mother_docs import describe
from stillface.features.audio.prepare import wav_path
from stillface.features.audio.prosody import F0_LLD, EgemapsLldAdapter, ProsodyAdapter
from stillface.features.audio.roles import role_events_path

RATE = 16000
SECONDS = 8


def event(start, end, role, label, confidence=0.9):
    return Event(start, end, role, label, confidence, "roles", None, "RULE")


def write_phase(paths, session, phase, events):
    """A phase with a 220 Hz voice from 1 to 3 s and 4 to 6 s, silence elsewhere."""
    audio = np.zeros(SECONDS * RATE)
    t = np.arange(2 * RATE) / RATE
    tone = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 440 * t)
    audio[RATE : 3 * RATE] = tone
    audio[4 * RATE : 6 * RATE] = tone
    wav = wav_path(paths, session, phase)
    wav.parent.mkdir(parents=True, exist_ok=True)
    write_wav(wav, audio, RATE)
    key = f"{session}/{phase}"
    request = InferenceRequest(key, wav, SECONDS)
    times = np.arange(0, SECONDS, 0.032) + 0.016
    voiced = ((times > 1) & (times < 3)) | ((times > 4) & (times < 6))
    silero = InferenceResult(key, {"speech": FrameScores(times, ("speech",), voiced * 1.0)})
    results = {
        "egemaps_lld": EgemapsLldAdapter("egemaps_lld").run([request])[0],
        "prosody": ProsodyAdapter("prosody").run([request])[0],
        "silero": silero,
    }
    for model, result in results.items():
        path = raw_path(paths, model, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_result(result, path)
    roles = role_events_path(paths, session, phase)
    roles.parent.mkdir(parents=True, exist_ok=True)
    write_events(events, roles)
    lanes = paths.audio_session_dir(session) / "lanes" / f"{phase}.csv"
    lanes.parent.mkdir(parents=True, exist_ok=True)
    grid = np.arange(0, SECONDS, 0.1)
    pd.DataFrame({"time_s": grid, "fusion.gong.context": (grid < 0.5) * 1}).to_csv(
        lanes, index=False
    )


class TestPieces(unittest.TestCase):
    def test_utterances_bridge_short_clean_pauses_only(self):
        core = np.zeros(200, dtype=bool)
        for a, b in ((0, 20), (30, 50), (60, 80), (130, 150), (160, 165)):
            core[a:b] = True
        blocked = np.zeros(200, dtype=bool)
        blocked[55] = True
        ids = mother.utterance_ids(core, blocked)
        self.assertEqual(ids[25], 0)  # 0.1 s clean pause bridged
        self.assertEqual(ids[55], -1)  # the baby in the pause splits
        self.assertEqual(ids[70], 1)
        self.assertEqual(ids[135], 2)  # 0.5 s pause splits
        self.assertEqual(ids[162], 2)
        self.assertEqual(ids.max(), 2)

    def test_at_times(self):
        out = mother.at_times(
            np.array([0.0, 1.0, 5.0]), np.array([0.001, 1.002]), np.array([1.0, 2.0]), 0.01
        )
        np.testing.assert_array_equal(out, [1.0, 2.0, np.nan])
        self.assertTrue(
            np.isnan(mother.at_times(np.zeros(2), np.array([]), np.array([]), 0.1)).all()
        )

    def test_unsupported_functionals_are_nan(self):
        values = {
            "F1frequency_sma3nz_amean": 5.0,
            "slopeUV0-500_sma3nz_amean": 1.0,
            "loudness_sma3_amean": 2.0,
        }
        out = mother.mask_functionals(values, voiced=5, unvoiced=0)
        self.assertTrue(np.isnan(out["F1frequency_sma3nz_amean"]))
        self.assertTrue(np.isnan(out["slopeUV0-500_sma3nz_amean"]))
        self.assertEqual(out["loudness_sma3_amean"], 2.0)
        self.assertEqual(mother.mask_functionals(values, voiced=50, unvoiced=3), values)

    def test_zero_length_or_slope_means_no_segment(self):
        values = {
            "MeanVoicedSegmentLengthSec": 0.0,
            "loudness_sma3_meanRisingSlope": 0.0,
            "VoicedSegmentsPerSec": 0.0,
        }
        out = mother.mask_functionals(values, voiced=50, unvoiced=3)
        self.assertTrue(np.isnan(out["MeanVoicedSegmentLengthSec"]))
        self.assertTrue(np.isnan(out["loudness_sma3_meanRisingSlope"]))
        self.assertEqual(out["VoicedSegmentsPerSec"], 0.0)

    def test_units_of_derived_functionals(self):
        table, name = "utterances.csv", "F0semitoneFrom27.5Hz_sma3nz"
        self.assertEqual(describe(table, f"{name}_stddevNorm")[1], "-")
        self.assertEqual(describe(table, f"{name}_meanRisingSlope")[1], "félhang/s")
        self.assertEqual(describe(table, f"{name}_amean")[1], "félhang")

    def test_unknown_column_is_an_error(self):
        with self.assertRaises(KeyError):
            describe("frames", "nonsense")


class TestPackage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.paths = DatasetPaths(cls.root / "raw", cls.root / "processed")
        play = [
            event(0.0, 3.2, "mother", "FEM", 0.8),
            event(4.0, 6.0, "mother", "FEM", 0.6),
            event(5.0, 6.0, "baby", "baby"),
            event(7.0, 7.5, "other", "FEM_uncertain"),
        ]
        write_phase(cls.paths, "100", "play", play)
        write_phase(cls.paths, "100", "reunion", [event(6.5, 7.0, "baby", "baby")])
        stale = cls.paths.audio_dir / mother.PACKAGE_DIR / "frames" / "999.csv.gz"
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b"")
        cls.failed = mother.build_package(cls.paths, ["100", "200"])
        cls.out = cls.paths.audio_dir / mother.PACKAGE_DIR

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_frames_and_masks(self):
        frames = pd.read_csv(self.out / "frames" / "100.csv.gz")
        self.assertEqual(set(frames.phase), {"play", "reunion"})
        play = frames[frames.phase == "play"]
        self.assertTrue((play[play.baby == 1].mother_clean == 0).all())
        self.assertTrue((play[play.gong == 1].mother_clean == 0).all())
        self.assertEqual(int(play[play.uncertain_female == 1].other.min()), 1)
        self.assertAlmostEqual(play.mother.sum() * 0.01, 5.2, delta=0.05)
        self.assertEqual(sorted(play.utterance.unique()), [-1, 0, 1])
        self.assertTrue(np.isnan(play[play.voiced == 0][F0_LLD]).all())
        self.assertFalse((self.out / "frames" / "999.csv.gz").exists())

    def test_utterances_and_functionals(self):
        utterances = pd.read_csv(self.out / "tables" / "utterances.csv")
        self.assertEqual(len(utterances), 2)
        self.assertEqual(
            sum("_sma3" in c or "Sec" in c or "Segment" in c or "dBp" in c for c in utterances), 88
        )
        self.assertTrue((utterances.f0_disagreement_st < 0.5).all())
        self.assertAlmostEqual(utterances.praat_f0_median_hz[0], 220, delta=3)
        phases = pd.read_csv(self.out / "tables" / "phase_functionals.csv").set_index("phase")
        self.assertAlmostEqual(phases.praat_f0_median_hz["play"], 220, delta=3)
        self.assertAlmostEqual(phases.baby_overlap_s["play"], 1.0, delta=0.02)
        # No mother in the reunion: amounts are 0, measurements are missing, not 0.
        self.assertEqual(phases.n_utterances["reunion"], 0)
        self.assertTrue(np.isnan(phases[f"{F0_LLD}.voiced.mean"]["reunion"]))
        sessions = pd.read_csv(self.out / "tables" / "session_functionals.csv")
        self.assertEqual(list(sessions.phases), ["play+reunion"])

    def test_docs_cover_every_column_with_relative_links(self):
        with (self.out / "dictionary.csv").open(encoding="utf-8") as handle:
            described = {(r["file"], r["column"]) for r in csv.DictReader(handle)}
        for path, key in (
            ("tables/utterances.csv", "tables/utterances.csv"),
            ("tables/phase_functionals.csv", "tables/phase_functionals.csv"),
            ("tables/session_functionals.csv", "tables/session_functionals.csv"),
            ("frames/100.csv.gz", "frames/<session>.csv.gz"),
        ):
            for column in pd.read_csv(self.out / path, nrows=0).columns:
                self.assertIn((key, column), described)
        for doc in ("README.md", "docs/features.md"):
            text = (self.out / doc).read_text(encoding="utf-8")
            self.assertNotIn(str(self.root), text)
            for link in re.findall(r"\]\(([^)]+)\)", text):
                if not link.startswith("https://"):
                    self.assertTrue((self.out / doc).parent.joinpath(link).exists(), link)
        self.assertIn("200/play", (self.out / "README.md").read_text(encoding="utf-8"))

    def test_missing_inputs_are_reported(self):
        self.assertEqual([f.split(":")[0] for f in self.failed], ["200/play", "200/reunion"])

    def test_zip_and_cli(self):
        processed = self.root / "cli"
        paths = DatasetPaths(self.root / "raw", processed)
        write_phase(paths, "300", "play", [event(1.0, 3.0, "mother", "FEM")])
        write_phase(paths, "300", "reunion", [event(1.0, 3.0, "mother", "FEM")])
        target = self.root / "package.zip"
        args = ["--raw-dir", str(self.root / "raw"), "--processed-dir", str(processed)]
        code = main([*args, "audio", "mother", "--session-id", "300", "--zip", str(target)])
        self.assertEqual(code, 0)
        names = zipfile.ZipFile(target).namelist()
        self.assertIn("mother_prosody/README.md", names)
        self.assertIn("mother_prosody/frames/300.csv.gz", names)


if __name__ == "__main__":
    unittest.main()

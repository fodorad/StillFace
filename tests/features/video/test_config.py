"""Tests of the video configuration."""

import unittest
from dataclasses import replace

from stillface.features.video.config import GridConfig, VideoConfig, load_video_config


def config_with(**grid: object) -> VideoConfig:
    """Default config with a pose model table and the given grid settings."""
    return VideoConfig(grid=replace(GridConfig(), **grid), models={"pose": {"batch": 1}})


class TestSectionHash(unittest.TestCase):
    def test_adding_a_denser_level_keeps_the_hash(self) -> None:
        base = config_with()
        denser = config_with(levels={**GridConfig().levels, "30hz": 30.0})
        self.assertEqual(base.section_hash("pose"), denser.section_hash("pose"))

    def test_the_anchor_rate_changes_the_hash(self) -> None:
        base = config_with()
        anchors = config_with(levels={**GridConfig().levels, "0.5hz": 1.0})
        self.assertNotEqual(base.section_hash("pose"), anchors.section_hash("pose"))

    def test_the_duplicate_test_changes_the_hash(self) -> None:
        self.assertNotEqual(
            config_with().section_hash("pose"),
            config_with(duplicate_size=(32, 18)).section_hash("pose"),
        )

    def test_the_model_table_changes_only_its_own_step(self) -> None:
        base, changed = config_with(), VideoConfig(models={"pose": {"batch": 2}})
        self.assertNotEqual(base.section_hash("pose"), changed.section_hash("pose"))
        self.assertEqual(base.section_hash("faces"), changed.section_hash("faces"))

    def test_the_shipped_config_hashes_every_step(self) -> None:
        config = load_video_config()
        hashes = {step: config.section_hash(step) for step in config.models}
        self.assertTrue(all(len(h) == 16 for h in hashes.values()))


if __name__ == "__main__":
    unittest.main()

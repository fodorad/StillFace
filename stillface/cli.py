"""Command line interface.

``stillface prepare <sync|cut|thumbnails|check-missing>`` runs the data preparation,
``stillface features heads`` the head and role pilot of the gaze extraction and
``stillface features gaze`` the gaze extraction itself and ``stillface audio …`` the audio
pipeline.
"""

import argparse
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

from stillface.config import DatasetPaths
from stillface.constants import CAMERAS, PHASES
from stillface.data_preparation.cut import cut, cut_all
from stillface.data_preparation.metadata import load_metadata, missing_recordings, phase_windows
from stillface.data_preparation.sync import sync, sync_all
from stillface.data_preparation.thumbnails import generate_thumbnails
from stillface.features.audio.cli import add_audio_parser, run_audio
from stillface.features.gaze.config import DEFAULT_CONFIG_PATH, load_gaze_config
from stillface.features.gaze.estimator import GazeEstimator
from stillface.features.gaze.heads import HeadTracker
from stillface.features.gaze.pilot import run_heads
from stillface.features.gaze.pipeline import run_gaze
from stillface.features.video.cli import add_video_parser, run_video

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(prog="stillface", description="StillFace analysis toolkit")
    parser.add_argument("--raw-dir", type=Path, help="Original dataset (default: data/DB/...)")
    parser.add_argument(
        "--processed-dir", type=Path, help="Derived data (default: data/DB_PROCESSED/...)"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    groups = parser.add_subparsers(dest="group", required=True)

    prepare = groups.add_parser("prepare", help="Data preparation").add_subparsers(
        dest="command", required=True
    )
    for name, help_text in (("sync", "Synchronize cameras"), ("cut", "Cut phases")):
        step = prepare.add_parser(name, help=help_text)
        step.add_argument("--session-id", help="Single session; all pending sessions if omitted")
        step.add_argument("--visualize", action="store_true", help="Write stacked overview videos")
    thumbs = prepare.add_parser("thumbnails", help="Generate session thumbnails")
    thumbs.add_argument("--session-id", help="Single session; all sessions if omitted")
    prepare.add_parser("check-missing", help="Report recordings flagged as missing")

    features = groups.add_parser("features", help="Feature extraction").add_subparsers(
        dest="command", required=True
    )
    for name, help_text in (
        ("heads", "Head detection, roles and overlays (no gaze model)"),
        ("gaze", "Gaze extraction"),
    ):
        step = features.add_parser(name, help=help_text)
        step.add_argument("--session-id", nargs="+", required=True, help="Sessions to process")
        step.add_argument("--camera", nargs="+", choices=CAMERAS, default=list(CAMERAS))
        step.add_argument("--phase", nargs="+", choices=PHASES, default=list(PHASES))
        step.add_argument("--no-overlay", action="store_true", help="Skip the overlay videos")
        step.add_argument("--overwrite", action="store_true", help="Recompute existing outputs")
        step.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Gaze config")
    add_audio_parser(groups)
    add_video_parser(groups)
    return parser


def _exordium_head_tracker(paths: DatasetPaths) -> HeadTracker:
    """Build the head tracker used on real data, the same for every camera.

    Two detectors run on every clip: Grounding DINO prompted with "a human head." finds the
    heads of both participants in any pose, the YOLO11 face detector adds precise face
    boxes; their tracks are fused into one track per head.
    """
    from stillface.features.gaze.exordium_heads import ExordiumHeadTracker
    from stillface.features.gaze.fusion import FusedHeadTracker
    from stillface.features.gaze.gdino_heads import GroundingDinoHeadTracker

    cache = paths.processed_dir / "cache" / "grounding_dino"
    return FusedHeadTracker(
        GroundingDinoHeadTracker(cache_dir=cache), ExordiumHeadTracker(device_id=0)
    )


def _gaze_estimator(variant: str) -> GazeEstimator:
    """Build the Gaze-LLE estimator of a model variant."""
    raise RuntimeError(
        "The Gaze-LLE adapter is not available yet: it needs the exordium Gaze-LLE wrapper"
    )


def main(
    argv: Sequence[str] | None = None,
    head_tracker_factory: Callable[[DatasetPaths], HeadTracker] = _exordium_head_tracker,
    gaze_estimator_factory: Callable[[str], GazeEstimator] = _gaze_estimator,
) -> int:
    """Run the command line interface.

    Args:
        argv: Arguments, ``sys.argv[1:]`` if None.
        head_tracker_factory: Builds the head tracker from the dataset paths (for its cache);
            replaceable so
            the command can run without exordium models.
        gaze_estimator_factory: Builds the gaze estimator for a model variant, for
            ``features gaze``; replaceable for the same reason.

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    defaults = DatasetPaths.default()
    paths = DatasetPaths(
        args.raw_dir or defaults.raw_dir, args.processed_dir or defaults.processed_dir
    )

    if args.group == "audio":
        return run_audio(args, paths)
    if args.group == "video":
        return run_video(args, paths)
    if args.group == "features":
        config = load_gaze_config(args.config)
        tracker = head_tracker_factory(paths)
        estimator = gaze_estimator_factory(config.model_variant) if args.command == "gaze" else None
        for session_id in args.session_id:
            options = dict(overlay=not args.no_overlay, overwrite=args.overwrite)
            if estimator is None:
                run_heads(paths, session_id, tracker, config, args.camera, args.phase, **options)
            else:
                run_gaze(
                    paths,
                    session_id,
                    tracker,
                    estimator,
                    config,
                    args.camera,
                    args.phase,
                    **options,
                )
    elif args.command == "sync":
        if args.session_id:
            sync(paths, args.session_id, args.visualize)
        else:
            sync_all(paths, args.visualize)
    elif args.command == "cut":
        if args.session_id:
            windows = phase_windows(load_metadata(paths.metadata_path), args.session_id)
            cut(paths, args.session_id, windows, args.visualize)
        else:
            cut_all(paths, args.visualize)
    elif args.command == "thumbnails":
        generate_thumbnails(paths, [args.session_id] if args.session_id else None)
    elif args.command == "check-missing":
        report = missing_recordings(load_metadata(paths.metadata_path))
        out = paths.processed_dir / "missing_files_report.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(out, index=False)
        logger.info("Wrote %d missing recordings to %s", len(report), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

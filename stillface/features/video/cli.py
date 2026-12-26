"""``stillface video …`` subcommands: the resumable run, its status and pause control."""

import argparse
import logging
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast

from stillface.config import DatasetPaths
from stillface.features.run_record import current_git_sha
from stillface.features.video.config import DEFAULT_CONFIG_PATH, VideoConfig, load_video_config
from stillface.features.video.extract import (
    DONE,
    PAUSED,
    Extractor,
    camera_setup,
    session_order,
)
from stillface.features.video.frames import NATIVE, FrameSource, discover_clips
from stillface.features.video.models import FrameModel
from stillface.features.video.store import PAUSE_FILE, Manifest, SessionStore

logger = logging.getLogger(__name__)

ModelsFactory = Callable[[VideoConfig], Sequence[FrameModel]]
"""Builds the model steps from the config (the real adapters, or fakes in tests)."""

SourceFactory = Callable[[], FrameSource]
"""Builds the frame decoder."""


def add_video_parser(groups: argparse._SubParsersAction) -> None:
    """Register the ``video`` command group.

    Args:
        groups: Sub-parser collection of the top-level parser.
    """
    video = groups.add_parser("video", help="Gaze, head pose and VFOA extraction").add_subparsers(
        dest="command", required=True
    )
    for name, text in (
        ("run", "Resumable extraction at one level"),
        ("status", "Progress per level"),
        ("derive", "Rebuild the derived signal tables of the sessions done at a level"),
    ):
        command = video.add_parser(name, help=text)
        command.add_argument("--level", default="2hz", help="2hz, 10hz or native")
        command.add_argument("--session-id", nargs="+", help="Sessions; all analysed if omitted")
        command.add_argument(
            "--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Video config"
        )
        command.add_argument("--steps", nargs="+", help="Only these model steps (default: all)")
    page = video.add_parser("page", help="PaGE gaze on the heads of a finished extraction")
    page.add_argument("--level", default=NATIVE, help="Level finished in --pose-root")
    page.add_argument("--session-id", nargs="+", help="Sessions; all analysed if omitted")
    page.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Video config")
    page.add_argument(
        "--pose-root",
        type=Path,
        required=True,
        help="Video output folder with the finished pose (only read); --processed-dir must differ",
    )
    supervise = video.add_parser("supervise", help="Run, and restart the run after any crash")
    supervise.add_argument("--level", default="2hz", help="2hz, 10hz or native")
    supervise.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Video config")
    supervise.add_argument("--wait", type=float, default=120.0, help="Seconds before a restart")
    supervise.add_argument("--max-restarts", type=int, default=200, help="Give up after this many")
    video.add_parser("pause", help="Ask the running extraction to stop after its chunk")
    video.add_parser("resume", help="Remove the pause request")


def analysed_sessions(paths: DatasetPaths, column: str) -> list[str]:
    """Sessions flagged for analysis in the metadata (all session folders if no metadata).

    Args:
        paths: Dataset locations.
        column: Metadata flag column.

    Returns:
        Sorted session ids.
    """
    from stillface.features.audio.inventory import analysis_flags, session_ids

    sessions = session_ids(paths)
    if not paths.metadata_path.exists():
        return sessions
    from stillface.data_preparation.metadata import load_metadata

    flags = analysis_flags(load_metadata(paths.metadata_path), column)
    return [s for s in sessions if flags.get(s, False)]


def ordered_sessions(
    paths: DatasetPaths, config: VideoConfig, sessions: Sequence[str] | None
) -> list[str]:
    """Explicit sessions as given, else every analysed session in the stratified order."""
    if sessions:
        return list(sessions)
    chosen = analysed_sessions(paths, config.run.analysis_column)
    setups = {
        sid: camera_setup(discover_clips(paths, sid, config.run.skip_baseline_cameras))
        for sid in chosen
    }
    return session_order(setups, config.run.first_sessions, config.run.order_seed)


def status_rows(video_root: Path, sessions: Sequence[str], level: str) -> list[dict[str, object]]:
    """Per-session state at a level, from the manifests and claims.

    Args:
        video_root: Video output root.
        sessions: Sessions in processing order.
        level: Level name.

    Returns:
        One row per session: ``session``, ``status`` (done / failed / running / pending),
        ``seconds``, ``unavailable``, ``errors``.
    """
    rows = []
    for sid in sessions:
        store = SessionStore(video_root, sid)
        manifest = Manifest.load(store.root / "manifest.json", sid)
        state = manifest.levels.get(level, {})
        status = state.get("status", "pending")
        if (store.root / "claim.json").exists():
            status = "running"
        rows.append(
            {
                "session": sid,
                "status": status,
                "seconds": state.get("seconds_total", state.get("seconds")),
                "unavailable": ",".join(state.get("unavailable", [])),
                "errors": len(manifest.errors),
            }
        )
    return rows


def summarize(rows: Sequence[dict[str, object]]) -> str:
    """One-line progress summary with an ETA from the finished sessions' durations."""
    counts: dict[str, int] = {}
    for row in rows:
        counts[str(row["status"])] = counts.get(str(row["status"]), 0) + 1
    seconds = [
        float(cast(float, r["seconds"])) for r in rows if r["status"] == DONE and r["seconds"]
    ]
    left = sum(r["status"] in ("pending", "failed", "running") for r in rows)
    eta = f", ETA {left * sum(seconds) / len(seconds) / 3600:.1f} h" if seconds else ""
    parts = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
    return f"{len(rows)} sessions: {parts}{eta}"


EXIT_PAUSED: int = 3
"""Exit code of a run stopped by a pause request."""


def supervise(
    args: argparse.Namespace,
    paths: DatasetPaths,
    launch: Callable[[list[str]], int] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> int:
    """Keep the extraction going: restart ``video run`` after a crash or an out-of-memory kill.

    The run itself is resumable, so a restart only loses the chunk in progress. The loop
    ends when a run finishes every session (exit 0), when it was paused (exit 3), or after
    ``--max-restarts`` restarts.

    Args:
        args: Parsed ``supervise`` arguments.
        paths: Dataset locations.
        launch: Runs one ``video run`` command line and returns its exit code (a subprocess
            by default; replaceable in tests).
        sleep: Waits between restarts (``time.sleep`` by default).

    Returns:
        The exit code of the last run.
    """
    import subprocess
    import sys
    import time

    command = [
        sys.executable,
        "-m",
        "stillface.cli",
        "--raw-dir",
        str(paths.raw_dir),
        "--processed-dir",
        str(paths.processed_dir),
        "video",
        "run",
        "--level",
        args.level,
        "--config",
        str(args.config),
    ]
    launch = launch or (lambda cmd: subprocess.run(cmd, check=False).returncode)
    sleep = sleep or time.sleep
    code = 1
    for attempt in range(args.max_restarts + 1):
        logger.info("Supervisor: starting run %d at %s", attempt + 1, args.level)
        code = launch(command)
        if code in (0, EXIT_PAUSED):
            logger.info("Supervisor: run ended with %d, stopping", code)
            return code
        if (paths.video_dir / PAUSE_FILE).exists():
            logger.info("Supervisor: pause requested, not restarting")
            return EXIT_PAUSED
        logger.warning("Supervisor: run exited with %d; restarting in %.0f s", code, args.wait)
        sleep(args.wait)
    logger.error("Supervisor: giving up after %d restarts", args.max_restarts)
    return code


def derive(paths: DatasetPaths, config: VideoConfig, sessions: Sequence[str], level: str) -> int:
    """Rebuild ``derived/signals_<level>.parquet`` of every session finished at a level.

    Returns:
        0, or 1 if a session failed (logged; the others are still written).
    """
    from stillface.features.video.signals import session_signals, write_session_signals

    failed = 0
    for sid in sessions:
        manifest = Manifest.load(SessionStore(paths.video_dir, sid).root / "manifest.json", sid)
        if manifest.levels.get(level, {}).get("status") != DONE:
            continue
        by_phase: dict[str, list[str]] = {}
        for clip in discover_clips(paths, sid, config.run.skip_baseline_cameras):
            by_phase.setdefault(clip.phase, []).append(clip.camera)
        try:
            table = session_signals(paths.video_dir, sid, by_phase, level, config)
            path = write_session_signals(paths.video_dir, sid, table, level)
            logger.info("%s: %d rows, %d signals -> %s", sid, len(table), table.shape[1], path)
        except Exception:  # noqa: BLE001 - one session must not stop the others
            logger.exception("Deriving %s failed", sid)
            failed += 1
    return 1 if failed else 0


def run_page(
    paths: DatasetPaths,
    pose_root: Path,
    config: VideoConfig,
    sessions: Sequence[str],
    level: str,
    models_factory: ModelsFactory,
    source: FrameSource,
) -> int:
    """Run the PaGE step in its own store on the head boxes of a finished extraction.

    Resumable like ``video run``. Every finished session gets ``derived/page_gaze_<level>.parquet``.

    Args:
        paths: Dataset locations; ``paths.video_dir`` is the PaGE store.
        pose_root: Video output root of the finished extraction (only read).
        config: Video configuration.
        sessions: Sessions to run.
        level: Level finished in ``pose_root``.
        models_factory: Builds the model steps.
        source: Frame decoder.

    Returns:
        0 when every session is done, 3 when paused, 1 otherwise.
    """
    from stillface.features.video.page import stage_session, write_gaze_table

    root = paths.video_dir
    if root.resolve() == pose_root.resolve():
        logger.error("The PaGE store must not be the finished extraction %s", pose_root)
        return 2
    config = replace(config, run=replace(config.run, disabled_steps=()))
    models = [m for m in models_factory(config) if m.name in ("pose", "page")]
    extractor = Extractor(paths, root, config, models, source, current_git_sha(Path.cwd()))
    pose = next(m for m in models if m.name == "pose")
    for sid in sessions:
        finished = Manifest.load(SessionStore(pose_root, sid).root / "manifest.json", sid)
        if finished.levels.get(level, {}).get("status") != DONE:
            logger.error("%s is not finished at %s in %s", sid, level, pose_root)
            return 2
        if not (pose.available() and finished.is_current("pose", extractor.identity(pose))):
            logger.error("%s: this environment would recompute the pose", sid)
            return 2
        stage_session(pose_root, root, sid)
    results = extractor.run(level, sessions)
    done = {r.session for r in results if r.status == DONE and not r.unavailable}
    for sid in sorted(done):
        store = SessionStore(root, sid)
        table = write_gaze_table(store, store.root / "derived" / f"page_gaze_{level}.parquet")
        logger.info("%s: %s", sid, table)
    if any(r.status == PAUSED for r in results):
        return EXIT_PAUSED
    return 0 if done == set(sessions) else 1


def run_video(
    args: argparse.Namespace,
    paths: DatasetPaths,
    models_factory: ModelsFactory | None = None,
    source_factory: SourceFactory | None = None,
) -> int:
    """Run a ``video`` subcommand.

    Args:
        args: Parsed arguments.
        paths: Dataset locations.
        models_factory: Builds the model steps; the real registry if None.
        source_factory: Builds the frame decoder; torchcodec if None.

    Returns:
        Process exit code: 0 when every session is done, 3 when paused, 1 otherwise.
    """
    root = paths.video_dir
    if args.command == "pause":
        root.mkdir(parents=True, exist_ok=True)
        (root / PAUSE_FILE).touch()
        logger.info("Pause requested: the run stops after its current chunk")
        return 0
    if args.command == "resume":
        (root / PAUSE_FILE).unlink(missing_ok=True)
        return 0
    if args.command == "supervise":
        return supervise(args, paths)
    config = load_video_config(args.config)
    if args.level != NATIVE and args.level not in config.grid.levels:
        logger.error("Unknown level %s", args.level)
        return 2
    sessions = ordered_sessions(paths, config, args.session_id)
    if args.command == "status":
        rows = status_rows(root, sessions, args.level)
        for row in rows:
            logger.info("%(session)s %(status)s %(seconds)s %(unavailable)s errors=%(errors)s", row)
        logger.info("%s at %s", summarize(rows), args.level)
        return 0
    if args.command == "derive":
        return derive(paths, config, sessions, args.level)
    if models_factory is None:
        from stillface.features.video.registry import build_models as models_factory
    if source_factory is None:
        from stillface.features.video.frames import TorchcodecSource as source_factory
    if args.command == "page":
        return run_page(
            paths, args.pose_root, config, sessions, args.level, models_factory, source_factory()
        )
    models = list(models_factory(config))
    if args.steps:
        models = [m for m in models if m.name in args.steps]
    extractor = Extractor(
        paths, root, config, models, source_factory(), git_sha=current_git_sha(Path.cwd())
    )
    results = extractor.run(args.level, sessions)
    statuses = {r.status for r in results}
    logger.info("Run finished: %s", summarize(status_rows(root, sessions, args.level)))
    if "paused" in statuses:
        return EXIT_PAUSED
    return 0 if statuses <= {DONE} else 1

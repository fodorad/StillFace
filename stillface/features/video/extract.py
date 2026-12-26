"""The resumable extraction: session by session, clip by clip, chunk by chunk.

For one session and level:

1. The session is claimed (several processes or machines never work on the same session).
2. Steps whose identity (model, weights, adapter version, config section) changed are
   retired to ``stale/`` together with every step that depends on them.
3. For every clip, the anchor steps run on the whole anchor grid first; then the level's
   canonical frames that any available step is missing are decoded chunk by chunk, and each
   step runs on the frames it is missing, reading the records of the steps it requires.
4. After every chunk the claim's heartbeat is refreshed and a pause request is honoured.
5. The session is marked done for the level (with the steps that were unavailable), and the
   optional ``after_session`` hook (the derived layer) runs.

A failing clip is recorded and the next clip runs; the session is then marked failed and the
next run retries only what is missing.
"""

import logging
import platform
import random
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from stillface.config import DatasetPaths
from stillface.features.video.config import VideoConfig
from stillface.features.video.frames import (
    Clip,
    FrameMap,
    FrameSource,
    build_frame_map,
    discover_clips,
    load_frame_map,
    save_frame_map,
    warm_file_cache,
)
from stillface.features.video.models import ChunkContext, FrameModel, Record, dependency_order
from stillface.features.video.store import (
    Claim,
    Manifest,
    SessionStore,
    free_gb,
    pause_requested,
)

logger = logging.getLogger(__name__)

DONE: str = "done"
"""Session status: finished."""
FAILED: str = "failed"
"""Session status: a step failed."""
BUSY: str = "busy"
"""Session status: locked by another run."""
PAUSED: str = "paused"
"""Session status: a pause was requested."""
NO_SPACE: str = "no_space"
"""Session status: not enough free disk space."""

SETUPS: dict[frozenset[str], str] = {
    frozenset({"mother", "baby", "window", "door"}): "4cam",
    frozenset({"mother", "baby", "window"}): "no_door",
    frozenset({"window"}): "window_only",
    frozenset({"mother", "baby"}): "close_only",
}
"""Camera setup strata of the session order."""


def camera_setup(clips: Sequence[Clip]) -> str:
    """Stratum of a session from the cameras of its clips (split windows count as window)."""
    cameras = frozenset("window" if c.camera.startswith("window") else c.camera for c in clips)
    return SETUPS.get(cameras, "other")


def session_order(setups: dict[str, str], first: Sequence[str], seed: int) -> list[str]:
    """Processing order: ``first`` sessions, then the strata shuffled and interleaved.

    Interleaving round-robin over the shuffled strata makes every prefix of the order a
    roughly stratified sample of the camera setups.

    Args:
        setups: Session id mapped to its camera setup.
        first: Sessions processed first (if present).
        seed: Shuffle seed.

    Returns:
        Every session of ``setups`` exactly once.
    """
    rng = random.Random(seed)
    head = [s for s in first if s in setups]
    strata: dict[str, list[str]] = {}
    for sid in sorted(setups):
        if sid not in head:
            strata.setdefault(setups[sid], []).append(sid)
    queues = []
    for name in sorted(strata):
        members = strata[name]
        rng.shuffle(members)
        queues.append(members)
    order = list(head)
    while any(queues):
        for queue in queues:
            if queue:
                order.append(queue.pop(0))
    return order


@dataclass
class _StepCache:
    """Records of one step and clip, loaded once and extended as chunks are written."""

    store: SessionStore
    step: str
    clip_key: str
    records: dict[int, Record] | None = None

    def get(self, frames: Sequence[int]) -> list[Record]:
        if self.records is None:
            table = self.store.read(self.step, self.clip_key)
            self.records = {}
            for row in table.to_dict("records"):
                index = int(row.pop("frame_idx"))
                self.records[index] = row
        return [self.records[f] for f in frames]

    def add(self, frames: Sequence[int], records: Sequence[Record]) -> None:
        if self.records is not None:
            self.records.update(zip(frames, records, strict=True))


@dataclass
class SessionResult:
    """Outcome of one session run.

    Attributes:
        session: Session id.
        status: One of done, failed, busy, paused, no_space.
        computed: Frames computed per step in this run.
        unavailable: Steps that could not run.
        seconds: Wall time.
    """

    session: str
    status: str
    computed: dict[str, int] = field(default_factory=dict)
    unavailable: list[str] = field(default_factory=list)
    seconds: float = 0.0


class Extractor:
    """Runs model steps over sessions, resumably.

    Attributes:
        paths: Dataset locations.
        video_root: Output root (``DB_PROCESSED/<dataset>/video``).
        config: Video configuration.
        models: Model steps.
        source: Frame decoder.
        git_sha: Code version recorded with each finished level.
        after_session: Called with the session id after it finished a level (the derived
            layer).
    """

    def __init__(
        self,
        paths: DatasetPaths,
        video_root: Path,
        config: VideoConfig,
        models: Sequence[FrameModel],
        source: FrameSource,
        git_sha: str | None = None,
        after_session: Callable[[str], None] | None = None,
    ) -> None:
        self.paths = paths
        self.video_root = video_root
        self.config = config
        self.models = dependency_order(list(models))
        self.source = source
        self.git_sha = git_sha
        self.after_session = after_session
        self._cpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cpu-step")

    def identity(self, model: FrameModel) -> dict[str, Any]:
        """A step's identity including its config section hash."""
        return {**model.identity, "config": self.config.section_hash(model.name)}

    def clips(self, session: str) -> list[Clip]:
        """Clips processed for a session."""
        return discover_clips(self.paths, session, self.config.run.skip_baseline_cameras)

    def run(self, level: str, sessions: Sequence[str]) -> list[SessionResult]:
        """Process sessions in order until all are done, a pause is requested or space runs out.

        Args:
            level: Level name or ``native``.
            sessions: Sessions in processing order.

        Sessions that failed are retried once at the end of the pass (a transient error, such as
        a decoder hiccup or a step fixed while the run was going, should not wait for the next
        pass).

        Returns:
            One result per session attempt.
        """
        results = self._pass(level, sessions)
        stopped = results and results[-1].status in (PAUSED, NO_SPACE)
        failed = [r.session for r in results if r.status == FAILED]
        if failed and not stopped:
            logger.info("Retrying %d failed sessions: %s", len(failed), failed)
            results += self._pass(level, failed)
        return results

    def _pass(self, level: str, sessions: Sequence[str]) -> list[SessionResult]:
        results: list[SessionResult] = []
        for session in sessions:
            if pause_requested(self.video_root):
                logger.info("Pause requested: stopping before session %s", session)
                results.append(SessionResult(session, PAUSED))
                break
            space = free_gb(self.video_root)
            if space < self.config.run.disk_reserve_gb:
                logger.error(
                    "Only %.1f GB free (< %.1f GB reserve): stopping",
                    space,
                    self.config.run.disk_reserve_gb,
                )
                results.append(SessionResult(session, NO_SPACE))
                break
            result = self.run_session(session, level)
            results.append(result)
            if result.status == PAUSED:
                break
        return results

    def is_complete(self, session: str, level: str) -> bool:
        """Whether a session needs no work at a level with the current models."""
        store = SessionStore(self.video_root, session)
        manifest = Manifest.load(store.root / "manifest.json", session)
        state = manifest.levels.get(level)
        if state is None or state.get("status") != DONE:
            return False
        if any(not manifest.is_current(m.name, self.identity(m)) for m in self.models):
            return False
        if any(m.available() and m.name not in manifest.steps for m in self.models):
            return False  # a step enabled after the session was finished
        return not any(
            m.name in state.get("unavailable", []) and m.available() for m in self.models
        )

    def run_session(self, session: str, level: str) -> SessionResult:
        """Bring one session to a level (see the module docstring)."""
        start = time.time()
        if self.is_complete(session, level):
            return SessionResult(session, DONE)
        store = SessionStore(self.video_root, session)
        claim = Claim.acquire(store.root / "claim.json", self.config.run.claim_stale_s)
        if claim is None:
            logger.info("Session %s is being processed elsewhere", session)
            return SessionResult(session, BUSY)
        try:
            return self._run_claimed(session, level, store, claim, start)
        finally:
            claim.release()

    def _run_claimed(
        self, session: str, level: str, store: SessionStore, claim: Claim, start: float
    ) -> SessionResult:
        manifest_path = store.root / "manifest.json"
        manifest = Manifest.load(manifest_path, session)
        self._retire_outdated(store, manifest)
        runnable, unavailable = self._runnable()
        if level in manifest.levels:  # an interrupted run must not look finished
            manifest.levels[level]["status"] = "pending"
        manifest.save(manifest_path)
        result = SessionResult(session, DONE, unavailable=unavailable)
        failed = False
        clips = self.clips(session)
        for position, clip in enumerate(clips):
            if position + 1 < len(clips):  # read the next clip from the (slow, USB) disk meanwhile
                threading.Thread(
                    target=_warm, args=(clips[position + 1].path,), daemon=True
                ).start()
            try:
                status = self._run_clip(store, clip, level, runnable, claim, result)
            except Exception as error:  # noqa: BLE001 - isolate one clip, keep the run going
                logger.exception("Session %s clip %s failed", session, clip.key)
                manifest.add_error(f"{level}/{clip.key}", error)
                failed = True
                continue
            if status == PAUSED:
                manifest.save(manifest_path)
                result.status = PAUSED
                return result
        result.seconds = time.time() - start
        result.status = FAILED if failed else DONE
        earlier = float(manifest.levels.get(level, {}).get("seconds_total", 0.0))
        manifest.levels[level] = {
            "status": result.status,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seconds": round(result.seconds, 1),
            "seconds_total": round(earlier + result.seconds, 1),
            "git_sha": self.git_sha,
            "platform": f"{platform.system()} {platform.machine()}",
            "unavailable": unavailable,
        }
        manifest.unavailable[level] = unavailable
        manifest.save(manifest_path)
        logger.info(
            "Session %s %s at %s in %.0f s: %s",
            session,
            result.status,
            level,
            result.seconds,
            result.computed,
        )
        if result.status == DONE and self.after_session is not None:
            self.after_session(session)
        return result

    def _retire_outdated(self, store: SessionStore, manifest: Manifest) -> None:
        outdated = {
            m.name for m in self.models if not manifest.is_current(m.name, self.identity(m))
        }
        changed = True
        while changed:
            changed = False
            for model in self.models:
                if model.name not in outdated and outdated.intersection(model.requires):
                    outdated.add(model.name)
                    changed = True
        for model in self.models:
            if model.name in outdated:
                store.retire(model.name)
            if model.available():
                manifest.record_identity(model.name, self.identity(model))

    def _runnable(self) -> tuple[list[FrameModel], list[str]]:
        runnable: list[FrameModel] = []
        unavailable: list[str] = []
        for model in self.models:
            if model.available() and not unavailable_inputs(model, unavailable):
                runnable.append(model)
            else:
                unavailable.append(model.name)
        return runnable, unavailable

    def _frame_map(self, store: SessionStore, clip: Clip) -> FrameMap:
        path = store.frames_path(clip.key)
        if path.exists():
            return load_frame_map(path)
        frame_map = build_frame_map(clip.path, self.config.grid, self.source)
        save_frame_map(frame_map, path)
        return frame_map

    def _run_clip(
        self,
        store: SessionStore,
        clip: Clip,
        level: str,
        models: list[FrameModel],
        claim: Claim,
        result: SessionResult,
    ) -> str:
        frame_map = self._frame_map(store, clip)
        anchor_frames = [
            int(f) for f in frame_map.level_frames(self.config.grid.anchor_level, self.config.grid)
        ]
        level_frames = [int(f) for f in frame_map.level_frames(level, self.config.grid)]
        caches = {m.name: _StepCache(store, m.name, clip.key) for m in models}
        anchors = [m for m in models if m.anchor]
        others = [m for m in models if not m.anchor]
        reader = _FrameReader(self.source, clip.path)
        for group, frames in ((anchors, anchor_frames), (others, level_frames)):
            missing = {m.name: sorted(set(frames) - store.done(m.name, clip.key)) for m in group}
            todo = sorted(set().union(*missing.values())) if missing else []
            size = self.config.run.chunk_frames
            for begin in range(0, len(todo), size):
                chunk = todo[begin : begin + size]
                decoded = dict(self.source.read(clip.path, chunk))
                reader.chunk = decoded
                pending: dict[str, tuple[Future, list[int]]] = {}

                def finish(name: str, frames_here: list[int], records: list[Record]) -> None:
                    if len(records) != len(frames_here):
                        got, want = len(records), len(frames_here)
                        raise RuntimeError(f"{name} returned {got} records for {want} frames")
                    store.write_part(name, clip.key, frames_here, records)
                    caches[name].add(frames_here, records)
                    result.computed[name] = result.computed.get(name, 0) + len(frames_here)

                for model in group:
                    wanted = set(missing[model.name])
                    frames_here = [f for f in chunk if f in wanted]
                    if not frames_here:
                        continue
                    for need in model.requires:  # a CPU step still running must finish first
                        if need in pending:
                            future, done_frames = pending.pop(need)
                            finish(need, done_frames, future.result())
                    context = ChunkContext(
                        clip=clip,
                        frames=frames_here,
                        inputs={need: caches[need].get(frames_here) for need in model.requires},
                        anchors=None
                        if model.anchor
                        else self._anchors(store, clip, anchor_frames, frames_here, caches),
                        frame_at=reader,
                    )
                    images = [decoded[f] for f in frames_here]
                    if getattr(model, "cpu_bound", False):
                        # CPU-only step: runs beside the GPU steps that follow (same output)
                        pending[model.name] = (
                            self._cpu.submit(model.run, images, context),
                            frames_here,
                        )
                    else:
                        finish(model.name, frames_here, model.run(images, context))
                for name, (future, done_frames) in pending.items():
                    finish(name, done_frames, future.result())
                claim.heartbeat()
                if pause_requested(self.video_root):
                    logger.info("Pause requested: stopping %s after frame %d", clip.key, chunk[-1])
                    return PAUSED
        return DONE

    def _anchors(
        self,
        store: SessionStore,
        clip: Clip,
        anchor_frames: list[int],
        frames: list[int],
        caches: dict[str, _StepCache],
    ) -> list[Record | None] | None:
        anchor_steps = [m.name for m in self.models if m.anchor and m.name in caches]
        if not anchor_steps or not anchor_frames:
            return None
        nearest = nearest_anchor(np.asarray(anchor_frames), np.asarray(frames))
        merged: list[Record | None] = []
        records = {step: caches[step].get(list(nearest)) for step in anchor_steps}
        for k, anchor in enumerate(nearest):
            row: Record = {"anchor_frame": int(anchor)}
            for step in anchor_steps:
                row.update({f"{step}.{key}": value for key, value in records[step][k].items()})
            merged.append(row)
        return merged


def unavailable_inputs(model: FrameModel, unavailable: Sequence[str]) -> list[str]:
    """Required steps of a model that cannot run."""
    return [need for need in model.requires if need in unavailable]


def nearest_anchor(anchors: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """The anchor at or before each frame, else the first anchor after it.

    Args:
        anchors: Ascending anchor frame indices (non-empty).
        frames: Frame indices.

    Returns:
        The chosen anchor of each frame.
    """
    position = np.searchsorted(anchors, frames, side="right") - 1
    return anchors[np.clip(position, 0, len(anchors) - 1)]


def _warm(path: Path) -> None:
    """Pull a clip into the operating system's file cache; failures only cost the speed-up."""
    try:
        warm_file_cache(path)
    except OSError as error:
        logger.debug("Could not pre-read %s: %s", path, error)


class _FrameReader:
    """Reads frames of one clip by index: from the current chunk, else decoded and cached."""

    def __init__(self, source: FrameSource, path: Path, cache_size: int = 8) -> None:
        self.source = source
        self.path = path
        self.chunk: dict[int, np.ndarray] = {}
        self.cache: dict[int, np.ndarray] = {}
        self.cache_size = cache_size

    def __call__(self, index: int) -> np.ndarray:
        if index in self.chunk:
            return self.chunk[index]
        if index not in self.cache:
            if len(self.cache) >= self.cache_size:
                self.cache.pop(next(iter(self.cache)))
            self.cache[index] = next(iter(self.source.read(self.path, [index])))[1]
        return self.cache[index]

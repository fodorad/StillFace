"""Mother-only prosody package for the play and reunion phases.

Three levels, each built from the one before:

1. **Frames** (10 ms): the 25 eGeMAPS low-level descriptors and Praat's F0, intensity and
   HNR of the whole phase, next to the estimated mother / baby / other masks.
2. **Utterances**: stretches of clean mother speech, each with the official 88 eGeMAPS
   functionals of its own audio.
3. **Phase and session**: statistics of the descriptors pooled over the utterance frames.
   These are not eGeMAPS functionals.

A measurement that does not exist is NaN, never 0: voice descriptors need voiced frames.
The still face and the baseline are left out, the mother is silent or not addressing the
baby there.
"""

import logging
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stillface.config import DatasetPaths
from stillface.features.audio.infer import load_raw
from stillface.features.audio.lanes import Event, read_events, runs
from stillface.features.audio.media import read_wav
from stillface.features.audio.mother_docs import write_docs
from stillface.features.audio.prepare import wav_path
from stillface.features.audio.prosody import F0_LLD
from stillface.features.audio.roles import role_events_path
from stillface.features.io import write_atomic
from stillface.features.run_record import installed_version

logger = logging.getLogger(__name__)

MOTHER_PHASES: tuple[str, ...] = ("play", "reunion")
"""Phases with mother speech addressed to the baby."""

PACKAGE_DIR: str = "mother_prosody"
"""Folder of the package inside the dataset-level audio folder."""

STEP_S: float = 0.01
"""Frame step of the package."""

SPEECH_THRESHOLD: float = 0.5
"""Silero speech probability from which a frame counts as speech."""

BRIDGE_S: float = 0.3
"""Longest pause inside one utterance."""

MIN_UTTERANCE_S: float = 0.1
"""Shorter speech runs are no utterance."""

MIN_UTTERANCE_VOICED: int = 20
"""Voiced frames an utterance needs for its voice functionals."""

MIN_POOL_FRAMES: int = 50
"""Frames a pooled statistic needs (0.5 s)."""

STATS: tuple[str, ...] = ("mean", "std", "p20", "p50", "p80")
"""Pooled statistics of every descriptor."""

MASKS: tuple[str, ...] = ("mother", "baby", "other", "uncertain_female", "gong", "speech")
"""Estimated masks of a frame."""


def at_times(
    times: np.ndarray, source: np.ndarray, values: np.ndarray, tolerance_s: float
) -> np.ndarray:
    """Value of the nearest source frame, NaN where none is within the tolerance.

    Args:
        times: Target times.
        source: Increasing source times.
        values: Source values, one per source time.
        tolerance_s: Largest accepted time difference.

    Returns:
        One value per target time.
    """
    if not len(source):
        return np.full(len(times), np.nan)
    right = np.clip(np.searchsorted(source, times), 0, len(source) - 1)
    left = np.clip(right - 1, 0, len(source) - 1)
    near = np.where(np.abs(source[left] - times) <= np.abs(source[right] - times), left, right)
    return np.where(np.abs(source[near] - times) <= tolerance_s + 1e-9, values[near], np.nan)


def inside(times: np.ndarray, events: Sequence[Event]) -> np.ndarray:
    """Frames whose centre lies inside any event."""
    mask = np.zeros(len(times), dtype=bool)
    for e in events:
        mask |= (times >= e.start_s) & (times < e.end_s)
    return mask


def utterance_ids(core: np.ndarray, blocked: np.ndarray) -> np.ndarray:
    """Number the utterances of a phase.

    Args:
        core: Frames of clean mother speech.
        blocked: Frames with the baby, another voice or the gong.

    Returns:
        Utterance index of every frame, -1 outside utterances. Pauses up to
        :data:`BRIDGE_S` without a blocked frame belong to the utterance.
    """
    spans: list[list[int]] = []
    for start, stop in runs(core):
        if (
            spans
            and (start - spans[-1][1]) * STEP_S <= BRIDGE_S + 1e-9
            and not blocked[spans[-1][1] : start].any()
        ):
            spans[-1][1] = stop
        else:
            spans.append([start, stop])
    ids = np.full(len(core), -1, dtype=int)
    kept = [(a, b) for a, b in spans if (b - a) * STEP_S >= MIN_UTTERANCE_S - 1e-9]
    for number, (start, stop) in enumerate(kept):
        ids[start:stop] = number
    return ids


def phase_frames(paths: DatasetPaths, session: str, phase: str) -> pd.DataFrame:
    """Frame table of one phase.

    Args:
        paths: Dataset locations.
        session: Session identifier.
        phase: Experiment phase.

    Returns:
        One row per 10 ms descriptor frame: time, masks, descriptors and Praat values.

    Raises:
        FileNotFoundError: If a pipeline output of the phase is missing.
    """
    key = f"{session}/{phase}"
    raw = {m: load_raw(paths, m, key) for m in ("egemaps_lld", "prosody", "silero")}
    missing = [m for m, r in raw.items() if r is None]
    found = {m: r for m, r in raw.items() if r is not None}
    roles_csv = role_events_path(paths, session, phase)
    lanes_csv = paths.audio_session_dir(session) / "lanes" / f"{phase}.csv"
    missing += [p.parent.name for p in (roles_csv, lanes_csv) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{key}: missing {', '.join(missing)}")

    lld = found["egemaps_lld"].frames["lld"]
    times = lld.times
    events = read_events(roles_csv)
    by_role = {r: [e for e in events if e.role == r] for r in ("mother", "baby", "other")}
    similarity = np.full(len(times), np.nan)
    for e in by_role["mother"]:
        similarity[inside(times, [e])] = e.confidence
    silero = found["silero"].frames["speech"]
    speech = np.interp(times, silero.times, silero.values[:, 0]) >= SPEECH_THRESHOLD
    lanes = pd.read_csv(lanes_csv)
    gong = np.zeros(len(times), dtype=bool)
    if "fusion.gong.context" in lanes:
        on = at_times(
            times, lanes["time_s"].to_numpy(), lanes["fusion.gong.context"].to_numpy(), 0.1
        )
        gong = np.nan_to_num(on) > 0.5

    table = pd.DataFrame({"phase": phase, "time_s": times})
    for role in ("mother", "baby", "other"):
        table[role] = inside(times, by_role[role])
    table["uncertain_female"] = inside(
        times, [e for e in by_role["other"] if e.label in ("FEM_uncertain", "FEM_unresolved")]
    )
    table["gong"] = gong
    table["speech"] = speech
    blocked = table["baby"] | table["other"] | table["gong"]
    table["mother_clean"] = table["mother"] & ~blocked
    table["similarity"] = similarity
    table["voiced"] = np.isfinite(lld.values[:, lld.names.index(F0_LLD)])
    table["utterance"] = utterance_ids(
        (table["mother_clean"] & table["speech"]).to_numpy(), blocked.to_numpy()
    )
    table = pd.concat([table, pd.DataFrame(lld.values, columns=list(lld.names))], axis=1)
    for group, column in (
        ("f0_adult", "praat_f0_hz"),
        ("intensity", "praat_intensity_db"),
        ("hnr", "praat_hnr_db"),
    ):
        frames = found["prosody"].frames[group]
        table[column] = at_times(times, frames.times, frames.values[:, 0], STEP_S)
    return table


def _median(values: pd.Series, least: int) -> float:
    kept = values.dropna()
    return float(kept.median()) if len(kept) >= least else float("nan")


def mask_functionals(values: dict[str, float], voiced: int, unvoiced: int) -> dict[str, float]:
    """NaN the functionals an utterance cannot support.

    Args:
        values: openSMILE functionals by name.
        voiced: Voiced frames of the utterance.
        unvoiced: Unvoiced frames of the utterance.

    Returns:
        The functionals; voice ones NaN under :data:`MIN_UTTERANCE_VOICED` voiced frames,
        unvoiced-segment ones NaN without an unvoiced frame. openSMILE writes 0 for a segment
        length or slope without any such segment (or a spread of only one): also NaN.
    """
    out = dict(values)
    for name, value in out.items():
        if value == 0 and ("SegmentLength" in name or name.endswith("Slope")):
            out[name] = float("nan")
        if "_sma3nz" not in name:
            continue
        unvoiced_only = "UV" in name
        if (unvoiced_only and unvoiced == 0) or (
            not unvoiced_only and voiced < MIN_UTTERANCE_VOICED
        ):
            out[name] = float("nan")
    return out


def utterance_rows(smile: Any, frames: pd.DataFrame, wav: Path) -> list[dict]:
    """One row per utterance of a phase.

    Args:
        smile: openSMILE eGeMAPS functionals extractor.
        frames: Frame table of the phase.
        wav: Audio of the phase.

    Returns:
        Bounds, quality values and the 88 eGeMAPS functionals of every utterance.
    """
    samples, rate = read_wav(wav)
    phase = str(frames["phase"].iloc[0])
    rows = []
    for number, part in frames[frames["utterance"] >= 0].groupby("utterance"):
        start = max(0.0, float(part["time_s"].iloc[0]) - STEP_S / 2)
        end = float(part["time_s"].iloc[-1]) + STEP_S / 2
        clip = samples[round(start * rate) : round(end * rate)]
        values = smile.process_signal(clip, rate).iloc[0].to_dict()
        voiced = int(part["voiced"].sum())
        praat = _median(part["praat_f0_hz"], MIN_UTTERANCE_VOICED)
        semitones = _median(part[F0_LLD], MIN_UTTERANCE_VOICED)
        smile_hz = 27.5 * 2 ** (semitones / 12)
        rows.append(
            {
                "phase": phase,
                "utterance": int(number),
                "start_s": round(start, 3),
                "end_s": round(end, 3),
                "dur_s": round(end - start, 3),
                "voiced_s": round(voiced * STEP_S, 3),
                "similarity_median": _median(part["similarity"], 1),
                "praat_f0_median_hz": praat,
                "f0_disagreement_st": abs(12 * np.log2(praat / smile_hz)),
                **mask_functionals(values, voiced, len(part) - voiced),
            }
        )
    return rows


def lld_subsets(name: str) -> tuple[str, ...]:
    """Frame subsets a descriptor is pooled over.

    Args:
        name: eGeMAPS low-level descriptor name.

    Returns:
        ``voiced`` for voice-only descriptors, ``all`` for loudness, both ``voiced`` and
        ``unvoiced`` for the spectral ones.
    """
    if name.endswith("sma3nz"):
        return ("voiced",)
    if name.startswith("Loudness"):
        return ("all",)
    return ("voiced", "unvoiced")


def pooled(frames: pd.DataFrame, descriptors: Sequence[str]) -> dict[str, float]:
    """Statistics of the mother's utterance frames of one or more phases.

    Args:
        frames: Frame tables, concatenated.
        descriptors: Names of the low-level descriptors.

    Returns:
        Amounts, timing, Praat summaries and ``<descriptor>.<subset>.<statistic>``.
    """
    speech = frames[frames["utterance"] >= 0]
    spans = speech.groupby(["phase", "utterance"])["time_s"].agg(["first", "last"])
    pauses = (spans["first"] - spans.groupby(level="phase")["last"].shift() - STEP_S).dropna()
    minutes = len(frames) * STEP_S / 60
    voiced = speech[speech["voiced"]]
    f0 = voiced["praat_f0_hz"].dropna()
    row = {
        "phase_s": round(len(frames) * STEP_S, 2),
        "mother_s": round(float(frames["mother"].sum()) * STEP_S, 2),
        "mother_clean_s": round(float(frames["mother_clean"].sum()) * STEP_S, 2),
        "baby_overlap_s": round(float((frames["mother"] & frames["baby"]).sum()) * STEP_S, 2),
        "similarity_median": _median(frames["similarity"], 1),
        "speech_s": round(len(speech) * STEP_S, 2),
        "voiced_s": round(len(voiced) * STEP_S, 2),
        "n_utterances": len(spans),
        "utterances_per_min": len(spans) / minutes,
        "utterance_dur_mean_s": float((spans["last"] - spans["first"] + STEP_S).mean()),
        "pause_median_s": float(pauses.median()),
        "voiced_fraction": len(voiced) / len(speech) if len(speech) else float("nan"),
        "praat_f0_median_hz": _median(f0, MIN_POOL_FRAMES),
        "praat_f0_range_st": float(12 * np.log2(f0.quantile(0.9) / f0.quantile(0.1)))
        if len(f0) >= MIN_POOL_FRAMES
        else float("nan"),
        "praat_intensity_db_median": _median(speech["praat_intensity_db"], MIN_POOL_FRAMES),
        "praat_hnr_db_median": _median(voiced["praat_hnr_db"], MIN_POOL_FRAMES),
    }
    subsets = {"all": speech, "voiced": voiced, "unvoiced": speech[~speech["voiced"]]}
    for name in descriptors:
        for subset in lld_subsets(name):
            values = subsets[subset][name].dropna().to_numpy()
            if len(values) >= MIN_POOL_FRAMES:
                stats = (values.mean(), values.std(), *np.percentile(values, [20, 50, 80]))
            else:
                stats = (np.nan,) * len(STATS)
            row.update(
                {f"{name}.{subset}.{s}": float(v) for s, v in zip(STATS, stats, strict=True)}
            )
    return row


def _write_csv(table: pd.DataFrame, path: Path) -> None:
    compression = {"method": "gzip", "mtime": 0} if path.suffix == ".gz" else None

    def write(tmp: Path) -> None:
        table.to_csv(tmp, index=False, float_format="%.6g", compression=compression)

    write_atomic(path, write)


def zip_package(folder: Path, target: Path) -> None:
    """Zip the package, skipping macOS metadata files.

    Args:
        folder: Package folder.
        target: Zip file; its entries start with the name of the package folder.
    """

    def write(tmp: Path) -> None:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(folder.rglob("*")):
                if path.is_file() and not path.name.startswith("."):
                    method = zipfile.ZIP_STORED if path.suffix == ".gz" else None
                    name = path.relative_to(folder.parent)
                    archive.write(path, name, compress_type=method)

    write_atomic(target, write)


def build_package(paths: DatasetPaths, sessions: Sequence[str]) -> list[str]:
    """Write the mother prosody package of the sessions.

    The package replaces an earlier one: it holds exactly the given sessions.

    Args:
        paths: Dataset locations.
        sessions: Session identifiers.

    Returns:
        One message per phase that could not be processed.
    """
    import opensmile

    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )
    out = paths.audio_dir / PACKAGE_DIR
    failed: list[str] = []
    utterances: list[dict] = []
    phase_rows: list[dict] = []
    session_rows: list[dict] = []
    written: set[Path] = set()
    for session in sessions:
        parts = []
        descriptors: list[str] = []
        for phase in MOTHER_PHASES:
            try:
                frames = phase_frames(paths, session, phase)
                rows = utterance_rows(smile, frames, wav_path(paths, session, phase))
            except FileNotFoundError as error:
                logger.error("%s", error)
                failed.append(f"{session}/{phase}: {error}")
                continue
            after = list(frames.columns)[list(frames.columns).index("utterance") + 1 :]
            descriptors = [c for c in after if not c.startswith("praat_")]
            utterances += [{"session": session, **r} for r in rows]
            phase_rows.append({"session": session, "phase": phase, **pooled(frames, descriptors)})
            parts.append(frames)
        if not parts:
            continue
        frames = pd.concat(parts, ignore_index=True)
        session_rows.append(
            {
                "session": session,
                "phases": "+".join(p["phase"].iloc[0] for p in parts),
                **pooled(frames, descriptors),
            }
        )
        flags = [*MASKS, "mother_clean", "voiced"]
        frames[flags] = frames[flags].astype(int)
        frames.insert(0, "session", session)
        path = out / "frames" / f"{session}.csv.gz"
        _write_csv(frames, path)
        written.add(path)
        logger.info("%s: %d frames", session, len(frames))
    for stale in set((out / "frames").glob("*.csv.gz")) - written:
        stale.unlink()
    tables = {
        "utterances.csv": pd.DataFrame(utterances),
        "phase_functionals.csv": pd.DataFrame(phase_rows),
        "session_functionals.csv": pd.DataFrame(session_rows),
    }
    for name, table in tables.items():
        _write_csv(table, out / "tables" / name)
    columns = {name: list(table.columns) for name, table in tables.items()}
    if written:
        columns["frames"] = list(pd.read_csv(sorted(written)[0], nrows=0).columns)
    disagreement = pd.Series([u["f0_disagreement_st"] for u in utterances], dtype=float).dropna()
    facts = {
        "sessions": len(session_rows),
        "speaking": sum(r["n_utterances"] > 0 for r in session_rows),
        "over2": f"{(disagreement > 2).mean():.1%}" if len(disagreement) else "-",
        "over7": f"{(disagreement > 7).mean():.1%}" if len(disagreement) else "-",
        "opensmile": installed_version("opensmile") or "?",
        "parselmouth": installed_version("praat-parselmouth") or "?",
    }
    write_docs(out, columns, facts, failed)
    return failed

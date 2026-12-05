"""Alibaba Cluster Trace 2018 (cluster-trace-v2018) loading and preprocessing."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
import tarfile
from typing import Any

import numpy as np
import pandas as pd

from memsim.config import AlibabaDataConfig

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_PROGRESS_ROW_INTERVAL = 25_000_000
_MAX_TRACKED_STEPS = 16_384
_MAX_DENSE_CELLS = 100_000_000

# Exact column order from alibaba/clusterdata cluster-trace-v2018/schema.csv
# (CSV files have no header row).
CONTAINER_META_COLUMNS: tuple[str, ...] = (
    "container_id",
    "machine_id",
    "time_stamp",
    "app_du",
    "status",
    "cpu_request",
    "cpu_limit",
    "mem_size",
)

CONTAINER_USAGE_COLUMNS: tuple[str, ...] = (
    "container_id",
    "machine_id",
    "time_stamp",
    "cpu_util_percent",
    "mem_util_percent",
    "cpi",
    "mem_gps",
    "mpki",
    "net_in",
    "net_out",
    "disk_io_percent",
)


def _is_tar_gz(path: Path) -> bool:
    """Return True if ``path`` points to a gzip-compressed tar archive."""
    lower = path.name.lower()
    return lower.endswith(".tar.gz") or lower.endswith(".tgz")


def _find_tar_csv_member(
    tar: tarfile.TarFile,
    expected_name: str | None = None,
) -> tarfile.TarInfo:
    """Locate the target CSV member in a tar archive without reading the whole stream upfront."""
    first_csv: tarfile.TarInfo | None = None
    first_file: tarfile.TarInfo | None = None
    while True:
        member = tar.next()
        if member is None:
            break
        if not member.isfile():
            continue
        member_basename = Path(member.name).name
        if expected_name is not None and member_basename == expected_name:
            return member
        if expected_name is None and member_basename.lower().endswith(".csv"):
            return member
        if first_csv is None and member_basename.lower().endswith(".csv"):
            first_csv = member
        if first_file is None:
            first_file = member

    chosen = first_csv or first_file
    if chosen is not None:
        return chosen
    raise FileNotFoundError(f"No CSV or regular file found inside tar archive {tar.name}")


def _iter_csv_chunks(
    path: Path,
    *,
    names: Sequence[str],
    usecols: Sequence[str],
    dtype: dict[str, Any],
    chunksize: int,
    expected_member_name: str | None = None,
) -> Iterator[pd.DataFrame]:
    """Stream CSV chunks from a plain ``.csv`` or directly from a ``.tar.gz`` archive."""
    read_kwargs: dict[str, Any] = {
        "header": None,
        "names": list(names),
        "usecols": list(usecols),
        "dtype": dtype,
        "chunksize": chunksize,
    }
    if _is_tar_gz(path):
        with tarfile.open(path, mode="r:gz") as tar:
            member = _find_tar_csv_member(tar, expected_name=expected_member_name)
            stream = tar.extractfile(member)
            if stream is None:
                raise FileNotFoundError(
                    f"Could not extract {member.name!r} from archive {path}"
                )
            with stream:
                with pd.read_csv(stream, **read_kwargs) as reader:
                    yield from reader
    else:
        with pd.read_csv(path, **read_kwargs) as reader:
            yield from reader


def _resolve_raw_source(
    in_dir: Path,
    stem: str,
    *,
    allow_root_fallback: bool,
) -> Path:
    """Find ``<stem>.csv`` or ``<stem>.tar.gz`` in ``in_dir``, then project root."""
    candidates: list[Path] = [
        in_dir / f"{stem}.csv",
        in_dir / f"{stem}.tar.gz",
    ]
    if allow_root_fallback:
        root_dirs: list[Path] = [Path.cwd().resolve()]
        project_root = _PROJECT_ROOT.resolve()
        if (
            Path.cwd().resolve() == project_root
            or in_dir.resolve() == (project_root / "data" / "raw").resolve()
        ):
            root_dirs.append(project_root)

        for root_dir in dict.fromkeys(root_dirs):
            candidates.append(root_dir / f"{stem}.csv")
            candidates.append(root_dir / f"{stem}.tar.gz")

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Missing {stem}.csv or {stem}.tar.gz (searched: {searched}). "
        "See scripts/download_alibaba.md for manual download instructions."
    )


def load_container_mem_sizes(
    meta_path: str | Path,
    chunksize: int = 500_000,
) -> dict[str, float]:
    """Read ``container_meta.csv`` (or ``.tar.gz``) in chunks and return ``container_id -> mem_size``.

    Alibaba's ``mem_size`` is normalized to ``[0, 100]`` for confidentiality
    (with sentinel values like ``-1`` for invalid records), so returned sizes
    are relative units rather than real MB.
    """
    path = Path(meta_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing container_meta file at {path}")

    mem_sizes: dict[str, float] = {}
    latest_ts: dict[str, int] = {}

    reader = _iter_csv_chunks(
        path,
        names=CONTAINER_META_COLUMNS,
        usecols=["container_id", "time_stamp", "mem_size"],
        dtype={"container_id": str},
        chunksize=chunksize,
        expected_member_name="container_meta.csv",
    )
    for chunk in reader:
        chunk["time_stamp"] = pd.to_numeric(chunk["time_stamp"], errors="coerce")
        chunk["mem_size"] = pd.to_numeric(chunk["mem_size"], errors="coerce")
        valid = chunk.dropna(subset=["container_id", "time_stamp", "mem_size"])
        valid = valid[valid["mem_size"] > 0.0]
        if valid.empty:
            continue

        # Keep latest valid metadata entry per container_id.
        valid = valid.sort_values("time_stamp").drop_duplicates(
            subset=["container_id"], keep="last"
        )
        for cid, ts, size in zip(
            valid["container_id"], valid["time_stamp"], valid["mem_size"]
        ):
            ts_int = int(ts)
            if cid not in latest_ts or ts_int >= latest_ts[cid]:
                latest_ts[cid] = ts_int
                mem_sizes[cid] = float(size)

    return mem_sizes


def _scan_usage_coverage(
    usage_path: Path,
    valid_containers: set[str],
    chunksize: int,
    *,
    step_seconds: int = 60,
    track_step_gaps: bool = False,
) -> tuple[int, int, dict[str, tuple[int, int]], dict[str, int] | None]:
    """First chunked pass: compute trace span, per-container spans, and origin-0 max gaps."""
    global_min: int | None = None
    global_max: int | None = None
    spans: dict[str, tuple[int, int]] = {}
    rows_seen = 0
    next_log_rows = _PROGRESS_ROW_INTERVAL
    int64_max = np.iinfo(np.int64).max
    int64_min = np.iinfo(np.int64).min

    track_gaps = track_step_gaps and len(valid_containers) <= 200_000
    ordered_valid: list[str] = []
    cid_to_idx: dict[str, int] = {}
    seen_bits: np.ndarray | None = None
    overflow: np.ndarray | None = None
    if track_gaps:
        ordered_valid = sorted(valid_containers)
        cid_to_idx = {cid: i for i, cid in enumerate(ordered_valid)}
        seen_bits = np.zeros((len(ordered_valid), _MAX_TRACKED_STEPS // 64), dtype=np.uint64)
        overflow = np.zeros(len(ordered_valid), dtype=bool)

    reader = _iter_csv_chunks(
        usage_path,
        names=CONTAINER_USAGE_COLUMNS,
        usecols=["container_id", "time_stamp", "mem_util_percent"],
        dtype={"container_id": str},
        chunksize=chunksize,
        expected_member_name="container_usage.csv",
    )
    for chunk in reader:
        rows_seen += len(chunk)
        if rows_seen >= next_log_rows:
            print(
                f"[alibaba] coverage scan: {rows_seen:,} rows processed ({len(spans):,} containers)...",
                flush=True,
            )
            next_log_rows += _PROGRESS_ROW_INTERVAL

        cids = chunk["container_id"]
        cid_mask = cids.isin(valid_containers)
        if not cid_mask.any():
            continue

        ts = chunk["time_stamp"]
        if not np.issubdtype(ts.dtype, np.number):
            ts = pd.to_numeric(ts, errors="coerce")
        mem = chunk["mem_util_percent"]
        if not np.issubdtype(mem.dtype, np.number):
            mem = pd.to_numeric(mem, errors="coerce")

        mask = (
            cid_mask
            & ts.notna()
            & mem.notna()
            & (ts >= 0)
            & (mem >= 0.0)
            & (mem <= 100.0)
        )
        if not mask.any():
            continue

        mask_arr = mask.to_numpy()
        ts_valid = ts.to_numpy()[mask_arr].astype(np.int64)
        cid_valid = cids.to_numpy()[mask_arr]

        c_min = int(ts_valid.min())
        c_max = int(ts_valid.max())
        global_min = c_min if global_min is None else min(global_min, c_min)
        global_max = c_max if global_max is None else max(global_max, c_max)

        codes, uniques = pd.factorize(cid_valid, sort=False)
        n_unique = len(uniques)
        mins = np.full(n_unique, int64_max, dtype=np.int64)
        maxs = np.full(n_unique, int64_min, dtype=np.int64)
        np.minimum.at(mins, codes, ts_valid)
        np.maximum.at(maxs, codes, ts_valid)
        for cid, mn_i, mx_i in zip(uniques, mins.tolist(), maxs.tolist()):
            prev = spans.get(cid)
            if prev is None:
                spans[cid] = (mn_i, mx_i)
            else:
                spans[cid] = (min(prev[0], mn_i), max(prev[1], mx_i))

        if seen_bits is not None and overflow is not None:
            u_idx = np.fromiter(
                (cid_to_idx[u] for u in uniques), dtype=np.int32, count=n_unique
            )
            step_abs = ts_valid // step_seconds
            in_range = step_abs < _MAX_TRACKED_STEPS
            if in_range.any():
                s_in = step_abs[in_range]
                r_in = u_idx[codes[in_range]]
                np.bitwise_or.at(
                    seen_bits,
                    (r_in, s_in >> 6),
                    np.uint64(1) << (s_in & 63).astype(np.uint64),
                )
            if not in_range.all():
                overflow[u_idx[codes[~in_range]]] = True

    if global_min is None or global_max is None:
        raise ValueError("No valid container_usage records found matching container_meta")

    max_abs_gaps: dict[str, int] | None = None
    if seen_bits is not None and overflow is not None:
        max_abs_gaps = {}
        for cid in spans:
            idx = cid_to_idx[cid]
            if overflow[idx]:
                max_abs_gaps[cid] = -1
                continue
            bits = np.unpackbits(seen_bits[idx].view(np.uint8), bitorder="little")
            present = np.flatnonzero(bits)
            if len(present) < 2:
                max_abs_gaps[cid] = 0
            else:
                max_abs_gaps[cid] = int(np.diff(present).max()) - 1

    return global_min, global_max, spans, max_abs_gaps


def _aggregate_candidate_usage(
    usage_path: Path,
    candidate_ids: set[str],
    global_min_ts: int,
    step_seconds: int,
    chunksize: int,
    *,
    num_steps: int | None = None,
) -> dict[str, pd.Series]:
    """Second chunked pass: accumulate (sum, count) per (container_id, step) for candidates."""
    rows_seen = 0
    next_log_rows = _PROGRESS_ROW_INTERVAL

    use_dense = (
        num_steps is not None
        and num_steps > 0
        and len(candidate_ids) > 0
        and len(candidate_ids) * num_steps <= _MAX_DENSE_CELLS
    )
    ordered_cids: list[str] = []
    cid_to_row: dict[str, int] = {}
    sums: np.ndarray | None = None
    counts: np.ndarray | None = None
    accum_frames: list[pd.DataFrame] = []

    if use_dense and num_steps is not None:
        ordered_cids = sorted(candidate_ids)
        cid_to_row = {cid: i for i, cid in enumerate(ordered_cids)}
        sums = np.zeros((len(ordered_cids), num_steps), dtype=np.float64)
        counts = np.zeros((len(ordered_cids), num_steps), dtype=np.int32)

    reader = _iter_csv_chunks(
        usage_path,
        names=CONTAINER_USAGE_COLUMNS,
        usecols=["container_id", "time_stamp", "mem_util_percent"],
        dtype={"container_id": str},
        chunksize=chunksize,
        expected_member_name="container_usage.csv",
    )
    for chunk in reader:
        rows_seen += len(chunk)
        if rows_seen >= next_log_rows:
            print(
                f"[alibaba] candidate aggregation: {rows_seen:,} rows processed...",
                flush=True,
            )
            next_log_rows += _PROGRESS_ROW_INTERVAL

        cids = chunk["container_id"]
        cid_mask = cids.isin(candidate_ids)
        if not cid_mask.any():
            continue

        sub = chunk.loc[cid_mask]
        ts = sub["time_stamp"]
        if not np.issubdtype(ts.dtype, np.number):
            ts = pd.to_numeric(ts, errors="coerce")
        mem = sub["mem_util_percent"]
        if not np.issubdtype(mem.dtype, np.number):
            mem = pd.to_numeric(mem, errors="coerce")

        mask = ts.notna() & mem.notna() & (ts >= global_min_ts) & (mem >= 0.0) & (mem <= 100.0)
        if not mask.any():
            continue

        m_arr = mask.to_numpy()
        ts_arr = ts.to_numpy()[m_arr].astype(np.int64)
        mem_arr = mem.to_numpy()[m_arr].astype(np.float64)
        cid_arr = sub["container_id"].to_numpy()[m_arr]
        steps_arr = (ts_arr - global_min_ts) // step_seconds

        if sums is not None and counts is not None and num_steps is not None:
            valid_step = steps_arr < num_steps
            if not valid_step.all():
                steps_arr = steps_arr[valid_step]
                mem_arr = mem_arr[valid_step]
                cid_arr = cid_arr[valid_step]
            row_idx = np.fromiter(
                (cid_to_row[c] for c in cid_arr), dtype=np.int32, count=len(cid_arr)
            )
            np.add.at(sums, (row_idx, steps_arr), mem_arr)
            np.add.at(counts, (row_idx, steps_arr), 1)
        else:
            valid_df = pd.DataFrame(
                {
                    "container_id": cid_arr,
                    "step": steps_arr,
                    "mem_util_percent": mem_arr,
                }
            )
            grouped = (
                valid_df.groupby(["container_id", "step"], sort=False)["mem_util_percent"]
                .agg(sum="sum", count="count")
                .reset_index()
            )
            accum_frames.append(grouped)

    if sums is not None and counts is not None:
        result: dict[str, pd.Series] = {}
        for i, cid in enumerate(ordered_cids):
            nz = np.flatnonzero(counts[i] > 0)
            if len(nz) == 0:
                continue
            series = pd.Series(sums[i, nz] / counts[i, nz], index=nz.astype(np.int64))
            result[cid] = series
        return result

    if not accum_frames:
        return {}

    combined = pd.concat(accum_frames, ignore_index=True)
    totals = combined.groupby(["container_id", "step"], sort=True)[["sum", "count"]].sum()
    means = totals["sum"] / totals["count"]

    result = {}
    for cid, sub in means.groupby(level=0):
        series = sub.droplevel(0)
        series.index = series.index.astype(np.int64)
        result[str(cid)] = series
    return result


def prepare_alibaba_data(
    config: AlibabaDataConfig | None = None,
    *,
    raw_dir: str | Path | None = None,
    processed_dir: str | Path | None = None,
    relax_gap_if_insufficient: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Process raw Alibaba 2018 CSVs or ``.tar.gz`` archives in chunks and save parquet traces.

    Resolves ``container_meta.csv`` / ``container_meta.tar.gz`` and
    ``container_usage.csv`` / ``container_usage.tar.gz`` from ``raw_dir``
    (checking ``raw_dir`` first, then project root when using default paths)
    using chunked streaming without extracting ``.tar.gz`` files to disk.
    Samples containers with ``>= min_coverage`` span, resamples
    ``mem_util_percent`` to ``step_seconds`` via the mean, forward-fills
    interior gaps up to ``max_ffill_steps`` (dropping containers with longer gaps),
    and multiplies ``mem_util_percent * mem_size``.

    Note:
        Alibaba ``mem_util_percent`` and ``mem_size`` values are normalized, so
        ``mem_util_percent * mem_size`` represents relative units rather than
        real MB. Use :func:`load_alibaba_workload` with ``mem_scale_mb`` from
        :class:`~memsim.config.AlibabaDataConfig` to convert to simulated MB.

    Returns:
        ``(full_df, sample_df)`` saved to ``alibaba_mem.parquet`` and
        ``alibaba_sample.parquet`` inside ``processed_dir``.
    """
    cfg = config or AlibabaDataConfig()
    in_dir = Path(raw_dir) if raw_dir is not None else Path(cfg.raw_dir)
    out_dir = Path(processed_dir) if processed_dir is not None else Path(cfg.processed_dir)

    default_raw_resolved = (_PROJECT_ROOT / cfg.raw_dir).resolve()
    allow_root_fallback = (
        (raw_dir is None and cfg.raw_dir == AlibabaDataConfig.raw_dir)
        or in_dir.resolve() == default_raw_resolved
    )

    meta_path = _resolve_raw_source(
        in_dir, "container_meta", allow_root_fallback=allow_root_fallback
    )
    usage_path = _resolve_raw_source(
        in_dir, "container_usage", allow_root_fallback=allow_root_fallback
    )

    mem_sizes = load_container_mem_sizes(meta_path, chunksize=cfg.chunksize)
    if not mem_sizes:
        raise ValueError(
            f"No valid containers with positive mem_size found in {meta_path}"
        )

    global_min_ts, global_max_ts, spans, max_abs_gaps = _scan_usage_coverage(
        usage_path,
        set(mem_sizes.keys()),
        chunksize=cfg.chunksize,
        step_seconds=cfg.step_seconds,
        track_step_gaps=True,
    )

    total_duration = global_max_ts - global_min_ts
    eligible = [
        cid
        for cid, (mn, mx) in sorted(spans.items())
        if total_duration == 0 or (mx - mn) >= cfg.min_coverage * total_duration
    ]
    if not eligible:
        raise ValueError(
            f"No containers met min_coverage={cfg.min_coverage:.2f} over trace duration"
        )

    rng = np.random.default_rng(cfg.seed)
    shuffled_indices = rng.permutation(len(eligible))
    ordered_candidates = [eligible[i] for i in shuffled_indices]

    num_steps = (total_duration // cfg.step_seconds) + 1
    full_index = pd.RangeIndex(start=0, stop=num_steps, name="step")

    # Filter out candidates guaranteed to fail span_steps or max_ffill_steps while
    # preserving the exact deterministic permutation order from rng.permutation.
    span_candidates = [
        cid
        for cid in ordered_candidates
        if (
            (spans[cid][1] - global_min_ts) // cfg.step_seconds
            - (spans[cid][0] - global_min_ts) // cfg.step_seconds
            + 1
        )
        >= cfg.min_coverage * num_steps
    ]

    effective_ffill = cfg.max_ffill_steps
    if max_abs_gaps is not None:
        # Shifting origin by < step_seconds can reduce an empty-step gap by at most 1,
        # so any container with an origin-0 gap > effective_ffill + 2 cannot pass.
        strict_pool = [
            cid
            for cid in span_candidates
            if max_abs_gaps.get(cid, -1) < 0
            or max_abs_gaps[cid] <= effective_ffill + 2
        ]
        if (
            relax_gap_if_insufficient
            and span_candidates
            and len(strict_pool) < min(len(span_candidates), cfg.sample_count)
        ):
            finite_gaps = sorted(
                max_abs_gaps[cid]
                for cid in span_candidates
                if max_abs_gaps.get(cid, -1) >= 0
            )
            if finite_gaps:
                target_idx = min(
                    len(finite_gaps) - 1,
                    max(cfg.sample_count * 2, cfg.sample_count) - 1,
                )
                # +1 accounts for possible +1 shift between origin-0 and global_min_ts bins.
                effective_ffill = max(effective_ffill, finite_gaps[target_idx] + 1)
                pcts = np.percentile(finite_gaps, [0, 1, 5, 10, 50])
                print(
                    f"[alibaba] only {len(strict_pool):,} / {len(span_candidates):,} containers "
                    f"met max_ffill_steps={cfg.max_ffill_steps} "
                    f"(gap percentiles min/p1/p5/p10/p50: "
                    f"{pcts[0]:.0f}/{pcts[1]:.0f}/{pcts[2]:.0f}/{pcts[3]:.0f}/{pcts[4]:.0f}); "
                    f"relaxing max_ffill_steps to {effective_ffill}.",
                    flush=True,
                )
        candidate_pool = [
            cid
            for cid in span_candidates
            if max_abs_gaps.get(cid, -1) < 0
            or max_abs_gaps[cid] <= effective_ffill + 2
        ]
    else:
        candidate_pool = span_candidates

    if len(spans) >= 100:
        print(
            f"[alibaba] coverage scan done: {len(eligible):,} eligible containers, "
            f"{len(candidate_pool):,} gap-filtered candidates (max_ffill_steps={effective_ffill}), "
            f"num_steps={num_steps:,}",
            flush=True,
        )

    kept_series: dict[str, np.ndarray] = {}
    cursor = 0
    max_dense_batch = max(1, _MAX_DENSE_CELLS // max(1, num_steps))
    while len(kept_series) < cfg.sample_count and cursor < len(candidate_pool):
        needed = cfg.sample_count - len(kept_series)
        batch_size = min(
            len(candidate_pool) - cursor,
            max_dense_batch,
            max(needed * 10, min(2000, len(candidate_pool) - cursor)),
        )
        batch = candidate_pool[cursor : cursor + batch_size]
        cursor += batch_size

        resampled = _aggregate_candidate_usage(
            usage_path=usage_path,
            candidate_ids=set(batch),
            global_min_ts=global_min_ts,
            step_seconds=cfg.step_seconds,
            chunksize=cfg.chunksize,
            num_steps=num_steps,
        )

        for cid in batch:
            if len(kept_series) >= cfg.sample_count:
                break
            raw_series = resampled.get(cid)
            if raw_series is None or raw_series.empty:
                continue

            grid = raw_series.reindex(full_index)
            first_step = grid.first_valid_index()
            last_step = grid.last_valid_index()
            if first_step is None or last_step is None:
                continue

            span_steps = int(last_step) - int(first_step) + 1
            if span_steps < cfg.min_coverage * num_steps:
                continue

            active = grid.loc[first_step:last_step].ffill(limit=effective_ffill)
            if active.isna().any():
                # Drop containers with interior gaps longer than effective_ffill.
                continue

            filled = np.zeros(num_steps, dtype=np.float64)
            filled[int(first_step) : int(last_step) + 1] = active.to_numpy(
                dtype=np.float64
            )
            # Relative units = mem_util_percent * mem_size (normalized Alibaba units).
            kept_series[cid] = np.maximum(0.0, filled * mem_sizes[cid])

    if not kept_series:
        raise ValueError(
            "All candidate containers were dropped due to coverage or gap limits"
        )

    full_df = pd.DataFrame(kept_series, index=full_index)
    sample_cols = list(full_df.columns[: min(cfg.small_sample_count, full_df.shape[1])])
    sample_df = full_df[sample_cols].copy()

    out_dir.mkdir(parents=True, exist_ok=True)
    full_df.to_parquet(out_dir / "alibaba_mem.parquet")
    sample_df.to_parquet(out_dir / "alibaba_sample.parquet")

    return full_df, sample_df


def load_alibaba_workload(
    parquet_path: str | Path,
    *,
    mem_scale_mb: float = 1.0,
    max_steps: int | None = None,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load processed Alibaba relative memory units and scale them to simulated MB."""
    if mem_scale_mb <= 0.0:
        raise ValueError(f"mem_scale_mb must be > 0, got {mem_scale_mb}")

    df = pd.read_parquet(parquet_path, columns=list(columns) if columns is not None else None)
    if max_steps is not None:
        df = df.iloc[:max_steps]
    df = df.astype(np.float64) * float(mem_scale_mb)
    df.index = pd.RangeIndex(start=0, stop=len(df), name="step")
    return df


@dataclass(frozen=True)
class AlibabaSplit:
    """Deterministic time + container split for zero-leakage training and simulation."""

    seen_cols: list[str]
    unseen_cols: list[str]
    train_end: int
    val_end: int
    num_steps: int


def split_alibaba_train_val_test(
    df: pd.DataFrame,
    *,
    seed: int = 42,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seen_container_frac: float = 0.70,
) -> AlibabaSplit:
    """Split an Alibaba DataFrame by both time and container IDs."""
    num_steps, num_cols = df.shape
    if num_cols < 2:
        raise ValueError(f"Need at least 2 containers to split, got {num_cols}")
    if num_steps < 10:
        raise ValueError(f"Need at least 10 steps to split, got {num_steps}")

    rng = np.random.default_rng(seed)
    perm_cols = rng.permutation(num_cols)
    n_seen = max(1, int(round(seen_container_frac * num_cols)))
    if n_seen >= num_cols:
        n_seen = num_cols - 1

    seen_cols = [str(df.columns[i]) for i in perm_cols[:n_seen]]
    unseen_cols = [str(df.columns[i]) for i in perm_cols[n_seen:]]

    train_end = int(train_frac * num_steps)
    val_end = int((train_frac + val_frac) * num_steps)
    return AlibabaSplit(
        seen_cols=seen_cols,
        unseen_cols=unseen_cols,
        train_end=train_end,
        val_end=val_end,
        num_steps=num_steps,
    )

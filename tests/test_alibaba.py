"""Tests for memsim.data.alibaba using fake CSV and tar.gz fixtures."""

from __future__ import annotations

from pathlib import Path
import shutil
import tarfile

import pandas as pd
import pytest

from memsim.config import AlibabaDataConfig
from memsim.data.alibaba import (
    CONTAINER_META_COLUMNS,
    CONTAINER_USAGE_COLUMNS,
    load_alibaba_workload,
    load_container_mem_sizes,
    prepare_alibaba_data,
)


FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _pack_tar_gz(src_csv: Path, dest_tar_gz: Path, arcname: str | None = None) -> Path:
    dest_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest_tar_gz, "w:gz") as tar:
        tar.add(src_csv, arcname=arcname or src_csv.name)
    return dest_tar_gz


def test_official_schema_column_counts_and_names() -> None:
    assert CONTAINER_META_COLUMNS == (
        "container_id",
        "machine_id",
        "time_stamp",
        "app_du",
        "status",
        "cpu_request",
        "cpu_limit",
        "mem_size",
    )
    assert CONTAINER_USAGE_COLUMNS == (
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


def test_load_container_mem_sizes_chunked() -> None:
    sizes = load_container_mem_sizes(
        FIXTURES_DIR / "container_meta.csv", chunksize=2
    )
    assert sizes == {
        "c_good1": 10.0,
        "c_good2": 20.0,
        "c_good3": 5.0,
        "c_short": 10.0,
        "c_longgap": 10.0,
    }
    assert "c_badmeta" not in sizes


def test_prepare_alibaba_data_chunked_filtering_resampling_and_parquet(
    tmp_path: Path,
) -> None:
    cfg = AlibabaDataConfig(
        sample_count=10,
        small_sample_count=2,
        min_coverage=0.90,
        step_seconds=60,
        max_ffill_steps=5,
        chunksize=5,  # Force multi-chunk streaming across both CSVs
        seed=42,
    )

    full_df, sample_df = prepare_alibaba_data(
        cfg, raw_dir=FIXTURES_DIR, processed_dir=tmp_path
    )

    # Only c_good1, c_good2, c_good3 satisfy meta + >=90% coverage + <=5-step gap limits.
    assert set(full_df.columns) == {"c_good1", "c_good2", "c_good3"}
    assert full_df.shape == (20, 3)
    assert full_df.index.name == "step"
    assert not full_df.isna().any().any()

    # c_good1: step 0 averages 40% and 60% -> 50% * mem_size(10) = 500.0 at every step
    assert full_df["c_good1"].tolist() == pytest.approx([500.0] * 20)

    # c_good2: 25% * 20 = 500.0 for steps 0..6 (ffilled), then 30% * 20 = 600.0 for steps 7..19
    assert full_df.loc[0, "c_good2"] == pytest.approx(500.0)
    assert full_df.loc[6, "c_good2"] == pytest.approx(500.0)
    assert full_df.loc[7, "c_good2"] == pytest.approx(600.0)
    assert full_df.loc[19, "c_good2"] == pytest.approx(600.0)

    # c_good3: starts at step 1 (0.0 at step 0), ignores -1 sentinel, 80% * 5 = 400.0 for steps 1..19
    assert full_df.loc[0, "c_good3"] == pytest.approx(0.0)
    assert full_df.loc[1, "c_good3"] == pytest.approx(400.0)
    assert full_df.loc[19, "c_good3"] == pytest.approx(400.0)

    # Parquet files saved and small sample has at most small_sample_count=2 columns
    mem_parquet = tmp_path / "alibaba_mem.parquet"
    sample_parquet = tmp_path / "alibaba_sample.parquet"
    assert mem_parquet.exists()
    assert sample_parquet.exists()
    assert sample_df.shape == (20, 2)

    loaded = load_alibaba_workload(mem_parquet, mem_scale_mb=2.5, max_steps=10)
    assert loaded.shape == (10, 3)
    pd.testing.assert_frame_equal(loaded, full_df.iloc[:10] * 2.5)


def test_prepare_alibaba_data_reproducible_sampling(tmp_path: Path) -> None:
    cfg = AlibabaDataConfig(sample_count=2, small_sample_count=1, chunksize=7, seed=99)
    df1, _ = prepare_alibaba_data(cfg, raw_dir=FIXTURES_DIR, processed_dir=tmp_path / "a")
    df2, _ = prepare_alibaba_data(cfg, raw_dir=FIXTURES_DIR, processed_dir=tmp_path / "b")

    pd.testing.assert_frame_equal(df1, df2)
    assert df1.shape[1] == 2


def test_load_container_mem_sizes_from_tar_gz(tmp_path: Path) -> None:
    meta_tar = _pack_tar_gz(
        FIXTURES_DIR / "container_meta.csv",
        tmp_path / "container_meta.tar.gz",
    )
    sizes = load_container_mem_sizes(meta_tar, chunksize=2)
    assert sizes == {
        "c_good1": 10.0,
        "c_good2": 20.0,
        "c_good3": 5.0,
        "c_short": 10.0,
        "c_longgap": 10.0,
    }


def test_prepare_alibaba_data_streams_tar_gz_without_extracting(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "processed"
    _pack_tar_gz(FIXTURES_DIR / "container_meta.csv", raw_dir / "container_meta.tar.gz")
    _pack_tar_gz(FIXTURES_DIR / "container_usage.csv", raw_dir / "container_usage.tar.gz")

    cfg = AlibabaDataConfig(
        sample_count=10,
        small_sample_count=2,
        min_coverage=0.90,
        step_seconds=60,
        max_ffill_steps=5,
        chunksize=5,
        seed=42,
    )
    tar_full, tar_sample = prepare_alibaba_data(cfg, raw_dir=raw_dir, processed_dir=out_dir)
    csv_full, csv_sample = prepare_alibaba_data(
        cfg, raw_dir=FIXTURES_DIR, processed_dir=tmp_path / "csv_processed"
    )

    pd.testing.assert_frame_equal(tar_full, csv_full)
    pd.testing.assert_frame_equal(tar_sample, csv_sample)
    assert not (raw_dir / "container_meta.csv").exists()
    assert not (raw_dir / "container_usage.csv").exists()


def test_prepare_alibaba_data_falls_back_to_project_root_tar_gz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    shutil.copy2(FIXTURES_DIR / "container_meta.csv", raw_dir / "container_meta.csv")
    _pack_tar_gz(
        FIXTURES_DIR / "container_usage.csv",
        tmp_path / "container_usage.tar.gz",
    )

    monkeypatch.chdir(tmp_path)
    cfg = AlibabaDataConfig(
        sample_count=10,
        small_sample_count=2,
        min_coverage=0.90,
        step_seconds=60,
        max_ffill_steps=5,
        chunksize=5,
        seed=42,
    )
    full_df, _ = prepare_alibaba_data(cfg)
    csv_full, _ = prepare_alibaba_data(
        cfg, raw_dir=FIXTURES_DIR, processed_dir=tmp_path / "csv_processed"
    )

    pd.testing.assert_frame_equal(full_df, csv_full)
    assert not (raw_dir / "container_usage.csv").exists()
    assert (tmp_path / "data" / "processed" / "alibaba_mem.parquet").exists()


def test_prepare_alibaba_data_missing_files_raises(tmp_path: Path) -> None:
    empty_raw = tmp_path / "empty_raw"
    empty_raw.mkdir()
    with pytest.raises(FileNotFoundError, match="container_meta"):
        prepare_alibaba_data(raw_dir=empty_raw, processed_dir=tmp_path / "out")


def test_prepare_alibaba_data_relax_gap_if_insufficient(tmp_path: Path) -> None:
    # With max_ffill_steps=0, fixtures have interior gaps so strict mode raises,
    # while relax_gap_if_insufficient=True automatically adapts to sample_count.
    strict_cfg = AlibabaDataConfig(
        sample_count=2,
        small_sample_count=1,
        min_coverage=0.90,
        step_seconds=60,
        max_ffill_steps=0,
        chunksize=5,
        seed=42,
    )
    with pytest.raises(ValueError, match="gap"):
        prepare_alibaba_data(
            strict_cfg, raw_dir=FIXTURES_DIR, processed_dir=tmp_path / "strict"
        )

    full_df, sample_df = prepare_alibaba_data(
        strict_cfg,
        raw_dir=FIXTURES_DIR,
        processed_dir=tmp_path / "relaxed",
        relax_gap_if_insufficient=True,
    )
    assert full_df.shape == (20, 2)
    assert sample_df.shape == (20, 1)
    assert not full_df.isna().any().any()

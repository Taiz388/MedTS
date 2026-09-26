from __future__ import annotations

from pathlib import Path

import os

import duckdb


def connect(db_path: str | Path | None = None) -> duckdb.DuckDBPyConnection:
    """Create a DuckDB connection tuned for large CSV scans.

    Runtime knobs:
    - MEDTS_DUCKDB_THREADS: default min(cpu_count, 96)
    - MEDTS_DUCKDB_MEMORY: default 380GB
    - MEDTS_DUCKDB_TEMP_DIR: optional spill directory
    """
    con = duckdb.connect(str(db_path) if db_path else ":memory:")
    default_threads = min(os.cpu_count() or 8, 96)
    threads = int(os.environ.get("MEDTS_DUCKDB_THREADS", default_threads))
    memory = os.environ.get("MEDTS_DUCKDB_MEMORY", "380GB")
    con.execute(f"PRAGMA threads={threads}")
    con.execute(f"PRAGMA memory_limit='{memory}'")
    temp_dir = os.environ.get("MEDTS_DUCKDB_TEMP_DIR")
    if temp_dir:
        Path(temp_dir).mkdir(parents=True, exist_ok=True)
        con.execute(f"PRAGMA temp_directory='{temp_dir}'")
    con.execute("PRAGMA preserve_insertion_order=false")
    return con


def csv(path: str | Path) -> str:
    """Return a DuckDB read_csv_auto expression for a path."""
    return f"read_csv_auto('{Path(path)}', header=true, sample_size=200000, ignore_errors=true)"


def parquet(path: str | Path) -> str:
    return f"read_parquet('{Path(path)}')"


def copy_to_parquet(con: duckdb.DuckDBPyConnection, query: str, out_path: str | Path) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({query}) TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD)")


def table_exists(con: duckdb.DuckDBPyConnection, table_name: str) -> bool:
    rows = con.execute(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [table_name]
    ).fetchone()
    return bool(rows and rows[0])

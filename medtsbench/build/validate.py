from __future__ import annotations

from medtsbench.config import ConfigBundle
from medtsbench.db import connect, parquet


def validate_no_leakage(cfg: ConfigBundle) -> dict:
    """Check that exported visible events do not enter prediction windows."""
    con = connect()
    labels = cfg.paths.processed_dir / "labels.parquet"
    events = cfg.paths.processed_dir / "events.parquet"
    rows = con.execute(f"""
        SELECT
          l.scenario,
          COUNT(*) AS joined_events,
          SUM(CASE WHEN e.time_hour > l.observation_end_hour THEN 1 ELSE 0 END) AS future_visible_events
        FROM {parquet(labels)} l
        JOIN {parquet(events)} e
          ON e.stay_id = l.stay_id
         AND e.time_hour >= l.observation_start_hour
         AND e.time_hour <= l.observation_end_hour
        GROUP BY l.scenario
        ORDER BY l.scenario
    """).fetchall()
    return {
        "status": "pass" if all(int(r[2] or 0) == 0 for r in rows) else "fail",
        "checks": [
            {"scenario": r[0], "joined_visible_events": int(r[1] or 0), "future_visible_events": int(r[2] or 0)}
            for r in rows
        ],
    }


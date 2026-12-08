"""SQLite telemetry persistence for router runs and per-layer trace steps."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from smart_router.config import resolve_project_path
from smart_router.contracts import RouteLayer, RouteResponse


class TelemetryStore:
    """Persists Smart LLM Router runs and layer traces in data/router_telemetry.db."""

    def __init__(self, trace_db_path: str | Path = "data/router_telemetry.db") -> None:
        self.db_path = resolve_project_path(trace_db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS router_runs (
                    trace_id TEXT PRIMARY KEY,
                    prompt TEXT NOT NULL,
                    sanitized_prompt TEXT NOT NULL,
                    pii_redacted INTEGER NOT NULL,
                    final_layer TEXT NOT NULL,
                    action TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    blocked INTEGER NOT NULL,
                    block_reason TEXT,
                    confidence REAL,
                    complexity_score REAL,
                    actual_cost_usd REAL NOT NULL,
                    baseline_cost_usd REAL NOT NULL,
                    saved_cost_usd REAL NOT NULL,
                    savings_pct REAL NOT NULL,
                    total_latency_ms REAL NOT NULL,
                    answer TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS router_traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trace_id TEXT NOT NULL,
                    step_order INTEGER NOT NULL,
                    layer TEXT NOT NULL,
                    action TEXT NOT NULL,
                    status TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    summary TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    FOREIGN KEY (trace_id) REFERENCES router_runs(trace_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_router_runs_created ON router_runs(created_at_utc DESC);
                CREATE INDEX IF NOT EXISTS idx_router_traces_tid ON router_traces(trace_id, step_order);
                """
            )

    def log_run(self, response: RouteResponse) -> None:
        """Persist a RouteResponse and all emitted LayerTrace rows."""
        created_at = datetime.now(timezone.utc).isoformat()
        actual_cost = response.cost.actual_cost_usd if response.cost else 0.0
        baseline_cost = response.cost.baseline_llm_cost_usd if response.cost else 0.0
        saved_cost = response.cost.saved_cost_usd if response.cost else 0.0
        savings_pct = response.cost.savings_pct if response.cost else 0.0
        confidence = response.choice.confidence if response.choice else None
        complexity = response.signals.complexity_score if response.signals else None

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO router_runs (
                    trace_id, prompt, sanitized_prompt, pii_redacted, final_layer,
                    action, intent, blocked, block_reason, confidence, complexity_score,
                    actual_cost_usd, baseline_cost_usd, saved_cost_usd, savings_pct,
                    total_latency_ms, answer, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    response.trace_id,
                    response.prompt,
                    response.sanitized_prompt,
                    int(response.pii_redacted),
                    response.final_layer.value,
                    response.action.value,
                    response.intent,
                    int(response.blocked),
                    response.block_reason,
                    confidence,
                    complexity,
                    actual_cost,
                    baseline_cost,
                    saved_cost,
                    savings_pct,
                    round(response.total_latency_ms, 3),
                    response.answer,
                    created_at,
                ),
            )
            conn.execute(
                "DELETE FROM router_traces WHERE trace_id = ?;", (response.trace_id,)
            )
            trace_rows = [
                (
                    response.trace_id,
                    idx,
                    tr.layer.value,
                    tr.action.value,
                    tr.status,
                    round(tr.latency_ms, 3),
                    tr.summary,
                    json.dumps(tr.metadata, ensure_ascii=False),
                    tr.timestamp_utc,
                )
                for idx, tr in enumerate(response.traces, start=1)
            ]
            conn.executemany(
                """
                INSERT INTO router_traces (
                    trace_id, step_order, layer, action, status,
                    latency_ms, summary, metadata_json, timestamp_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                trace_rows,
            )
            conn.commit()

    def list_traces(self, limit: int = 25) -> list[dict[str, Any]]:
        """Return most recent router runs along with ordered per-layer trace records."""
        safe_limit = max(1, min(int(limit), 200))
        with self._connect() as conn:
            runs = conn.execute(
                """
                SELECT * FROM router_runs
                ORDER BY created_at_utc DESC
                LIMIT ?;
                """,
                (safe_limit,),
            ).fetchall()

            output: list[dict[str, Any]] = []
            for run in runs:
                step_rows = conn.execute(
                    """
                    SELECT step_order, layer, action, status, latency_ms,
                           summary, metadata_json, timestamp_utc
                    FROM router_traces
                    WHERE trace_id = ?
                    ORDER BY step_order ASC;
                    """,
                    (run["trace_id"],),
                ).fetchall()

                steps = [
                    {
                        "step_order": s["step_order"],
                        "layer": s["layer"],
                        "action": s["action"],
                        "status": s["status"],
                        "latency_ms": s["latency_ms"],
                        "summary": s["summary"],
                        "metadata": json.loads(s["metadata_json"] or "{}"),
                        "timestamp_utc": s["timestamp_utc"],
                    }
                    for s in step_rows
                ]

                output.append(
                    {
                        "trace_id": run["trace_id"],
                        "prompt": run["prompt"],
                        "sanitized_prompt": run["sanitized_prompt"],
                        "pii_redacted": bool(run["pii_redacted"]),
                        "final_layer": run["final_layer"],
                        "action": run["action"],
                        "intent": run["intent"],
                        "blocked": bool(run["blocked"]),
                        "block_reason": run["block_reason"],
                        "confidence": run["confidence"],
                        "complexity_score": run["complexity_score"],
                        "actual_cost_usd": run["actual_cost_usd"],
                        "baseline_cost_usd": run["baseline_cost_usd"],
                        "saved_cost_usd": run["saved_cost_usd"],
                        "savings_pct": run["savings_pct"],
                        "total_latency_ms": run["total_latency_ms"],
                        "answer": run["answer"],
                        "created_at_utc": run["created_at_utc"],
                        "traces": steps,
                    }
                )
            return output

    def get_summary(self) -> dict[str, Any]:
        """Compute aggregate deflection, latency, and cost-savings metrics."""
        with self._connect() as conn:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_runs,
                    COALESCE(SUM(blocked), 0) AS blocked_runs,
                    COALESCE(AVG(total_latency_ms), 0.0) AS avg_latency_ms,
                    COALESCE(SUM(actual_cost_usd), 0.0) AS total_actual_cost_usd,
                    COALESCE(SUM(baseline_cost_usd), 0.0) AS total_baseline_cost_usd,
                    COALESCE(SUM(saved_cost_usd), 0.0) AS total_saved_usd
                FROM router_runs;
                """
            ).fetchone()

            layer_rows = conn.execute(
                """
                SELECT final_layer, COUNT(*) AS count
                FROM router_runs
                GROUP BY final_layer;
                """
            ).fetchall()

        total_runs = int(agg["total_runs"]) if agg else 0
        blocked_runs = int(agg["blocked_runs"]) if agg else 0
        layer_counts = {
            RouteLayer.BLOCKED.value: 0,
            RouteLayer.LAYER_1_DETERMINISTIC.value: 0,
            RouteLayer.LAYER_2_TYPED_GATE.value: 0,
            RouteLayer.LAYER_3_LLM.value: 0,
        }
        for row in layer_rows:
            layer_counts[str(row["final_layer"])] = int(row["count"])

        deflected_runs = (
            layer_counts[RouteLayer.LAYER_1_DETERMINISTIC.value]
            + layer_counts[RouteLayer.LAYER_2_TYPED_GATE.value]
            + layer_counts[RouteLayer.BLOCKED.value]
        )
        deflection_rate_pct = (
            round((deflected_runs / total_runs) * 100.0, 2) if total_runs else 0.0
        )

        total_actual = round(float(agg["total_actual_cost_usd"]), 8) if agg else 0.0
        total_baseline = round(float(agg["total_baseline_cost_usd"]), 8) if agg else 0.0
        total_saved = round(float(agg["total_saved_usd"]), 8) if agg else 0.0
        cost_savings_pct = (
            round((total_saved / total_baseline) * 100.0, 2) if total_baseline > 0 else 0.0
        )

        return {
            "total_runs": total_runs,
            "deflected_runs": deflected_runs,
            "deflection_rate_pct": deflection_rate_pct,
            "blocked_runs": blocked_runs,
            "avg_latency_ms": round(float(agg["avg_latency_ms"]), 3) if agg else 0.0,
            "total_actual_cost_usd": total_actual,
            "total_baseline_cost_usd": total_baseline,
            "total_saved_usd": total_saved,
            "cost_savings_pct": cost_savings_pct,
            "layer_counts": layer_counts,
        }

"""SQLite run log (safe to resume) plus the exports the other modules read."""
import json
import sqlite3
from pathlib import Path


class RunLogger:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS runs (run_id TEXT, sample_id TEXT, "
                        "trace TEXT, record TEXT, PRIMARY KEY (run_id, sample_id))")

    def done(self, run_id):
        return {r[0] for r in self.db.execute("SELECT sample_id FROM runs WHERE run_id=?", (run_id,))}

    def log(self, trace, record):
        self.db.execute("INSERT INTO runs VALUES (?,?,?,?)", (
            trace["run_id"], trace["sample_id"], json.dumps(trace), json.dumps(record)))
        self.db.commit()

    def rows(self, run_id):
        query = "SELECT trace, record FROM runs WHERE run_id=? ORDER BY sample_id"
        return [(json.loads(t), json.loads(r)) for t, r in self.db.execute(query, (run_id,))]


def summarize(rows, run_id, split, expected):
    """Metrics in the Verification Engine format (totals over the evaluated problems)."""
    n = len(rows)
    return {
        "run_id": run_id, "split": split, "n": n, "complete": n == expected,
        "accuracy": sum(t["correct"] for t, _ in rows) / n,
        "flops": sum(r["flops"] for _, r in rows),
        "generated_tokens": sum(t["output_tokens"] for t, _ in rows),
        "gpu_seconds": sum(r["gpu_seconds"] for _, r in rows),
        "peak_vram_mb": max(r["peak_vram_mb"] for _, r in rows),
        "truncated_fraction": sum(t["finish_reason"] == "length" for t, _ in rows) / n,
        "accuracy_by_dataset": {
            d: sum(t["correct"] for t, _ in rows if t["dataset"] == d) / sum(t["dataset"] == d for t, _ in rows)
            for d in sorted({t["dataset"] for t, _ in rows})},
    }

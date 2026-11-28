"""Persistent SQLite SkillVault, O(H*W) TaskSignatureRouter, and v35 trace exporter."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import pathlib
import sqlite3
import time
from typing import Any, Callable, Sequence

from ..tcb.perception_cache import DEFAULT_CACHE, PerceptionCache, grid_shape
from ..tcb.reality_gate import Provenance, TaskView


@dataclass(frozen=True)
class TaskSignature:
    """Compact O(H*W) structural fingerprint for fast skill routing."""

    shape_preserved: bool
    scale_h: int
    scale_w: int
    bg_preserved: bool
    palette_preserved: bool
    n_colors_in: int
    has_singletons: bool
    out_sym_h: bool
    out_sym_v: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "TaskSignature":
        return TaskSignature(**d)

    def similarity(self, other: "TaskSignature") -> float:
        fields = (
            self.shape_preserved == other.shape_preserved,
            self.scale_h == other.scale_h,
            self.scale_w == other.scale_w,
            self.bg_preserved == other.bg_preserved,
            self.palette_preserved == other.palette_preserved,
            abs(self.n_colors_in - other.n_colors_in) <= 1,
            self.has_singletons == other.has_singletons,
            self.out_sym_h == other.out_sym_h,
            self.out_sym_v == other.out_sym_v,
        )
        return sum(1.0 for match in fields if match) / len(fields)


def compute_task_signature(
    task_view: TaskView, cache: PerceptionCache = DEFAULT_CACHE
) -> TaskSignature:
    """Compute a structural TaskSignature using the memoized PerceptionCache."""
    shape_pres = True
    scale_h = 1
    scale_w = 1
    bg_pres = True
    pal_pres = True
    has_sing = False
    out_sym_h = True
    out_sym_v = True
    n_cols = 0

    for inp, out in task_view.train_pairs:
        ih, iw = grid_shape(inp)
        oh, ow = grid_shape(out)
        if (ih, iw) != (oh, ow):
            shape_pres = False
            if ih > 0 and oh % ih == 0 and iw > 0 and ow % iw == 0:
                scale_h = oh // ih
                scale_w = ow // iw
            else:
                scale_h = 0
                scale_w = 0
        ilat = cache.perceive(inp)
        olat = cache.perceive(out)
        n_cols = max(n_cols, len(ilat["palette"]))
        if ilat["bg"] != olat["bg"]:
            bg_pres = False
        if ilat["palette"] != olat["palette"]:
            pal_pres = False
        if any(o["area"] == 1 for o in ilat["objs4"]):
            has_sing = True
        if not olat["symmetry_flags"]["h"]:
            out_sym_h = False
        if not olat["symmetry_flags"]["v"]:
            out_sym_v = False

    return TaskSignature(
        shape_preserved=shape_pres,
        scale_h=scale_h,
        scale_w=scale_w,
        bg_preserved=bg_pres,
        palette_preserved=pal_pres,
        n_colors_in=n_cols,
        has_singletons=has_sing,
        out_sym_h=out_sym_h,
        out_sym_v=out_sym_v,
    )


class SkillVault:
    """Persistent SQLite store for skill telemetry, signatures, and verified receipts."""

    def __init__(self, db_path: str | pathlib.Path) -> None:
        self.db_path = pathlib.Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute("PRAGMA journal_mode = WAL;")
        self._conn.execute("PRAGMA synchronous = NORMAL;")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS skills (
                skill_id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                provenance TEXT NOT NULL,
                signature_json TEXT NOT NULL,
                solve_count INTEGER NOT NULL DEFAULT 0,
                attempt_count INTEGER NOT NULL DEFAULT 0,
                avg_latency_ms REAL NOT NULL DEFAULT 0.0,
                tcb_sha256 TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS receipts (
                task_hash TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                skill_id TEXT NOT NULL,
                provenance TEXT NOT NULL,
                tcb_sha256 TEXT NOT NULL,
                elapsed_ms REAL NOT NULL,
                created_at REAL NOT NULL
            );
            """
        )
        self._conn.commit()

    def commit(self) -> None:
        self._conn.commit()

    def record_attempt(
        self,
        skill_id: str,
        solved: bool,
        latency_ms: float,
        signature: TaskSignature,
        tcb_sha256: str,
        source: str = "lucid_dream",
        provenance: Provenance = Provenance.DREAM_SYNTH,
        auto_commit: bool = True,
    ) -> None:
        row = self._conn.execute(
            "SELECT solve_count, attempt_count, avg_latency_ms, signature_json FROM skills WHERE skill_id = ?",
            (skill_id,),
        ).fetchone()
        now = time.time()
        if row is None:
            self._conn.execute(
                """
                INSERT INTO skills (skill_id, source, provenance, signature_json, solve_count, attempt_count, avg_latency_ms, tcb_sha256, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    skill_id,
                    source,
                    provenance.value,
                    json.dumps(signature.to_dict(), sort_keys=True),
                    1 if solved else 0,
                    1,
                    float(latency_ms),
                    tcb_sha256,
                    now,
                ),
            )
        else:
            attempts = int(row["attempt_count"]) + 1
            solves = int(row["solve_count"]) + (1 if solved else 0)
            avg_lat = ((float(row["avg_latency_ms"]) * int(row["attempt_count"])) + latency_ms) / attempts
            sig_json = json.dumps(signature.to_dict(), sort_keys=True) if solved else row["signature_json"]
            self._conn.execute(
                """
                UPDATE skills
                SET solve_count = ?, attempt_count = ?, avg_latency_ms = ?, signature_json = ?, tcb_sha256 = ?, updated_at = ?
                WHERE skill_id = ?
                """,
                (solves, attempts, avg_lat, sig_json, tcb_sha256, now, skill_id),
            )
        if auto_commit:
            self._conn.commit()

    def record_receipt(
        self,
        task_hash: str,
        task_id: str,
        skill_id: str,
        provenance: Provenance,
        tcb_sha256: str,
        elapsed_ms: float,
        auto_commit: bool = True,
    ) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO receipts (task_hash, task_id, skill_id, provenance, tcb_sha256, elapsed_ms, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (task_hash, task_id, skill_id, provenance.value, tcb_sha256, float(elapsed_ms), time.time()),
        )
        if auto_commit:
            self._conn.commit()

    def lookup_cached_solve(self, task_hash: str, tcb_sha256: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT task_id, skill_id, provenance, tcb_sha256, elapsed_ms FROM receipts WHERE task_hash = ? AND tcb_sha256 = ?",
            (task_hash, tcb_sha256),
        ).fetchone()
        return dict(row) if row is not None else None

    def list_skills(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM skills ORDER BY solve_count DESC, avg_latency_ms ASC"
        ).fetchall()
        return [dict(r) for r in rows]

    def list_receipts(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM receipts ORDER BY task_id ASC").fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        self._conn.close()


class TaskSignatureRouter:
    """Ranks candidate skills for a task by signature match, hit rate, and latency."""

    def __init__(self, vault: SkillVault | None = None) -> None:
        self.vault = vault

    def rank_skills(
        self,
        sig: TaskSignature,
        skills: dict[str, Callable[[Any], Any]],
    ) -> list[tuple[str, Callable[[Any], Any]]]:
        stats_by_id: dict[str, dict[str, Any]] = {}
        if self.vault is not None:
            for row in self.vault.list_skills():
                stats_by_id[row["skill_id"]] = row

        scored: list[tuple[tuple[float, float, float], str, Callable[[Any], Any]]] = []
        for sname, sfn in skills.items():
            # Lightweight static prior from skill name vs signature
            prior = 0.0
            if not sig.shape_preserved:
                if sig.scale_h == 2 and sig.scale_w == 2 and ("2x" in sname or "tile" in sname or "scale" in sname):
                    prior += 0.6
                elif sig.scale_h == 0 and "crop" in sname:
                    prior += 0.6
                elif "rot" in sname or "flip" in sname or "mirror" in sname or "gravity" in sname:
                    prior -= 0.4
            else:
                if "tile" in sname or "scale" in sname or "crop" in sname:
                    prior -= 0.5
                if sig.out_sym_h and "mirror_complete_h" in sname:
                    prior += 0.4
                if sig.out_sym_v and "mirror_complete_v" in sname:
                    prior += 0.4

            st = stats_by_id.get(sname)
            if st is not None:
                try:
                    stored_sig = TaskSignature.from_dict(json.loads(st["signature_json"]))
                    sim = sig.similarity(stored_sig)
                except Exception:
                    sim = 0.5
                attempts = max(1, int(st["attempt_count"]))
                hit_rate = int(st["solve_count"]) / attempts
                neg_lat = -float(st["avg_latency_ms"])
                score = (sim + prior, hit_rate, neg_lat)
            else:
                score = (0.5 + prior, 0.0, 0.0)
            scored.append((score, sname, sfn))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [(sname, sfn) for _, sname, sfn in scored]


def export_verified_traces(vault: SkillVault, out_path: str | pathlib.Path) -> int:
    """Export v35-compatible verified_traces.jsonl grouped by skill_id."""
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, dict[str, Any]] = {}
    for rec in vault.list_receipts():
        sid = rec["skill_id"]
        entry = grouped.setdefault(
            sid,
            {
                "source": "lucid_dream",
                "skill_id": sid,
                "provenance": rec["provenance"],
                "tcb_sha256": rec["tcb_sha256"],
                "tasks": [],
            },
        )
        entry["tasks"].append(rec["task_id"])
    rows = [json.dumps(v, sort_keys=True) for _, v in sorted(grouped.items())]
    out.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    return len(rows)

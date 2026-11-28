"""Content-addressed perception cache for ARC grids (stdlib + optional numpy fast-path).

Exposes a drop-in `perceive(g)` compatible with `arc_v36_skills.py`:
returns a dict with `bg`, `H`, `W`, `palette`, `counts`, `objs4`, `objs8`,
`bboxes`, `symmetry_flags`, and `grid_hash`.
"""
from __future__ import annotations

from collections import Counter, OrderedDict, deque
import hashlib
import struct
import time
from types import MappingProxyType
from typing import Any

try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover - stdlib fallback
    _np = None


def to_rows(g: Any) -> list[list[int]]:
    """Convert a numpy ndarray or nested sequence to list[list[int]]."""
    if _np is not None and isinstance(g, _np.ndarray):
        return g.tolist()
    return [[int(v) for v in row] for row in g]


def copy_grid(g: Any) -> Any:
    """Return an isolated copy of a grid (ndarray or nested list)."""
    if _np is not None and isinstance(g, _np.ndarray):
        return g.copy()
    return [list(row) for row in g]


def grid_shape(g: Any) -> tuple[int, int]:
    """Return (H, W) for a 2D grid."""
    if _np is not None and isinstance(g, _np.ndarray):
        if g.ndim != 2:
            raise ValueError(f"Expected 2D grid, got ndim={g.ndim}")
        return int(g.shape[0]), int(g.shape[1])
    h = len(g)
    w = len(g[0]) if h > 0 else 0
    return h, w


def grid_hash(g: Any) -> str:
    """Compute a deterministic SHA-256 hex digest over grid shape and cell values."""
    h = hashlib.sha256()
    if _np is not None and isinstance(g, _np.ndarray):
        arr = _np.ascontiguousarray(g, dtype=_np.int16)
        h.update(struct.pack("<II", arr.shape[0], arr.shape[1]))
        h.update(arr.tobytes())
        return h.hexdigest()
    rows = g
    rh = len(rows)
    rw = len(rows[0]) if rh > 0 else 0
    h.update(struct.pack("<II", rh, rw))
    buf = bytearray()
    for row in rows:
        for v in row:
            buf.extend(struct.pack("<h", int(v)))
    h.update(buf)
    return h.hexdigest()


def _extract_components(
    rows: list[list[int]], h: int, w: int, bg: int, eight_conn: bool
) -> list[dict[str, Any]]:
    """Extract 4- or 8-connected non-background components with half-open bboxes."""
    visited = [[False] * w for _ in range(h)]
    dirs = (
        ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
        if eight_conn
        else ((-1, 0), (1, 0), (0, -1), (0, 1))
    )
    objs: list[dict[str, Any]] = []
    for r in range(h):
        row_r = rows[r]
        vis_r = visited[r]
        for c in range(w):
            if vis_r[c]:
                continue
            col = row_r[c]
            if col == bg:
                continue
            vis_r[c] = True
            q = deque([(r, c)])
            cells: list[tuple[int, int]] = []
            r0 = r1 = r
            c0 = c1 = c
            while q:
                cr, cc = q.popleft()
                cells.append((cr, cc))
                if cr < r0:
                    r0 = cr
                if cr > r1:
                    r1 = cr
                if cc < c0:
                    c0 = cc
                if cc > c1:
                    c1 = cc
                for dr, dc in dirs:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc] and rows[nr][nc] == col:
                        visited[nr][nc] = True
                        q.append((nr, nc))
            objs.append(
                MappingProxyType(
                    {
                        "color": int(col),
                        "area": len(cells),
                        "bbox": (r0, r1 + 1, c0, c1 + 1),
                        "cells": tuple(cells),
                    }
                )
            )
    return tuple(objs)


def _compute_symmetry_flags(rows: list[list[int]], h: int, w: int) -> MappingProxyType[str, bool]:
    """Compute horizontal, vertical, 180-deg rotational, and transpose symmetry flags."""
    if h == 0 or w == 0:
        return MappingProxyType({"h": True, "v": True, "rot180": True, "transpose": True})
    sym_v = all(rows[r] == rows[h - 1 - r] for r in range(h // 2))
    sym_h = all(rows[r][c] == rows[r][w - 1 - c] for r in range(h) for c in range(w // 2))
    sym_rot180 = all(
        rows[r][c] == rows[h - 1 - r][w - 1 - c] for r in range(h) for c in range(w)
    )
    sym_t = h == w and all(rows[r][c] == rows[c][r] for r in range(h) for c in range(r + 1, w))
    return MappingProxyType({"h": sym_h, "v": sym_v, "rot180": sym_rot180, "transpose": sym_t})


def compute_lattice(g: Any, ghash: str | None = None) -> MappingProxyType[str, Any]:
    """Compute a full frozen perception lattice for a 2D grid without caching."""
    rows = to_rows(g)
    h = len(rows)
    w = len(rows[0]) if h > 0 else 0
    counts: Counter[int] = Counter()
    bboxes: dict[int, list[int]] = {}
    for r in range(h):
        row_r = rows[r]
        for c in range(w):
            v = row_r[c]
            counts[v] += 1
            bb = bboxes.get(v)
            if bb is None:
                bboxes[v] = [r, r + 1, c, c + 1]
            else:
                if r < bb[0]:
                    bb[0] = r
                if r + 1 > bb[1]:
                    bb[1] = r + 1
                if c < bb[2]:
                    bb[2] = c
                if c + 1 > bb[3]:
                    bb[3] = c + 1
    bg = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0] if counts else 0
    palette = tuple(sorted(counts.keys()))
    objs4 = _extract_components(rows, h, w, bg, eight_conn=False)
    objs8 = _extract_components(rows, h, w, bg, eight_conn=True)
    sym = _compute_symmetry_flags(rows, h, w)
    return MappingProxyType(
        {
            "bg": int(bg),
            "H": h,
            "W": w,
            "palette": palette,
            "counts": MappingProxyType(dict(counts)),
            "objs4": objs4,
            "objs8": objs8,
            "bboxes": MappingProxyType({int(k): tuple(v) for k, v in bboxes.items()}),
            "symmetry_flags": sym,
            "grid_hash": ghash or grid_hash(rows),
        }
    )


class PerceptionCache:
    """Content-addressed LRU cache mapping grid_sha256 -> perception lattice."""

    def __init__(self, maxsize: int = 4096) -> None:
        self.maxsize = max(1, int(maxsize))
        self._store: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.compute_sec = 0.0

    def perceive(self, g: Any) -> dict[str, Any]:
        key = grid_hash(g)
        cached = self._store.get(key)
        if cached is not None:
            self.hits += 1
            self._store.move_to_end(key)
            return cached
        self.misses += 1
        t0 = time.perf_counter()
        lat = compute_lattice(g, ghash=key)
        self.compute_sec += time.perf_counter() - t0
        self._store[key] = lat
        if len(self._store) > self.maxsize:
            self._store.popitem(last=False)
        return lat

    def reset(self) -> None:
        self._store.clear()
        self.hits = 0
        self.misses = 0
        self.compute_sec = 0.0

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "total": total,
            "hit_rate": round(self.hits / total, 4) if total else 0.0,
            "entries": len(self._store),
            "compute_sec": round(self.compute_sec, 6),
        }


DEFAULT_CACHE = PerceptionCache()


def perceive(g: Any) -> dict[str, Any]:
    """Drop-in memoized `perceive(g)` compatible with `arc_v36_skills.py`."""
    return DEFAULT_CACHE.perceive(g)


def cache_stats() -> dict[str, Any]:
    return DEFAULT_CACHE.stats()


def reset_cache() -> None:
    DEFAULT_CACHE.reset()

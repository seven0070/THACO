"""Frozen compositional DSL primitives for 2D Grids and 1D Sequences."""

from __future__ import annotations

import hashlib
import inspect
from typing import Callable, Dict, List, Sequence, Tuple, Union

Grid = Tuple[Tuple[int, ...], ...]
Seq = Tuple[int, ...]
Value = Union[Grid, Seq]

MAX_GRID_DIM = 32
MAX_SEQ_LEN = 64
MAX_ABS_INT = 100000


def to_grid(raw: Sequence[Sequence[int]]) -> Grid:
    return tuple(tuple(int(c) for c in row) for row in raw)


def to_seq(raw: Sequence[int]) -> Seq:
    return tuple(int(x) for x in raw)


def _check_grid(g: Grid) -> Grid:
    if not g or not g[0]:
        raise ValueError("Empty grid")
    h, w = len(g), len(g[0])
    if h > MAX_GRID_DIM or w > MAX_GRID_DIM:
        raise ValueError(f"Grid exceeds bounds: {h}x{w}")
    for row in g:
        if len(row) != w:
            raise ValueError("Ragged grid")
    return g


def _check_seq(s: Seq) -> Seq:
    if len(s) == 0 or len(s) > MAX_SEQ_LEN:
        raise ValueError(f"Seq length out of bounds: {len(s)}")
    for x in s:
        if abs(x) > MAX_ABS_INT:
            raise ValueError(f"Seq value out of bounds: {x}")
    return s


# =============================================================================
# 12 Atomic Grid Primitives (Pure, Immutable, Zero Per-Task Solvers)
# =============================================================================

def rot90(g: Grid) -> Grid:
    g = _check_grid(g)
    h, w = len(g), len(g[0])
    return tuple(tuple(g[h - 1 - r][c] for r in range(h)) for c in range(w))


def rot180(g: Grid) -> Grid:
    g = _check_grid(g)
    return tuple(tuple(reversed(row)) for row in reversed(g))


def rot270(g: Grid) -> Grid:
    g = _check_grid(g)
    h, w = len(g), len(g[0])
    return tuple(tuple(g[r][w - 1 - c] for r in range(h)) for c in range(w))


def flip_h(g: Grid) -> Grid:
    g = _check_grid(g)
    return tuple(tuple(reversed(row)) for row in g)


def flip_v(g: Grid) -> Grid:
    g = _check_grid(g)
    return tuple(reversed(g))


def transpose(g: Grid) -> Grid:
    g = _check_grid(g)
    h, w = len(g), len(g[0])
    return tuple(tuple(g[r][c] for r in range(h)) for c in range(w))


def crop_nonbg(g: Grid) -> Grid:
    g = _check_grid(g)
    h, w = len(g), len(g[0])
    rows = [r for r in range(h) if any(g[r][c] != 0 for c in range(w))]
    cols = [c for c in range(w) if any(g[r][c] != 0 for r in range(h))]
    if not rows or not cols:
        return g
    r0, r1 = rows[0], rows[-1]
    c0, c1 = cols[0], cols[-1]
    return tuple(tuple(g[r][c0 : c1 + 1]) for r in range(r0, r1 + 1))


def invert_binary(g: Grid) -> Grid:
    g = _check_grid(g)
    return tuple(tuple(1 if v == 0 else 0 for v in row) for row in g)


def recolor_shift(g: Grid) -> Grid:
    g = _check_grid(g)
    return tuple(tuple(0 if v == 0 else ((v % 9) + 1) for v in row) for row in g)


def gravity_down(g: Grid) -> Grid:
    g = _check_grid(g)
    h, w = len(g), len(g[0])
    cols: List[List[int]] = []
    for c in range(w):
        nz = [g[r][c] for r in range(h) if g[r][c] != 0]
        padded = [0] * (h - len(nz)) + nz
        cols.append(padded)
    return tuple(tuple(cols[c][r] for c in range(w)) for r in range(h))


def tile_2x2(g: Grid) -> Grid:
    g = _check_grid(g)
    h, w = len(g), len(g[0])
    if h * 2 > MAX_GRID_DIM or w * 2 > MAX_GRID_DIM:
        raise ValueError("tile_2x2 exceeds MAX_GRID_DIM")
    half = tuple(row + row for row in g)
    return half + half


def border_frame(g: Grid) -> Grid:
    g = _check_grid(g)
    h, w = len(g), len(g[0])
    if h + 2 > MAX_GRID_DIM or w + 2 > MAX_GRID_DIM:
        raise ValueError("border_frame exceeds MAX_GRID_DIM")
    top_bot = tuple([1] * (w + 2))
    middle = tuple((1,) + row + (1,) for row in g)
    return (top_bot,) + middle + (top_bot,)


# =============================================================================
# 8 Atomic Sequence Primitives (Pure, Immutable, Zero Per-Task Solvers)
# =============================================================================

def diff(s: Seq) -> Seq:
    s = _check_seq(s)
    if len(s) < 2:
        return s
    return _check_seq(tuple(s[i + 1] - s[i] for i in range(len(s) - 1)))


def cumsum(s: Seq) -> Seq:
    s = _check_seq(s)
    out: List[int] = []
    acc = 0
    for x in s:
        acc += x
        out.append(acc)
    return _check_seq(tuple(out))


def reverse(s: Seq) -> Seq:
    s = _check_seq(s)
    return tuple(reversed(s))


def scale2(s: Seq) -> Seq:
    s = _check_seq(s)
    return _check_seq(tuple(x * 2 for x in s))


def add1(s: Seq) -> Seq:
    s = _check_seq(s)
    return _check_seq(tuple(x + 1 for x in s))


def shift_right(s: Seq) -> Seq:
    s = _check_seq(s)
    if len(s) <= 1:
        return s
    return (s[-1],) + s[:-1]


def mod5(s: Seq) -> Seq:
    s = _check_seq(s)
    return tuple(x % 5 for x in s)


def abs_val(s: Seq) -> Seq:
    s = _check_seq(s)
    return tuple(abs(x) for x in s)


GRID_OPS: Tuple[str, ...] = (
    "rot90",
    "rot180",
    "rot270",
    "flip_h",
    "flip_v",
    "transpose",
    "crop_nonbg",
    "invert_binary",
    "recolor_shift",
    "gravity_down",
    "tile_2x2",
    "border_frame",
)

SEQ_OPS: Tuple[str, ...] = (
    "diff",
    "cumsum",
    "reverse",
    "scale2",
    "add1",
    "shift_right",
    "mod5",
    "abs_val",
)

ALL_OPS: Tuple[str, ...] = GRID_OPS + SEQ_OPS
OP_TO_IDX: Dict[str, int] = {op: i for i, op in enumerate(ALL_OPS)}
IDX_TO_OP: Dict[int, str] = {i: op for i, op in enumerate(ALL_OPS)}

GRID_OP_FUNCS: Dict[str, Callable[[Grid], Grid]] = {
    "rot90": rot90,
    "rot180": rot180,
    "rot270": rot270,
    "flip_h": flip_h,
    "flip_v": flip_v,
    "transpose": transpose,
    "crop_nonbg": crop_nonbg,
    "invert_binary": invert_binary,
    "recolor_shift": recolor_shift,
    "gravity_down": gravity_down,
    "tile_2x2": tile_2x2,
    "border_frame": border_frame,
}

SEQ_OP_FUNCS: Dict[str, Callable[[Seq], Seq]] = {
    "diff": diff,
    "cumsum": cumsum,
    "reverse": reverse,
    "scale2": scale2,
    "add1": add1,
    "shift_right": shift_right,
    "mod5": mod5,
    "abs_val": abs_val,
}

# Ops that commute cleanly with arbitrary non-zero color bijections (permutations of 1..9)
COLOR_EQUIVARIANT_GRID_OPS = frozenset({
    "rot90",
    "rot180",
    "rot270",
    "flip_h",
    "flip_v",
    "transpose",
    "crop_nonbg",
    "gravity_down",
    "tile_2x2",
})


def ops_for_domain(domain: str) -> Tuple[str, ...]:
    if domain == "GRID":
        return GRID_OPS
    if domain == "SEQ":
        return SEQ_OPS
    raise ValueError(f"Unknown domain: {domain}")


def apply_op(op_name: str, domain: str, value: Value) -> Value:
    if domain == "GRID":
        fn = GRID_OP_FUNCS.get(op_name)
        if fn is None:
            raise ValueError(f"Unknown GRID op: {op_name}")
        return fn(value)  # type: ignore[arg-type]
    if domain == "SEQ":
        fn = SEQ_OP_FUNCS.get(op_name)
        if fn is None:
            raise ValueError(f"Unknown SEQ op: {op_name}")
        return fn(value)  # type: ignore[arg-type]
    raise ValueError(f"Unknown domain: {domain}")


def compute_primitives_sha256() -> str:
    src = inspect.getsource(inspect.getmodule(rot90))
    return hashlib.sha256(src.encode("utf-8")).hexdigest()

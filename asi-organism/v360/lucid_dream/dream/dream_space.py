"""Fast in-memory Dream Space: counterfactuals, synthetic tasks, and residual mutators."""
from __future__ import annotations

import random
from typing import Any, Callable, Sequence

from ..tcb.perception_cache import DEFAULT_CACHE, PerceptionCache, grid_shape, to_rows
from ..tcb.reality_gate import Provenance, Residual, TaskView


# --- Pure-Python D4 Dihedral & Grid Primitives ---

def identity(g: Any) -> list[list[int]]:
    return to_rows(g)


def rot90(g: Any) -> list[list[int]]:
    rows = to_rows(g)
    if not rows:
        return []
    h, w = len(rows), len(rows[0])
    return [[rows[h - 1 - r][c] for r in range(h)] for c in range(w)]


def rot180(g: Any) -> list[list[int]]:
    rows = to_rows(g)
    return [list(reversed(r)) for r in reversed(rows)]


def rot270(g: Any) -> list[list[int]]:
    rows = to_rows(g)
    if not rows:
        return []
    h, w = len(rows), len(rows[0])
    return [[rows[r][w - 1 - c] for r in range(h)] for c in range(w)]


def flip_h(g: Any) -> list[list[int]]:
    return [list(reversed(r)) for r in to_rows(g)]


def flip_v(g: Any) -> list[list[int]]:
    return list(reversed(to_rows(g)))


def transpose(g: Any) -> list[list[int]]:
    rows = to_rows(g)
    if not rows:
        return []
    h, w = len(rows), len(rows[0])
    return [[rows[r][c] for r in range(h)] for c in range(w)]


def anti_transpose(g: Any) -> list[list[int]]:
    return rot90(flip_h(g))


D4_OPS: dict[str, Callable[[Any], list[list[int]]]] = {
    "rot90": rot90,
    "rot180": rot180,
    "rot270": rot270,
    "flip_h": flip_h,
    "flip_v": flip_v,
    "transpose": transpose,
    "anti_transpose": anti_transpose,
}


def permute_colors(g: Any, mapping: dict[int, int]) -> list[list[int]]:
    return [[mapping.get(v, v) for v in row] for row in to_rows(g)]


def scale_grid(g: Any, factor: int = 2) -> list[list[int]]:
    rows = to_rows(g)
    if factor <= 1:
        return rows
    out: list[list[int]] = []
    for row in rows:
        expanded = [v for v in row for _ in range(factor)]
        for _ in range(factor):
            out.append(list(expanded))
    return out


# --- Perception-backed Built-in ARC Skills (stdlib, uses PerceptionCache) ---

def crop_nonbg(g: Any, cache: PerceptionCache = DEFAULT_CACHE) -> list[list[int]]:
    lat = cache.perceive(g)
    rows = to_rows(g)
    objs = lat["objs4"]
    if not objs:
        return rows
    r0 = min(o["bbox"][0] for o in objs)
    r1 = max(o["bbox"][1] for o in objs)
    c0 = min(o["bbox"][2] for o in objs)
    c1 = max(o["bbox"][3] for o in objs)
    return [rows[r][c0:c1] for r in range(r0, r1)]


def mirror_complete_h(g: Any, cache: PerceptionCache = DEFAULT_CACHE) -> list[list[int]]:
    lat = cache.perceive(g)
    bg = lat["bg"]
    rows = to_rows(g)
    h, w = lat["H"], lat["W"]
    out = [list(r) for r in rows]
    for r in range(h):
        for c in range(w):
            if out[r][c] == bg and out[r][w - 1 - c] != bg:
                out[r][c] = out[r][w - 1 - c]
    return out


def mirror_complete_v(g: Any, cache: PerceptionCache = DEFAULT_CACHE) -> list[list[int]]:
    lat = cache.perceive(g)
    bg = lat["bg"]
    rows = to_rows(g)
    h, w = lat["H"], lat["W"]
    out = [list(r) for r in rows]
    for r in range(h):
        for c in range(w):
            if out[r][c] == bg and out[h - 1 - r][c] != bg:
                out[r][c] = out[h - 1 - r][c]
    return out


def gravity_down(g: Any, cache: PerceptionCache = DEFAULT_CACHE) -> list[list[int]]:
    lat = cache.perceive(g)
    bg = lat["bg"]
    rows = to_rows(g)
    h, w = lat["H"], lat["W"]
    out = [[bg] * w for _ in range(h)]
    for c in range(w):
        col_vals = [rows[r][c] for r in range(h) if rows[r][c] != bg]
        offset = h - len(col_vals)
        for i, v in enumerate(col_vals):
            out[offset + i][c] = v
    return out


def gravity_right(g: Any, cache: PerceptionCache = DEFAULT_CACHE) -> list[list[int]]:
    lat = cache.perceive(g)
    bg = lat["bg"]
    rows = to_rows(g)
    h, w = lat["H"], lat["W"]
    out = []
    for r in range(h):
        vals = [v for v in rows[r] if v != bg]
        out.append([bg] * (w - len(vals)) + vals)
    return out


def fill_obj_bboxes(g: Any, cache: PerceptionCache = DEFAULT_CACHE) -> list[list[int]]:
    lat = cache.perceive(g)
    rows = to_rows(g)
    out = [list(r) for r in rows]
    for obj in lat["objs4"]:
        r0, r1, c0, c1 = obj["bbox"]
        col = obj["color"]
        for r in range(r0, r1):
            for c in range(c0, c1):
                out[r][c] = col
    return out


def keep_largest_obj(g: Any, cache: PerceptionCache = DEFAULT_CACHE) -> list[list[int]]:
    lat = cache.perceive(g)
    bg = lat["bg"]
    h, w = lat["H"], lat["W"]
    objs = lat["objs8"]
    out = [[bg] * w for _ in range(h)]
    if not objs:
        return out
    best = max(objs, key=lambda o: (o["area"], -o["color"]))
    for r, c in best["cells"]:
        out[r][c] = best["color"]
    return out


def recolor_singletons_to_dominant(g: Any, cache: PerceptionCache = DEFAULT_CACHE) -> list[list[int]]:
    lat = cache.perceive(g)
    bg = lat["bg"]
    rows = to_rows(g)
    out = [list(r) for r in rows]
    non_bg = {k: v for k, v in lat["counts"].items() if k != bg}
    if not non_bg:
        return out
    dom = max(non_bg.items(), key=lambda kv: (kv[1], -kv[0]))[0]
    for obj in lat["objs4"]:
        if obj["area"] == 1:
            r, c = obj["cells"][0]
            out[r][c] = dom
    return out


def tile_2x2(g: Any, cache: PerceptionCache = DEFAULT_CACHE) -> list[list[int]]:
    _ = cache.perceive(g)
    rows = to_rows(g)
    doubled = [row + row for row in rows]
    return doubled + [list(r) for r in doubled]


def scale_2x(g: Any, cache: PerceptionCache = DEFAULT_CACHE) -> list[list[int]]:
    _ = cache.perceive(g)
    return scale_grid(g, 2)


def outline_objects(g: Any, cache: PerceptionCache = DEFAULT_CACHE) -> list[list[int]]:
    lat = cache.perceive(g)
    bg = lat["bg"]
    rows = to_rows(g)
    h, w = lat["H"], lat["W"]
    out = [[bg] * w for _ in range(h)]
    for obj in lat["objs4"]:
        cset = set(obj["cells"])
        col = obj["color"]
        for r, c in cset:
            if any((r + dr, c + dc) not in cset for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))):
                out[r][c] = col
    return out


def invert_fg_bg(g: Any, cache: PerceptionCache = DEFAULT_CACHE) -> list[list[int]]:
    lat = cache.perceive(g)
    bg = lat["bg"]
    rows = to_rows(g)
    non_bg = [c for c in lat["palette"] if c != bg]
    fg = non_bg[0] if non_bg else 1
    return [[fg if v == bg else bg for v in row] for row in rows]


def _make_perceiving_d4(fn: Callable[[Any], list[list[int]]]) -> Callable[[Any], list[list[int]]]:
    def wrapped(g: Any, cache: PerceptionCache = DEFAULT_CACHE) -> list[list[int]]:
        _ = cache.perceive(g)
        return fn(g)
    wrapped.__name__ = fn.__name__
    return wrapped


BUILTIN_SKILLS: dict[str, Callable[[Any], list[list[int]]]] = {
    "rot90": _make_perceiving_d4(rot90),
    "rot180": _make_perceiving_d4(rot180),
    "rot270": _make_perceiving_d4(rot270),
    "flip_h": _make_perceiving_d4(flip_h),
    "flip_v": _make_perceiving_d4(flip_v),
    "transpose": _make_perceiving_d4(transpose),
    "anti_transpose": _make_perceiving_d4(anti_transpose),
    "crop_nonbg": crop_nonbg,
    "mirror_complete_h": mirror_complete_h,
    "mirror_complete_v": mirror_complete_v,
    "gravity_down": gravity_down,
    "gravity_right": gravity_right,
    "fill_obj_bboxes": fill_obj_bboxes,
    "keep_largest_obj": keep_largest_obj,
    "recolor_singletons_to_dominant": recolor_singletons_to_dominant,
    "tile_2x2": tile_2x2,
    "scale_2x": scale_2x,
    "outline_objects": outline_objects,
    "invert_fg_bg": invert_fg_bg,
}


# --- Counterfactual Generator ---

def generate_counterfactuals(
    task_view: TaskView,
    rng_seed: int = 0,
    max_variants: int = 6,
) -> list[TaskView]:
    """Generate D4, bijective color-permuted, and scaled counterfactuals."""
    rng = random.Random(rng_seed)
    variants: list[TaskView] = []

    # 1. D4 equivariant transforms
    for op_name in ("rot90", "flip_h", "flip_v", "rot180"):
        if len(variants) >= max_variants:
            break
        op = D4_OPS[op_name]
        pairs = tuple((op(a), op(b)) for a, b in task_view.train_pairs)
        variants.append(
            TaskView(
                task_id=f"{task_view.task_id}__cf_{op_name}",
                train_pairs=pairs,
                test_inputs=tuple(op(x) for x in task_view.test_inputs),
                provenance=Provenance.DREAM_COUNTERFACTUAL,
            )
        )

    # 2. Bijective color permutation (preserving 0 as background)
    if len(variants) < max_variants:
        colors = list(range(1, 10))
        shuffled = list(colors)
        rng.shuffle(shuffled)
        cmap = {0: 0, **dict(zip(colors, shuffled))}
        pairs = tuple((permute_colors(a, cmap), permute_colors(b, cmap)) for a, b in task_view.train_pairs)
        variants.append(
            TaskView(
                task_id=f"{task_view.task_id}__cf_colorperm",
                train_pairs=pairs,
                test_inputs=tuple(permute_colors(x, cmap) for x in task_view.test_inputs),
                provenance=Provenance.DREAM_COUNTERFACTUAL,
            )
        )

    # 3. 2x scale stress (skip if grids already large)
    if len(variants) < max_variants:
        max_dim = max((max(grid_shape(a)) for a, _ in task_view.train_pairs), default=0)
        if max_dim <= 12:
            pairs = tuple((scale_grid(a, 2), scale_grid(b, 2)) for a, b in task_view.train_pairs)
            variants.append(
                TaskView(
                    task_id=f"{task_view.task_id}__cf_scale2x",
                    train_pairs=pairs,
                    test_inputs=tuple(scale_grid(x, 2) for x in task_view.test_inputs),
                    provenance=Provenance.DREAM_COUNTERFACTUAL,
                )
            )

    return variants[:max_variants]


# --- Residual-Driven Mutator ---

def _infer_color_remap(pred_rows: list[list[int]], target_rows: list[list[int]]) -> dict[int, int] | None:
    if len(pred_rows) != len(target_rows) or not pred_rows or len(pred_rows[0]) != len(target_rows[0]):
        return None
    mapping: dict[int, int] = {}
    for pr, tr in zip(pred_rows, target_rows):
        for pv, tv in zip(pr, tr):
            if pv in mapping and mapping[pv] != tv:
                return None
            mapping[pv] = tv
    return mapping if any(k != v for k, v in mapping.items()) else None


def propose_residual_mutations(
    base_name: str,
    base_fn: Callable[[Any], list[list[int]]],
    residual: Residual,
    train_pairs: Sequence[tuple[Any, Any]],
    cache: PerceptionCache = DEFAULT_CACHE,
) -> list[tuple[str, Callable[[Any], list[list[int]]]]]:
    """Propose targeted wrappers guided by a structured `Residual`."""
    if not train_pairs or residual.error is not None:
        return []
    proposals: list[tuple[str, Callable[[Any], list[list[int]]]]] = []
    idx = min(residual.failed_pair_idx, len(train_pairs) - 1)
    inp0, tgt0 = train_pairs[idx]
    try:
        pred0 = to_rows(base_fn(inp0))
    except Exception:
        return []

    dh, dw = residual.shape_delta
    if (dh, dw) != (0, 0):
        # Crop non-bg if pred is larger than target
        if dh >= 0 and dw >= 0:
            proposals.append(
                (f"{base_name}__crop_nonbg", lambda g, f=base_fn: crop_nonbg(f(g), cache))
            )
            th, tw = grid_shape(tgt0)
            proposals.append(
                (
                    f"{base_name}__crop_tl_{th}x{tw}",
                    lambda g, f=base_fn, _h=th, _w=tw: [row[:_w] for row in to_rows(f(g))[:_h]],
                )
            )
        # Pad or tile if pred is smaller than target
        if dh <= 0 and dw <= 0:
            ph, pw = grid_shape(pred0)
            th, tw = grid_shape(tgt0)
            if ph > 0 and pw > 0 and th == ph * 2 and tw == pw * 2:
                proposals.append(
                    (f"{base_name}__tile2x2", lambda g, f=base_fn: tile_2x2(f(g), cache))
                )
                proposals.append(
                    (f"{base_name}__scale2x", lambda g, f=base_fn: scale_2x(f(g), cache))
                )
            pad_h, pad_w = max(0, -dh), max(0, -dw)
            bg = cache.perceive(tgt0)["bg"]
            proposals.append(
                (
                    f"{base_name}__pad_{pad_h}x{pad_w}",
                    lambda g, f=base_fn, _ph=pad_h, _pw=pad_w, _bg=bg: [
                        row + [_bg] * _pw for row in to_rows(f(g))
                    ]
                    + [[_bg] * (grid_shape(f(g))[1] + _pw) for _ in range(_ph)],
                )
            )

    # Palette delta -> infer exact color remap
    if (dh, dw) == (0, 0) and (residual.palette_extra or residual.palette_missing):
        cmap = _infer_color_remap(pred0, to_rows(tgt0))
        if cmap is not None:
            proposals.append(
                (f"{base_name}__remap", lambda g, f=base_fn, _m=dict(cmap): permute_colors(f(g), _m))
            )

    # Small Hamming residual -> symmetry completion or singleton cleanup
    if (dh, dw) == (0, 0) and 0.0 < residual.hamming_ratio <= 0.25:
        proposals.append(
            (f"{base_name}__sym_h", lambda g, f=base_fn: mirror_complete_h(f(g), cache))
        )
        proposals.append(
            (f"{base_name}__sym_v", lambda g, f=base_fn: mirror_complete_v(f(g), cache))
        )
        proposals.append(
            (f"{base_name}__recolor_sing", lambda g, f=base_fn: recolor_singletons_to_dominant(f(g), cache))
        )

    return proposals


# --- Synthetic Dream Task Generator ---

def _random_sparse_grid(rng: random.Random, h: int, w: int, colors: Sequence[int], density: float = 0.28) -> list[list[int]]:
    grid = [[0] * w for _ in range(h)]
    for r in range(h):
        for c in range(w):
            if rng.random() < density:
                grid[r][c] = rng.choice(colors)
    # Guarantee at least 2 non-bg pixels
    grid[rng.randrange(h)][rng.randrange(w)] = colors[0]
    grid[rng.randrange(h)][rng.randrange(w)] = colors[-1]
    return grid


def generate_synthetic_dreams(seed: int = 42, n_tasks: int = 18) -> list[TaskView]:
    """Generate deterministic ARC-style tasks (single-op + compositional) for fast dreaming."""
    rng = random.Random(seed)
    specs: list[tuple[str, Callable[[Any], list[list[int]]], tuple[int, int]]] = [
        ("dream_rot90", BUILTIN_SKILLS["rot90"], (6, 6)),
        ("dream_flip_h", BUILTIN_SKILLS["flip_h"], (6, 7)),
        ("dream_flip_v", BUILTIN_SKILLS["flip_v"], (7, 6)),
        ("dream_crop_nonbg", BUILTIN_SKILLS["crop_nonbg"], (8, 8)),
        ("dream_mirror_h", BUILTIN_SKILLS["mirror_complete_h"], (7, 8)),
        ("dream_mirror_v", BUILTIN_SKILLS["mirror_complete_v"], (8, 7)),
        ("dream_gravity_down", BUILTIN_SKILLS["gravity_down"], (7, 7)),
        ("dream_gravity_right", BUILTIN_SKILLS["gravity_right"], (7, 7)),
        ("dream_fill_bboxes", BUILTIN_SKILLS["fill_obj_bboxes"], (8, 8)),
        ("dream_largest_obj", BUILTIN_SKILLS["keep_largest_obj"], (8, 8)),
        ("dream_recolor_sing", BUILTIN_SKILLS["recolor_singletons_to_dominant"], (7, 7)),
        ("dream_tile_2x2", BUILTIN_SKILLS["tile_2x2"], (4, 4)),
        ("dream_scale_2x", BUILTIN_SKILLS["scale_2x"], (4, 4)),
        ("dream_outline", BUILTIN_SKILLS["outline_objects"], (8, 8)),
        ("dream_invert", BUILTIN_SKILLS["invert_fg_bg"], (6, 6)),
        # Compositional / residual-driven tasks (require Sleep phase to solve!)
        ("dream_comp_rot90_crop", lambda g: crop_nonbg(rot90(g)), (8, 8)),
        ("dream_comp_flip_h_remap", lambda g: permute_colors(flip_h(g), {1: 4, 2: 5, 3: 6}), (6, 6)),
        ("dream_comp_grav_mirror_h", lambda g: mirror_complete_h(gravity_down(g)), (7, 7)),
    ]

    tasks: list[TaskView] = []
    for i in range(n_tasks):
        name, fn, (bh, bw) = specs[i % len(specs)]
        colors = [1, 2, 3] if "invert" not in name else [2]
        pairs = []
        for k in range(3):
            g = _random_sparse_grid(rng, bh + (k % 2), bw + ((k + 1) % 2), colors)
            pairs.append((g, fn(g)))
        test_in = _random_sparse_grid(rng, bh, bw, colors)
        tasks.append(
            TaskView.from_raw(
                task_id=f"{name}_{i:02d}",
                train_pairs=pairs,
                test_inputs=(test_in,),
                provenance=Provenance.DREAM_SYNTH,
            )
        )
    return tasks

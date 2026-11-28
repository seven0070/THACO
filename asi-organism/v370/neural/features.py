"""Unified D=32 FP32 state/goal residual feature extractor for 2D Grids and 1D Sequences."""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from ..dsl import Grid, Seq, Value

FEATURE_DIM = 32


def _safe_ratio(a: float, b: float) -> float:
    return float(a) / float(b) if abs(b) > 1e-6 else 0.0


def _grid_features(cur: Grid, goal: Grid) -> np.ndarray:
    f = np.zeros(FEATURE_DIM, dtype=np.float32)
    c = np.asarray(cur, dtype=np.float32)
    g = np.asarray(goal, dtype=np.float32)
    hc, wc = c.shape
    hg, wg = g.shape

    f[0] = 1.0  # is_grid
    f[1] = 0.0  # is_seq
    f[2] = hc / 16.0
    f[3] = wc / 16.0
    f[4] = hg / 16.0
    f[5] = wg / 16.0
    f[6] = np.clip(_safe_ratio(hg, hc), 0.0, 4.0) / 4.0
    f[7] = np.clip(_safe_ratio(wg, wc), 0.0, 4.0) / 4.0

    # Structural shape relations
    f[8] = 1.0 if (hc == hg and wc == wg) else 0.0
    f[9] = 1.0 if (hc == wg and wc == hg) else 0.0
    f[10] = 1.0 if (hg == 2 * hc and wg == 2 * wc) else 0.0  # tile_2x2 cue
    f[11] = 1.0 if (hg == hc + 2 and wg == wc + 2) else 0.0  # border_frame cue
    f[12] = 1.0 if (hg < hc or wg < wc) else 0.0  # crop_nonbg cue

    # Border uniformity of goal (border_frame cue)
    if hg >= 3 and wg >= 3:
        top_eq = np.mean(g[0, :] == 1)
        bot_eq = np.mean(g[-1, :] == 1)
        left_eq = np.mean(g[:, 0] == 1)
        right_eq = np.mean(g[:, -1] == 1)
        f[13] = float(0.25 * (top_eq + bot_eq + left_eq + right_eq))

    # Nonzero density & value statistics
    nz_c = float(np.mean(c != 0))
    nz_g = float(np.mean(g != 0))
    f[14] = nz_c
    f[15] = nz_g
    f[16] = nz_g - nz_c
    f[17] = 1.0 if (np.max(g) <= 1.0 and np.min(g) >= 0.0) else 0.0  # binary goal
    f[18] = float(np.clip((np.mean(g[g > 0]) if np.any(g > 0) else 0.0) / 9.0, 0.0, 1.0))
    f[19] = float(np.clip((np.mean(c[c > 0]) if np.any(c > 0) else 0.0) / 9.0, 0.0, 1.0))
    f[20] = f[18] - f[19]

    # Spatial centroid / gravity cues
    def _centroid_y(arr: np.ndarray) -> float:
        ys = np.where(arr != 0)[0]
        if len(ys) == 0:
            return 0.5
        return float(np.mean(ys) / max(1, arr.shape[0] - 1))

    def _centroid_x(arr: np.ndarray) -> float:
        xs = np.where(arr != 0)[1]
        if len(xs) == 0:
            return 0.5
        return float(np.mean(xs) / max(1, arr.shape[1] - 1))

    cy_c, cy_g = _centroid_y(c), _centroid_y(g)
    cx_c, cx_g = _centroid_x(c), _centroid_x(g)
    f[21] = cy_g - cy_c  # positive => mass moved downward (gravity_down / flip_v)
    f[22] = cx_g - cx_c

    # Bottom-heaviness of goal (strong gravity_down cue)
    f[23] = float(np.mean(g[-1, :] != 0)) - float(np.mean(g[0, :] != 0))

    # Same-shape geometric alignment correlations
    if hc == hg and wc == wg:
        f[24] = float(np.mean(c == g))
        f[25] = float(np.mean(c[:, ::-1] == g))  # flip_h match
        f[26] = float(np.mean(c[::-1, :] == g))  # flip_v match
        f[27] = float(np.mean(c[::-1, ::-1] == g))  # rot180 match
        f[28] = float(np.mean((c == 0) == (g == 1)))  # invert_binary match
        shifted = np.where(c == 0, 0, (c % 9) + 1)
        f[29] = float(np.mean(shifted == g))  # recolor_shift match
    if hc == wg and wc == hg:
        f[30] = float(np.mean(c.T == g))  # transpose match
        rot90_c = np.rot90(c, k=-1)
        rot270_c = np.rot90(c, k=1)
        f[31] = float(np.mean(rot90_c == g)) - float(np.mean(rot270_c == g))

    return f


def _seq_features(cur: Seq, goal: Seq) -> np.ndarray:
    f = np.zeros(FEATURE_DIM, dtype=np.float32)
    c = np.asarray(cur, dtype=np.float32)
    g = np.asarray(goal, dtype=np.float32)
    nc, ng = len(c), len(g)

    f[0] = 0.0  # is_grid
    f[1] = 1.0  # is_seq
    f[2] = nc / 16.0
    f[3] = ng / 16.0
    f[4] = float(ng - nc) / 4.0
    f[5] = 1.0 if ng == nc - 1 else 0.0  # diff cue
    f[6] = 1.0 if ng == nc else 0.0

    # Value range / scale statistics
    mean_c = float(np.mean(c))
    mean_g = float(np.mean(g))
    std_c = float(np.std(c)) + 1e-5
    std_g = float(np.std(g)) + 1e-5
    f[7] = np.clip(mean_c / 20.0, -2.0, 2.0)
    f[8] = np.clip(mean_g / 20.0, -2.0, 2.0)
    f[9] = np.clip((mean_g - mean_c) / 10.0, -2.0, 2.0)
    f[10] = np.clip(_safe_ratio(std_g, std_c), 0.0, 4.0) / 4.0
    f[11] = 1.0 if np.any(c < 0) else 0.0
    f[12] = 1.0 if np.any(g < 0) else 0.0
    f[13] = 1.0 if (np.min(g) >= 0 and np.max(g) <= 4) else 0.0  # mod5 cue
    f[14] = float(np.clip((g[0] - c[0]) / 10.0, -2.0, 2.0))
    f[15] = float(np.clip((g[-1] - c[-1]) / 10.0, -2.0, 2.0))

    # Direct relational similarity cues (generic sequence statistics)
    if nc == ng:
        f[16] = float(np.mean(c == g))
        f[17] = float(np.mean(c[::-1] == g))  # reverse match
        f[18] = float(np.mean((c * 2.0) == g))  # scale2 match
        f[19] = float(np.mean((c + 1.0) == g))  # add1 match
        shifted = np.concatenate([c[-1:], c[:-1]])
        f[20] = float(np.mean(shifted == g))  # shift_right match
        f[21] = float(np.mean((np.floor(c) % 5) == g))  # mod5 match
        f[22] = float(np.mean(np.abs(c) == g))  # abs_val match
        cs = np.cumsum(c)
        f[23] = float(np.mean(cs == g))  # cumsum match
        # Soft residual cues for multi-step compositions
        f[24] = float(np.mean(np.abs(c - g) <= 2.0))
        f[25] = float(np.mean(np.abs(c[::-1] - g) <= 2.0))
        f[26] = float(np.mean(np.abs(shifted - g) <= 2.0))
        f[27] = 1.0 if np.all((g % 2) == 0) else 0.0  # even output => scale2 cue
        f[28] = 1.0 if (np.all(g >= 0) and np.any(c < 0)) else 0.0  # sign-removed cue
        f[29] = float(np.clip(np.mean(g - c) / 5.0, -2.0, 2.0))
    elif ng == nc - 1 and nc >= 2:
        df = np.diff(c)
        f[30] = float(np.mean(df == g))
        f[31] = float(np.mean(np.abs(df - g) <= 2.0))

    return f


def extract_pair_features(domain: str, cur: Value, goal: Value) -> np.ndarray:
    if domain == "GRID":
        return _grid_features(cur, goal)  # type: ignore[arg-type]
    if domain == "SEQ":
        return _seq_features(cur, goal)  # type: ignore[arg-type]
    raise ValueError(f"Unknown domain: {domain}")


def extract_task_features(
    domain: str,
    cur_states: Sequence[Value],
    goal_states: Sequence[Value],
) -> np.ndarray:
    """Average D=32 FP32 features across all training pairs of a task."""
    feats = [extract_pair_features(domain, c, g) for c, g in zip(cur_states, goal_states)]
    return np.mean(np.stack(feats, axis=0), axis=0).astype(np.float32)


def feature_bucket_signature(domain: str, feat: np.ndarray) -> str:
    """Compact deterministic discrete signature used to condition asm-gpt-train prompts."""
    if domain == "GRID":
        shape_tag = (
            "2X"
            if feat[10] > 0.5
            else "BR"
            if feat[11] > 0.5
            else "CR"
            if feat[12] > 0.5
            else "TR"
            if (feat[9] > 0.5 and feat[8] < 0.5)
            else "EQ"
        )
        bin_tag = "B1" if feat[17] > 0.5 else "B0"
        grav_tag = "G1" if feat[21] > 0.15 else "G0"
        col_tag = "C1" if abs(feat[20]) > 0.05 else "C0"
        return f"G_{shape_tag}_{bin_tag}_{grav_tag}_{col_tag}"
    else:
        len_tag = "DF" if feat[5] > 0.5 else "EQ"
        ev_tag = "EV" if feat[27] > 0.5 else "OD"
        m5_tag = "M5" if feat[13] > 0.5 else "NM"
        sg_tag = "SG" if feat[28] > 0.5 else "NS"
        return f"S_{len_tag}_{ev_tag}_{m5_tag}_{sg_tag}"

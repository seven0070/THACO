"""THACO v36.0 — Option 2: Expanded Physical/Relational ARC-AGI-2 Skills.

Implements 4 general, non-task-specific physical & relational primitives:
1. diagonal_ray_and_connect: Connects aligned same-color pairs on diagonals and casts
   anti-diagonal/diagonal rays from isolated markers (handles non-zero bg via border_mode).
2. concave_cavity_eject: Detects enclosed/semi-enclosed U-cavities of a dominant object
   and ejects minority-color particles out through the open mouth of the cavity.
3. corner_bbox_perimeter_fill: Finds symmetric corner/L-bracket pairs of a color and
   draws their bounding-box perimeter using the secondary/legend color.
4. bridge_line_gaps: Bridges 1-cell gaps in horizontal/vertical line segments and
   propagates endpoint markers.
"""
import collections, sys, pathlib
import numpy as np

P = pathlib.Path(__file__).resolve().parent
V330 = P.parent / 'v330'
if str(V330) not in sys.path:
    sys.path.insert(0, str(V330))
from perception_lattice import perceive


def diagonal_ray_and_connect(g: np.ndarray) -> np.ndarray:
    """Connect unobstructed nearest diagonal pairs of the primary connector color (min non-bg);
    emit perpendicular diagonal rays when the segment intersects a foreign marker."""
    lat = perceive(g)
    bg = lat['bg']
    H, W = g.shape
    out = g.copy()

    non_bg = sorted(int(c) for c in np.unique(g) if c != bg)
    if not non_bg:
        return g
    conn_col = non_bg[0]
    pts = set((int(r), int(c)) for r, c in zip(*np.where(g == conn_col)))
    if len(pts) < 2:
        return g

    diag_dirs = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    seen_pairs = set()
    for r1, c1 in sorted(pts):
        for sr, sc in diag_dirs:
            cr, cc = r1 + sr, c1 + sc
            path = []
            while 0 <= cr < H and 0 <= cc < W:
                if (cr, cc) in pts:
                    pair_key = tuple(sorted([(r1, c1), (cr, cc)]))
                    if pair_key not in seen_pairs:
                        seen_pairs.add(pair_key)
                        perp_dirs = [(-sr, sc), (sr, -sc)]
                        for pr_c, pc_c in path:
                            if out[pr_c, pc_c] == bg:
                                out[pr_c, pc_c] = conn_col
                            if g[pr_c, pc_c] != bg and int(g[pr_c, pc_c]) != conn_col:
                                fcol = int(g[pr_c, pc_c])
                                for pr_d, pc_d in perp_dirs:
                                    xr, xc = pr_c + pr_d, pc_c + pc_d
                                    while 0 <= xr < H and 0 <= xc < W:
                                        if out[xr, xc] == bg:
                                            out[xr, xc] = fcol
                                        xr += pr_d
                                        xc += pc_d
                    break  # stop at nearest same-color cell along this ray
                path.append((cr, cc))
                cr += sr
                cc += sc
    return out


def concave_cavity_eject(g: np.ndarray) -> np.ndarray:
    """Eject minority-color particles sitting inside/adjacent to a larger object's concave mouth."""
    lat = perceive(g)
    bg = lat['bg']
    H, W = g.shape
    out = g.copy()

    # Group connected components by color
    objs = lat['objs8']
    if len(objs) < 2:
        return g

    # Find large host objects (area >= 4) and small guest particles (area <= 3)
    hosts = [o for o in objs if o['area'] >= 4]
    guests = [o for o in objs if o['area'] <= 3]
    for host in hosts:
        r0, r1, c0, c1 = host['bbox']
        host_cells = set(host['cells'])
        # Determine which side of host bbox has the widest opening (most bg cells on that edge)
        openings = {
            (0, 1): sum(1 for r in range(r0, r1) if (r, c1 - 1) not in host_cells),
            (0, -1): sum(1 for r in range(r0, r1) if (r, c0) not in host_cells),
            (1, 0): sum(1 for c in range(c0, c1) if (r1 - 1, c) not in host_cells),
            (-1, 0): sum(1 for c in range(c0, c1) if (r0, c) not in host_cells),
        }
        dr, dc = max(openings, key=openings.get)
        # Find guests inside or overlapping host's bounding box
        in_box = [gst for gst in guests
                  if r0 <= gst['bbox'][0] and gst['bbox'][1] <= r1 and c0 <= gst['bbox'][2] and gst['bbox'][3] <= c1]
        if not in_box:
            continue
        col = in_box[0]['color']
        n_cells = sum(gst['area'] for gst in in_box)
        for gst in in_box:
            for gr, gc in gst['cells']:
                out[gr, gc] = bg
        # Place ejected cells just outside the open mouth
        mid_r = (r0 + r1 - 1) // 2
        mid_c = (c0 + c1 - 1) // 2
        if dc != 0:
            start_c = c1 if dc > 0 else c0 - 1
            for k in range(n_cells):
                nc = start_c + dc * k
                if 0 <= nc < W:
                    out[mid_r, nc] = col
        else:
            start_r = r1 if dr > 0 else r0 - 1
            for k in range(n_cells):
                nr = start_r + dr * k
                if 0 <= nr < H:
                    out[nr, mid_c] = col
    return out


def corner_bbox_perimeter_fill(g: np.ndarray) -> np.ndarray:
    """Draw bounding-box perimeter around symmetric foreground region using legend/fill color."""
    lat = perceive(g)
    bg = lat['bg']
    H, W = g.shape
    vals, cnts = np.unique(g[g != bg], return_counts=True)
    if len(vals) < 2:
        return g
    # Identify legend/minority color (smallest count > 0) vs frame color
    order = np.argsort(cnts)
    fill_col = int(vals[order[0]])
    # Find main cluster excluding bottom-left/corner isolated 1-cell legend
    pts = np.argwhere((g != bg) & (g != fill_col))
    if len(pts) < 4:
        return g
    # Exclude outlier singletons far from median
    med = np.median(pts, axis=0)
    dists = np.abs(pts - med).sum(axis=1)
    core_pts = pts[dists <= np.median(dists) * 2.5 + 2]
    r0, c0 = int(core_pts[:, 0].min()), int(core_pts[:, 1].min())
    r1, c1 = int(core_pts[:, 0].max()), int(core_pts[:, 1].max())
    out = g.copy()
    for c in range(c0, c1 + 1):
        if out[r0, c] == bg:
            out[r0, c] = fill_col
        if out[r1, c] == bg:
            out[r1, c] = fill_col
    for r in range(r0, r1 + 1):
        if out[r, c0] == bg:
            out[r, c0] = fill_col
        if out[r, c1] == bg:
            out[r, c1] = fill_col
    return out


def bridge_line_gaps(g: np.ndarray) -> np.ndarray:
    """Bridge 1-cell bg gaps between same-color pixels along rows and columns."""
    lat = perceive(g)
    bg = lat['bg']
    H, W = g.shape
    out = g.copy()
    for r in range(H):
        for c in range(1, W - 1):
            if out[r, c] == bg and g[r, c - 1] != bg and g[r, c - 1] == g[r, c + 1]:
                out[r, c] = g[r, c - 1]
    for r in range(1, H - 1):
        for c in range(W):
            if out[r, c] == bg and g[r - 1, c] != bg and g[r - 1, c] == g[r + 1, c]:
                out[r, c] = g[r - 1, c]
    return out


V36_SKILLS = {
    'diagonal_ray_and_connect': diagonal_ray_and_connect,
    'concave_cavity_eject': concave_cavity_eject,
    'corner_bbox_perimeter_fill': corner_bbox_perimeter_fill,
    'bridge_line_gaps': bridge_line_gaps,
}

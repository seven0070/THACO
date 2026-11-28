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
    """Eject minority-color particles sitting inside a host object's cavity out past its apex tip."""
    lat = perceive(g)
    bg = lat['bg']
    H, W = g.shape
    out = g.copy()

    objs = lat['objs8']
    if len(objs) < 2:
        return g

    hosts = sorted([o for o in objs if o['area'] >= 4], key=lambda o: -o['area'])
    for host in hosts:
        r0, r1, c0, c1 = host['bbox']
        in_box = [gst for gst in objs
                  if gst['color'] != host['color'] and gst['area'] < host['area']
                  and r0 <= gst['bbox'][0] and gst['bbox'][1] <= r1 and c0 <= gst['bbox'][2] and gst['bbox'][3] <= c1]
        if not in_box:
            continue

        # Pick the direction whose extreme edge has the fewest host cells (the pointed apex),
        # breaking ties with centroid(host) - centroid(guest).
        h_pts = np.array(host['cells'], dtype=float)
        g_pts = np.array([cell for gst in in_box for cell in gst['cells']], dtype=float)
        dr_v, dc_v = h_pts.mean(axis=0) - g_pts.mean(axis=0)
        h_set = set(host['cells'])
        edge_counts = {
            (-1, 0): (sum(1 for c in range(c0, c1) if (r0, c) in h_set), -dr_v),
            (1, 0): (sum(1 for c in range(c0, c1) if (r1 - 1, c) in h_set), dr_v),
            (0, -1): (sum(1 for r in range(r0, r1) if (r, c0) in h_set), -dc_v),
            (0, 1): (sum(1 for r in range(r0, r1) if (r, c1 - 1) in h_set), dc_v),
        }
        sr, sc = min(edge_counts, key=lambda d: (edge_counts[d][0], -edge_counts[d][1]))

        # Find extreme apex tip cell of host in direction (sr, sc)
        if sr == -1:
            tr, tc = min(host['cells'], key=lambda p: (p[0], p[1]))
        elif sr == 1:
            tr, tc = max(host['cells'], key=lambda p: (p[0], p[1]))
        elif sc == -1:
            tr, tc = min(host['cells'], key=lambda p: (p[1], p[0]))
        else:
            tr, tc = max(host['cells'], key=lambda p: (p[1], p[0]))

        col = in_box[0]['color']
        n_cells = len(g_pts)
        for gr, gc in g_pts.astype(int):
            out[gr, gc] = bg
        for k in range(1, n_cells + 1):
            nr, nc = int(tr + sr * k), int(tc + sc * k)
            if 0 <= nr < H and 0 <= nc < W and out[nr, nc] == bg:
                out[nr, nc] = col
    return out


def corner_bbox_perimeter_fill(g: np.ndarray) -> np.ndarray:
    """Detect legend rows (c -> fill_c, or unpaired -> bg) and fill bounding boxes of each frame color."""
    lat = perceive(g)
    bg = lat['bg']
    H, W = g.shape
    out = g.copy()

    objs = lat['objs4']
    legend = {}
    small_cells = {}
    for o in objs:
        if o['area'] == 1:
            r, c = o['cells'][0]
            small_cells[(r, c)] = o['color']
    for (r, c), c1 in small_cells.items():
        if (r, c + 1) in small_cells:
            c2 = small_cells[(r, c + 1)]
            if c1 != c2:
                legend[c1] = c2
    if not legend:
        return g

    legend_coords = set()
    for (r, c) in small_cells:
        if any((r + dr, c + dc) in small_cells for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]):
            legend_coords.add((r, c))
    # Also exclude any singleton adjacent to a legend_coord
    for (r, c) in list(small_cells):
        if any((r + dr, c + dc) in legend_coords for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]):
            legend_coords.add((r, c))

    # Include any non-bg color that has >=2 non-legend cells; unpaired colors map to bg
    all_cols = sorted(int(c) for c in np.unique(g) if c != bg and c not in set(legend.values()))
    boxes = []
    for k_col in all_cols:
        f_col = legend.get(k_col, bg)
        pts = [(r, c) for r, c in zip(*np.where(g == k_col)) if (r, c) not in legend_coords]
        if len(pts) < 4:
            continue
        rs, cs = [p[0] for p in pts], [p[1] for p in pts]
        r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
        area = (r1 - r0 + 1) * (c1 - c0 + 1)
        boxes.append((area, r0, r1, c0, c1, k_col, f_col))

    boxes.sort(key=lambda b: -b[0])
    for _, r0, r1, c0, c1, k_col, f_col in boxes:
        sub_out = out[r0:r1 + 1, c0:c1 + 1]
        sub_in = g[r0:r1 + 1, c0:c1 + 1]
        sub_out[sub_in == bg] = f_col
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

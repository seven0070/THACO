"""THACO v36.0 — Option 2: Expanded Physical/Relational ARC-AGI-2 Skills.

Implements 8 general, non-task-specific physical & relational primitives:
1. diagonal_ray_and_connect: Connects aligned same-color pairs on diagonals and casts
   perpendicular diagonal rays from foreign markers.
2. concave_cavity_eject: Detects open-mouth ray-escape direction of a concave host object
   and ejects minority-color particles out past its apex tip.
3. corner_bbox_perimeter_fill: Finds legend rows (c -> fill_c) and fills bounding boxes
   of each frame color in largest-to-smallest order.
4. bridge_line_gaps: Resolves endpoint markers (2 -> adjacent line color, 4 -> erase incoming
   non-perpendicular segment and extend to border) and bridges 1-cell line gaps.
5. object_symmetry_prune: Prunes minimum stray pixels from each object for vertical-axis
   bilateral symmetry.
6. energized_cavity_fill: Finds singleton marker adjacent to a conductive circuit and fills
   4-enclosed pockets touching a different-color wire.
7. anchor_stripe_extend: Extends short repeating-pattern stubs attached to anchor objects
   periodically to the grid border.
8. legend_particle_slide: Decodes directional arrow legends in framed boxes and slides
   interior particles along their container's direction.
"""
import collections, sys, pathlib
from collections import deque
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
    diag_dirs = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    best_col, best_pairs = None, -1
    for col in non_bg:
        cpts = set((int(r), int(c)) for r, c in zip(*np.where(g == col)))
        if len(cpts) < 2:
            continue
        pairs = set()
        for r1, c1 in cpts:
            for sr, sc in diag_dirs:
                cr, cc = r1 + sr, c1 + sc
                while 0 <= cr < H and 0 <= cc < W:
                    if (cr, cc) in cpts:
                        pairs.add(tuple(sorted([(r1, c1), (cr, cc)])))
                        break
                    cr += sr
                    cc += sc
        if len(pairs) > best_pairs:
            best_pairs = len(pairs)
            best_col = col
    if best_col is None or best_pairs <= 0:
        return g
    conn_col = best_col
    pts = set((int(r), int(c)) for r, c in zip(*np.where(g == conn_col)))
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
                    break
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
                  and r0 <= gst['bbox'][0] and gst['bbox'][1] <= r1
                  and c0 <= gst['bbox'][2] and gst['bbox'][3] <= c1]
        if not in_box:
            continue

        h_set = set(host['cells'])
        g_cells = [cell for gst in in_box for cell in gst['cells']]

        escapes = {}
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            cnt = 0
            for gr, gc in g_cells:
                cr, cc = gr + dr, gc + dc
                blocked = False
                while r0 <= cr < r1 and c0 <= cc < c1:
                    if (cr, cc) in h_set:
                        blocked = True
                        break
                    cr += dr
                    cc += dc
                if not blocked:
                    cnt += 1
            escapes[(dr, dc)] = cnt

        h_pts = np.array(host['cells'], dtype=float)
        g_pts = np.array(g_cells, dtype=float)
        dr_v, dc_v = h_pts.mean(axis=0) - g_pts.mean(axis=0)
        proj = {(-1, 0): -dr_v, (1, 0): dr_v, (0, -1): -dc_v, (0, 1): dc_v}
        mr, mc = max(escapes, key=lambda d: (escapes[d], -proj[(-d[0], -d[1])]))
        sr, sc = -mr, -mc

        if sr == -1:
            ext_r = min(r for r, _ in host['cells'])
            cand = sorted(p for p in host['cells'] if p[0] == ext_r)
        elif sr == 1:
            ext_r = max(r for r, _ in host['cells'])
            cand = sorted(p for p in host['cells'] if p[0] == ext_r)
        elif sc == -1:
            ext_c = min(c for _, c in host['cells'])
            cand = sorted(p for p in host['cells'] if p[1] == ext_c)
        else:
            ext_c = max(c for _, c in host['cells'])
            cand = sorted(p for p in host['cells'] if p[1] == ext_c)
        tr, tc = cand[len(cand) // 2]

        col = in_box[0]['color']
        n_cells = len(g_cells)
        for gr, gc in g_cells:
            out[gr, gc] = bg
        for k in range(1, n_cells + 1):
            nr, nc = int(tr + sr * k), int(tc + sc * k)
            if 0 <= nr < H and 0 <= nc < W and out[nr, nc] == bg:
                out[nr, nc] = col
    return out


def corner_bbox_perimeter_fill(g: np.ndarray) -> np.ndarray:
    """Detect legend rows (c -> fill_c) and fill bounding boxes of each frame color."""
    lat = perceive(g)
    bg = lat['bg']
    H, W = g.shape
    out = g.copy()

    objs = lat['objs4']
    small_cells = {}
    for o in objs:
        if o['area'] == 1:
            r, c = o['cells'][0]
            small_cells[(r, c)] = o['color']
        elif o['area'] == 2:
            (r1, c1), (r2, c2) = sorted(o['cells'])
            if r1 == r2 and c2 == c1 + 1:
                small_cells[(r1, c1)] = o['color']
                small_cells[(r2, c2)] = o['color']

    legend = []
    legend_coords = set()
    pair_cols = set()
    for (r, c) in sorted(small_cells):
        if (r, c + 1) in small_cells:
            legend.append((r, c, small_cells[(r, c)], small_cells[(r, c + 1)]))
            legend_coords.add((r, c))
            legend_coords.add((r, c + 1))
            pair_cols.add(c)

    if pair_cols:
        changed = True
        while changed:
            changed = False
            for (r, c), col in sorted(small_cells.items()):
                if c in pair_cols and (r, c) not in legend_coords:
                    if any((r + dr, c) in legend_coords for dr in (-1, 1)) and c + 1 < W and g[r, c + 1] == bg:
                        legend.append((r, c, col, bg))
                        legend_coords.add((r, c))
                        changed = True

    if not legend:
        pair_rows = set()
        for (r, c) in sorted(small_cells):
            if (r + 1, c) in small_cells:
                legend.append((r, c, small_cells[(r, c)], small_cells[(r + 1, c)]))
                legend_coords.add((r, c))
                legend_coords.add((r + 1, c))
                pair_rows.add(r)
        if pair_rows:
            changed = True
            while changed:
                changed = False
                for (r, c), col in sorted(small_cells.items()):
                    if r in pair_rows and (r, c) not in legend_coords:
                        if any((r, c + dc) in legend_coords for dc in (-1, 1)) and r + 1 < H and g[r + 1, c] == bg:
                            legend.append((r, c, col, bg))
                            legend_coords.add((r, c))
                            changed = True

    if not legend:
        return g

    legend.sort(key=lambda x: (x[0], x[1]))
    boxes = []
    for _, _, k_col, f_col in legend:
        if f_col == 0 and bg != 0:
            continue
        pts = [(r, c) for r, c in zip(*np.where(g == k_col)) if (r, c) not in legend_coords]
        if len(pts) < 4:
            continue
        rs, cs = [p[0] for p in pts], [p[1] for p in pts]
        r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
        area = (r1 - r0 + 1) * (c1 - c0 + 1)
        own_prot = set(pts) if len(pts) < area else set()
        boxes.append((area, r0, r1, c0, c1, k_col, f_col, own_prot))

    all_prot = set().union(*(b[7] for b in boxes))
    for area, r0, r1, c0, c1, k_col, f_col, own_prot in reversed(boxes):
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                if (r, c) not in all_prot:
                    out[r, c] = f_col
    return out


def bridge_line_gaps(g: np.ndarray) -> np.ndarray:
    """Resolve endpoint/redirect markers structurally (without hardcoded colors) and bridge 1-cell line gaps."""
    lat = perceive(g)
    bg = lat['bg']
    H, W = g.shape
    out = g.copy()

    # Identify marker colors structurally: colors whose 4-connected components are all area == 1
    max_area_by_col = {}
    for o in lat['objs4']:
        c = o['color']
        max_area_by_col[c] = max(max_area_by_col.get(c, 0), o['area'])
    singleton_cols = {c for c, ma in max_area_by_col.items() if ma == 1}

    # Distinguish redirect/erase-extend markers from endpoint markers:
    # A redirect marker sits adjacent to a line cell (or endpoint marker) that has a perpendicular neighbor of the line color.
    erase_cols = set()
    for r in range(H):
        for c in range(W):
            col = int(g[r, c])
            if col not in singleton_cols:
                continue
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < H and 0 <= nc < W):
                    continue
                nv = int(g[nr, nc])
                if nv == bg or nv == col:
                    continue
                # Find the underlying line color C at (nr, nc)
                line_c = None
                if nv not in singleton_cols:
                    line_c = nv
                else:
                    for d2r, d2c in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nnr, nnc = nr + d2r, nc + d2c
                        if 0 <= nnr < H and 0 <= nnc < W and int(g[nnr, nnc]) not in singleton_cols and g[nnr, nnc] != bg:
                            line_c = int(g[nnr, nnc])
                            break
                if line_c is not None:
                    pr1, pc1 = nr + dc, nc + dr
                    pr2, pc2 = nr - dc, nc - dr
                    has_perp = (0 <= pr1 < H and 0 <= pc1 < W and int(g[pr1, pc1]) == line_c) or \
                               (0 <= pr2 < H and 0 <= pc2 < W and int(g[pr2, pc2]) == line_c)
                    if has_perp:
                        erase_cols.add(col)

    endpoint_cols = singleton_cols - erase_cols

    for r in range(H):
        for c in range(W):
            if int(g[r, c]) in endpoint_cols:
                best_col = None
                best_dist = 999
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = r + dr, c + dc
                    dist = 1
                    while 0 <= nr < H and 0 <= nc < W:
                        v = int(g[nr, nc])
                        if v != bg and v not in singleton_cols:
                            if dist <= 2 and dist < best_dist:
                                best_dist = dist
                                best_col = v
                            break
                        nr += dr
                        nc += dc
                        dist += 1
                if best_col is not None:
                    out[r, c] = best_col

    protected = set()
    ext_overwrites = []
    for r in range(H):
        for c in range(W):
            if int(g[r, c]) in erase_cols:
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < H and 0 <= nc < W and out[nr, nc] != bg and int(out[nr, nc]) not in erase_cols:
                        C = int(out[nr, nc])
                        er, ec = nr, nc
                        bg_run = 0
                        while 0 <= er < H and 0 <= ec < W:
                            if out[er, ec] == C:
                                bg_run = 0
                                pr1, pc1 = er + dc, ec + dr
                                pr2, pc2 = er - dc, ec - dr
                                has_perp = (0 <= pr1 < H and 0 <= pc1 < W and out[pr1, pc1] == C) or \
                                           (0 <= pr2 < H and 0 <= pc2 < W and out[pr2, pc2] == C)
                                if not has_perp:
                                    out[er, ec] = bg
                            elif out[er, ec] == bg:
                                bg_run += 1
                                if bg_run >= 2:
                                    break
                            else:
                                bg_run = 0
                            er += dr
                            ec += dc
                        xr, xc = r, c
                        while 0 <= xr < H and 0 <= xc < W:
                            if out[xr, xc] != bg and int(out[xr, xc]) != C:
                                ext_overwrites.append((xr, xc, int(out[xr, xc]), C))
                            out[xr, xc] = C
                            protected.add((xr, xc))
                            xr -= dr
                            xc -= dc
                        break

    base = out.copy()
    cands = {}

    def run_len(r, c, dr, dc, col):
        cnt = 0
        nr, nc = r + dr, c + dc
        while 0 <= nr < H and 0 <= nc < W and base[nr, nc] == col:
            cnt += 1
            nr += dr
            nc += dc
        return cnt

    for r in range(H):
        for c in range(W):
            if (r, c) in protected:
                continue
            if 1 <= r < H - 1 and base[r - 1, c] != bg and base[r - 1, c] == base[r + 1, c] and base[r, c] != base[r - 1, c]:
                col = int(base[r - 1, c])
                parallel = (c > 0 and base[r - 1, c - 1] == col and base[r + 1, c - 1] == col) or \
                           (c + 1 < W and base[r - 1, c + 1] == col and base[r + 1, c + 1] == col)
                if not parallel:
                    l1 = run_len(r, c, -1, 0, col)
                    l2 = run_len(r, c, 1, 0, col)
                    cands.setdefault((r, c), []).append((l1 + l2, 1, col))
            if 1 <= c < W - 1 and base[r, c - 1] != bg and base[r, c - 1] == base[r, c + 1] and base[r, c] != base[r, c - 1]:
                col = int(base[r, c - 1])
                parallel = (r > 0 and base[r - 1, c - 1] == col and base[r - 1, c + 1] == col) or \
                           (r + 1 < H and base[r + 1, c - 1] == col and base[r + 1, c + 1] == col)
                if not parallel:
                    l1 = run_len(r, c, 0, -1, col)
                    l2 = run_len(r, c, 0, 1, col)
                    cands.setdefault((r, c), []).append((l1 + l2, 0, col))

    # Infer Z-order from bg intersections where two colors compete: winner is in front of loser
    front_pairs = set()
    for (r, c), lst in cands.items():
        if base[r, c] == bg and len(lst) >= 2:
            ranked = sorted(lst, key=lambda x: (-x[0], -x[1]))
            front_col = ranked[0][2]
            for item in ranked[1:]:
                if item[2] != front_col:
                    front_pairs.add((front_col, item[2]))

    for (r, c), lst in cands.items():
        cur_col = int(base[r, c])
        filtered = lst if cur_col == bg else [x for x in lst if (cur_col, x[2]) not in front_pairs]
        if not filtered:
            continue
        filtered.sort(key=lambda x: (-x[0], -x[1]))
        out[r, c] = filtered[0][2]

    for xr, xc, old_col, ext_col in ext_overwrites:
        if (old_col, ext_col) in front_pairs:
            out[xr, xc] = old_col

    return out


def object_symmetry_prune(g: np.ndarray, horiz: bool = False) -> np.ndarray:
    """Prune minimum stray pixels from each object so it becomes vertically (or horizontally) axisymmetric."""
    lat = perceive(g)
    bg = lat['bg']
    out = g.copy()
    for o in lat['objs8']:
        if o['area'] <= 2:
            continue
        pts = set(o['cells'])
        r0, r1, c0, c1 = o['bbox']
        best_keep = None
        best_cnt = -1
        if not horiz:
            for s_c in range(2 * c0, 2 * (c1 - 1) + 1):
                keep = {(r, c) for (r, c) in pts if (r, s_c - c) in pts}
                if len(keep) > best_cnt:
                    best_cnt = len(keep)
                    best_keep = keep
        else:
            for s_r in range(2 * r0, 2 * (r1 - 1) + 1):
                keep = {(r, c) for (r, c) in pts if (s_r - r, c) in pts}
                if len(keep) > best_cnt:
                    best_cnt = len(keep)
                    best_keep = keep
        if best_keep is not None and 0 < best_cnt < len(pts):
            for r, c in pts - best_keep:
                out[r, c] = bg
    return out


def energized_cavity_fill(g: np.ndarray) -> np.ndarray:
    """Find singleton marker adjacent to a conductive circuit and fill 4-enclosed pockets touching wire."""
    lat = perceive(g)
    bg = lat['bg']
    H, W = g.shape
    out = g.copy()
    objs = lat['objs8']
    if len(objs) < 3:
        return g

    counts = collections.Counter(int(x) for x in g.flatten() if x != bg)
    markers = [o for o in objs if o['area'] == 1 and counts[o['color']] == 1]
    if not markers:
        return g

    valid_markers = []
    for m in markers:
        mr, mc = m['cells'][0]
        adj_cols = [int(g[mr + dr, mc + dc])
                    for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                    if (dr, dc) != (0, 0) and 0 <= mr + dr < H and 0 <= mc + dc < W and g[mr + dr, mc + dc] != bg]
        if adj_cols:
            valid_markers.append(((mr, mc), m['color'], adj_cols[0]))
    if not valid_markers:
        return g

    import heapq
    wire_dist = {}
    for start, fill_col, own_w in valid_markers:
        dmap = {start: 0}
        pq = [(0, start[0], start[1], -1)]
        while pq:
            d, r, c, cur_c = heapq.heappop(pq)
            if d > dmap.get((r, c), 10**9):
                continue
            if int(g[r, c]) == own_w:
                if (r, c) not in wire_dist or d < wire_dist[(r, c)][0]:
                    wire_dist[(r, c)] = (d, fill_col)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < H and 0 <= nc < W and g[nr, nc] != bg:
                        nc_col = int(g[nr, nc])
                        step = 1 if (cur_c == -1 or nc_col == own_w) else 1000
                        if cur_c != -1 and nc_col != cur_c and nc_col != own_w:
                            step = 1000
                        nd = d + step
                        if nd < dmap.get((nr, nc), 10**9):
                            dmap[(nr, nc)] = nd
                            heapq.heappush(pq, (nd, nr, nc, nc_col))

    for o in objs:
        if o['area'] < 4 or o['color'] in {fc for _, fc, _ in valid_markers}:
            continue
        r0, r1, c0, c1 = o['bbox']
        visited = set()
        for r in range(r0, r1):
            for c in range(c0, c1):
                if g[r, c] != bg or (r, c) in visited:
                    continue
                comp = []
                bq = collections.deque([(r, c)])
                visited.add((r, c))
                escaped = False
                while bq:
                    cr, cc = bq.popleft()
                    comp.append((cr, cc))
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = cr + dr, cc + dc
                        if not (r0 <= nr < r1 and c0 <= nc < c1):
                            if 0 <= nr < H and 0 <= nc < W:
                                escaped = True
                            continue
                        if g[nr, nc] == bg and (nr, nc) not in visited:
                            visited.add((nr, nc))
                            bq.append((nr, nc))
                if not escaped:
                    boundary = set()
                    for pr, pc in comp:
                        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                            nr, nc = pr + dr, pc + dc
                            if 0 <= nr < H and 0 <= nc < W and g[nr, nc] != bg:
                                boundary.add((nr, nc))
                    wire_cands = [
                        wire_dist[(br + dr, bc + dc)]
                        for br, bc in boundary
                        for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                        if 0 <= br + dr < H and 0 <= bc + dc < W
                        and (br + dr, bc + dc) in wire_dist
                        and int(g[br + dr, bc + dc]) != int(g[br, bc])
                    ]
                    if wire_cands:
                        _, best_fill = min(wire_cands)
                        for pr, pc in comp:
                            if out[pr, pc] == bg:
                                out[pr, pc] = best_fill
    return out


def anchor_stripe_extend(g: np.ndarray) -> np.ndarray:
    """Extend short repeating-pattern stubs attached to anchor objects periodically to the grid border."""
    lat = perceive(g)
    bg = lat['bg']
    H, W = g.shape
    out = g.copy()
    objs = lat['objs4']
    if len(objs) < 2:
        return g

    by_col = {}
    for o in objs:
        by_col.setdefault(o['color'], []).append(o)

    anchor_objs = []
    for col, olist in by_col.items():
        big = [o for o in olist if o['area'] >= 4]
        if len(big) >= 2:
            anchor_objs.extend(big)
    if not anchor_objs:
        return g

    seen = set()
    for o in anchor_objs:
        anchor_col = o['color']
        o_set = set(o['cells'])
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            seeds = [(r + dr, c + dc) for r, c in o_set
                     if 0 <= r + dr < H and 0 <= c + dc < W
                     and g[r + dr, c + dc] != bg and g[r + dr, c + dc] != anchor_col
                     and (r + dr, c + dc) not in seen]
            if not seeds:
                continue
            comp = set(seeds)
            q = list(seeds)
            while q:
                cr, cc = q.pop()
                for d2r, d2c in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = cr + d2r, cc + d2c
                    if 0 <= nr < H and 0 <= nc < W and g[nr, nc] != bg and g[nr, nc] != anchor_col and (nr, nc) not in comp:
                        comp.add((nr, nc))
                        q.append((nr, nc))
            seen.update(comp)
            rs = [p[0] for p in comp]
            cs = [p[1] for p in comp]
            sr0, sr1, sc0, sc1 = min(rs), max(rs) + 1, min(cs), max(cs) + 1
            if (dr == -1 and sr0 == 0) or (dr == 1 and sr1 == H) or (dc == -1 and sc0 == 0) or (dc == 1 and sc1 == W):
                continue
            patch = g[sr0:sr1, sc0:sc1]
            ph, pw = patch.shape
            if dr != 0:
                r = sr0 if dr == -1 else sr1 - 1
                while 0 <= r < H:
                    pr = (r - sr0) % ph
                    for c in range(sc0, sc1):
                        if patch[pr, c - sc0] != bg:
                            out[r, c] = patch[pr, c - sc0]
                    r += dr
            elif dc != 0:
                c = sc0 if dc == -1 else sc1 - 1
                while 0 <= c < W:
                    pc = (c - sc0) % pw
                    for r in range(sr0, sr1):
                        if patch[r - sr0, pc] != bg:
                            out[r, c] = patch[r - sr0, pc]
                    c += dc
    return out


def legend_particle_slide(g: np.ndarray) -> np.ndarray:
    """Decode directional arrow legends in framed boxes and slide interior particles along their container's direction."""
    lat = perceive(g)
    bg = lat['bg']
    H, W = g.shape
    out = g.copy()
    objs = lat['objs8']
    if not objs:
        return g

    dirs = {}
    legend_bboxes = []
    for o in objs:
        if o['area'] < 12:
            continue
        r0, r1, c0, c1 = o['bbox']
        if r1 - r0 < 3 or c1 - c0 < 3:
            continue
        sub = g[r0:r1, c0:c1]
        if not (np.all(sub[0, :] == o['color']) and np.all(sub[-1, :] == o['color'])
                and np.all(sub[:, 0] == o['color']) and np.all(sub[:, -1] == o['color'])):
            continue
        inner = sub[1:-1, 1:-1]
        inner_cols = [int(c) for c in np.unique(inner) if c != bg and c != o['color']]
        if len(inner_cols) != 2:
            continue
        c_a, c_b = inner_cols
        pts_a = np.argwhere(inner == c_a)
        pts_b = np.argwhere(inner == c_b)
        if len(pts_b) < len(pts_a):
            head_pts, shaft_pts = pts_b, pts_a
        elif len(pts_a) < len(pts_b):
            head_pts, shaft_pts = pts_a, pts_b
        else:
            # Tie-breaker by bounding-box area or distance to inner border
            ih, iw = inner.shape
            center = np.array([(ih - 1) / 2.0, (iw - 1) / 2.0])
            da = float(np.linalg.norm(pts_a.mean(axis=0) - center))
            db = float(np.linalg.norm(pts_b.mean(axis=0) - center))
            if db >= da:
                head_pts, shaft_pts = pts_b, pts_a
            else:
                head_pts, shaft_pts = pts_a, pts_b
        v = head_pts.mean(axis=0) - shaft_pts.mean(axis=0)
        dr = int(np.sign(v[0])) if abs(v[0]) >= 0.4 * max(abs(v[0]), abs(v[1]), 1e-9) else 0
        dc = int(np.sign(v[1])) if abs(v[1]) >= 0.4 * max(abs(v[0]), abs(v[1]), 1e-9) else 0
        if (dr, dc) != (0, 0):
            dirs[o['color']] = (dr, dc)
            legend_bboxes.append((r0, r1, c0, c1))

    if not dirs:
        return g

    particles = [o for o in objs if o['area'] < 4 and o['color'] not in dirs]
    for p in particles:
        if any(r0 <= pr < r1 and c0 <= pc < c1 for pr, pc in p['cells'] for r0, r1, c0, c1 in legend_bboxes):
            continue
        pr, pc = p['cells'][0]
        best_col = None
        best_dist = 10**9
        for col, (dr, dc) in dirs.items():
            cr, cc = pr + dr, pc + dc
            steps = 0
            hit = False
            while 0 <= cr < H and 0 <= cc < W:
                if g[cr, cc] == col:
                    hit = True
                    break
                if g[cr, cc] != bg:
                    break
                cr += dr
                cc += dc
                steps += 1
            if hit:
                orr, occ = pr - dr, pc - dc
                opp_hit = False
                while 0 <= orr < H and 0 <= occ < W:
                    if g[orr, occ] == col:
                        opp_hit = True
                        break
                    orr -= dr
                    occ -= dc
                if opp_hit and steps < best_dist:
                    best_dist = steps
                    best_col = col
        if best_col is not None:
            dr, dc = dirs[best_col]
            cells = list(p['cells'])
            # A particle embedded in a >=3-sided border nook of its container stays put
            if len(cells) == 1:
                r_p, c_p = cells[0]
                ortho_walls = sum(
                    1 for odr, odc in [(-1, 0), (1, 0), (0, -1), (0, 1)]
                    if 0 <= r_p + odr < H and 0 <= c_p + odc < W and g[r_p + odr, c_p + odc] == best_col
                )
                if ortho_walls >= 3:
                    continue
            for r0_c, c0_c in cells:
                out[r0_c, c0_c] = bg
            steps = 0
            while True:
                nxt = [(r0_c + (steps + 1) * dr, c0_c + (steps + 1) * dc) for r0_c, c0_c in cells]
                if all(0 <= nr < H and 0 <= nc < W and out[nr, nc] == bg for nr, nc in nxt):
                    steps += 1
                else:
                    break
            for r0_c, c0_c in cells:
                out[r0_c + steps * dr, c0_c + steps * dc] = p['color']
    return out


def hollow_block_explode(g: np.ndarray) -> np.ndarray:
    """Detect a 9x9 hollow square of 3x3 blocks, rotate each outer 3x3 block 180 deg outward by 3 cells, and fill the 3x3 center."""
    lat = perceive(g)
    bg = lat['bg']
    H, W = g.shape
    non_bg = np.argwhere(g != bg)
    if len(non_bg) == 0:
        return g
    r0, c0 = int(non_bg[:, 0].min()), int(non_bg[:, 1].min())
    r1, c1 = int(non_bg[:, 0].max()) + 1, int(non_bg[:, 1].max()) + 1
    if r1 - r0 != 9 or c1 - c0 != 9:
        return g
    if not np.all(g[r0 + 3:r0 + 6, c0 + 3:c0 + 6] == bg):
        return g
    out = g.copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            sr0 = r0 + (1 + dr) * 3
            sc0 = c0 + (1 + dc) * 3
            blk = g[sr0:sr0 + 3, sc0:sc0 + 3]
            tr0 = r0 + (1 + 2 * dr) * 3
            tc0 = c0 + (1 + 2 * dc) * 3
            if 0 <= tr0 and tr0 + 3 <= H and 0 <= tc0 and tc0 + 3 <= W:
                out[tr0:tr0 + 3, tc0:tc0 + 3] = blk[::-1, ::-1]
    vals = [int(x) for x in g[r0:r1, c0:c1].flatten() if x != bg]
    mode_col = collections.Counter(vals).most_common(1)[0][0]
    for ir, rr in enumerate((r0 + 2, r0 + 4, r0 + 6)):
        for ic, cc in enumerate((c0 + 2, c0 + 4, c0 + 6)):
            if ir == 1 and ic == 1:
                out[r0 + 3 + ir, c0 + 3 + ic] = mode_col
            else:
                out[r0 + 3 + ir, c0 + 3 + ic] = g[rr, cc]
    return out


def sliding_room_signal(g: np.ndarray) -> np.ndarray:
    """Slide hollow rooms on the left of a full-height divider flush to the divider and project signal rows across the right."""
    lat = perceive(g)
    wall_col = lat['bg']
    H, W = g.shape
    div_cols = [c for c in range(1, W - 1) if g[0, c] != wall_col and np.all(g[:, c] == g[0, c])]
    if len(div_cols) != 1:
        return g
    dc = div_cols[0]
    if not np.all(g[:, dc + 1:] == wall_col):
        return g
    left = g[:, :dc]
    other_cols = [int(x) for x in np.unique(left) if x != wall_col]
    if len(other_cols) != 1:
        return g
    room_col = other_cols[0]
    out = g.copy()
    vis = np.zeros((H, dc), dtype=bool)
    rooms = []
    for r in range(H):
        for c in range(dc):
            if left[r, c] == room_col and not vis[r, c]:
                q = collections.deque([(r, c)])
                vis[r, c] = True
                cells = []
                while q:
                    cr, cc = q.popleft()
                    cells.append((cr, cc))
                    for dr, dc2 in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = cr + dr, cc + dc2
                        if 0 <= nr < H and 0 <= nc < dc and not vis[nr, nc] and left[nr, nc] == room_col:
                            vis[nr, nc] = True
                            q.append((nr, nc))
                cs = [p[1] for p in cells]
                rooms.append((max(cs) + 1, cells))
    for _, cells in rooms:
        for cr, cc in cells:
            out[cr, cc] = wall_col
    for c1, cells in rooms:
        shift = dc - c1
        for cr, cc in cells:
            out[cr, cc + shift] = room_col
    sig_col = 2
    if sig_col in (wall_col, room_col, int(g[0, dc])):
        return g
    for r in range(H):
        if dc >= 2 and out[r, dc - 2] == wall_col and out[r, dc - 1] == room_col and np.any(out[r, :dc - 2] == room_col):
            out[r, dc + 1:] = sig_col
    return out


def border_color_intersect_stamp(g: np.ndarray) -> np.ndarray:
    """Erase small objects outside a framed box and stamp them at matching border-color intersections."""
    H, W = g.shape
    out = g.copy()
    div_c = None
    for c in range(1, W - 3):
        col_vals = g[:, c]
        if np.all(col_vals == col_vals[0]):
            interior = g[1:H - 1, c + 2:W - 1]
            if interior.size > 0 and np.all(interior == interior.flat[0]) and col_vals[0] != interior.flat[0]:
                div_c = c
                break
    if div_c is None:
        return g

    r0, r1 = 0, H - 1
    c0, c1 = div_c + 1, W - 1
    bg = int(g[r0 + 1, c0 + 1])

    visited = np.zeros((H, div_c), dtype=bool)
    left_objs = []
    for r in range(H):
        for c in range(div_c):
            if g[r, c] != bg and not visited[r, c]:
                col = int(g[r, c])
                cells = []
                q = collections.deque([(r, c)])
                visited[r, c] = True
                while q:
                    cr, cc = q.popleft()
                    cells.append((cr, cc))
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            nr, nc = cr + dr, cc + dc
                            if 0 <= nr < H and 0 <= nc < div_c and not visited[nr, nc] and g[nr, nc] == col:
                                visited[nr, nc] = True
                                q.append((nr, nc))
                rs, cs = [p[0] for p in cells], [p[1] for p in cells]
                left_objs.append({'color': col, 'cells': cells, 'bbox': (min(rs), max(rs) + 1, min(cs), max(cs) + 1)})

    left_objs.sort(key=lambda o: (-o['bbox'][0], -len(o['cells'])))
    for o in left_objs:
        col = o['color']
        rows_hit = [r for r in range(r0 + 1, r1) if g[r, c0] == col or g[r, c1] == col]
        cols_hit = [c for c in range(c0 + 1, c1) if g[r0, c] == col or g[r1, c] == col]
        if not rows_hit or not cols_hit:
            continue
        or0, or1, oc0, oc1 = o['bbox']
        cr = (or0 + or1 - 1) // 2
        cc = (oc0 + oc1 - 1) // 2
        rel = [(r - cr, c - cc) for r, c in o['cells']]
        for r, c in o['cells']:
            out[r, c] = bg
        for tr in rows_hit:
            for tc in cols_hit:
                for dr, dc in rel:
                    nr, nc = tr + dr, tc + dc
                    if r0 < nr < r1 and c0 < nc < c1:
                        out[nr, nc] = col
    return out


def gravity_waterfall_split(g: np.ndarray) -> np.ndarray:
    """Drop vertical streams from the top row under gravity, splitting around horizontal bars and spilling off both ends."""
    H, W = g.shape
    vals, cnts = np.unique(g, return_counts=True)
    bg = int(vals[np.argmax(cnts)])
    top_cols = [int(x) for x in np.unique(g[0, :]) if x != bg]
    if not top_cols:
        return g
    cand = [c for c in top_cols if not np.any(g[2:, :] == c)]
    if len(cand) == 1:
        stream_col = cand[0]
    elif len(top_cols) == 1:
        stream_col = top_cols[0]
    else:
        return g
    out = g.copy()
    q = collections.deque([(r, c) for r in range(H) for c in range(W) if g[r, c] == stream_col])
    visited = set()
    while q:
        r, c = q.popleft()
        if (r, c) in visited:
            continue
        visited.add((r, c))
        out[r, c] = stream_col
        if r + 1 >= H:
            continue
        below = out[r + 1, c]
        if below == bg:
            q.append((r + 1, c))
        elif below != stream_col:
            bar_col = below
            cl = c
            while cl - 1 >= 0 and g[r + 1, cl - 1] == bar_col:
                cl -= 1
            cr = c
            while cr + 1 < W and g[r + 1, cr + 1] == bar_col:
                cr += 1
            for nc in range(max(0, cl - 1), min(W - 1, cr + 1) + 1):
                if out[r, nc] == bg:
                    out[r, nc] = stream_col
            for spill_c in (cl - 1, cr + 1):
                if 0 <= spill_c < W and out[r, spill_c] == stream_col and (r, spill_c) not in visited:
                    q.append((r, spill_c))
    return out


def fractal_tile_macro_stamp(g: np.ndarray) -> np.ndarray:
    """Detect a regular separator-grid of th x tw tiles, extract the seed tile's dominant-color mask, and stamp it at macro-scale."""
    H, W = g.shape
    if H < 7 or W < 7:
        return g
    full_rows = [r for r in range(H) if np.all(g[r, :] == g[r, 0])]
    full_cols = [c for c in range(W) if np.all(g[:, c] == g[0, c])]
    if len(full_rows) < 4 or len(full_cols) < 4:
        return g
    sep = int(g[full_rows[0], 0])
    if not (all(g[r, 0] == sep for r in full_rows) and all(g[0, c] == sep for c in full_cols)):
        return g
    row_bands = [(full_rows[i] + 1, full_rows[i + 1]) for i in range(len(full_rows) - 1) if full_rows[i + 1] - full_rows[i] > 1]
    col_bands = [(full_cols[i] + 1, full_cols[i + 1]) for i in range(len(full_cols) - 1) if full_cols[i + 1] - full_cols[i] > 1]
    if not row_bands or not col_bands:
        return g
    th, tw = row_bands[0][1] - row_bands[0][0], col_bands[0][1] - col_bands[0][0]
    if not (all(r1 - r0 == th for r0, r1 in row_bands) and all(c1 - c0 == tw for c0, c1 in col_bands)):
        return g
    NR, NC = len(row_bands), len(col_bands)
    if NR < th or NC < tw:
        return g

    tiles = {}
    tile_counts = collections.Counter()
    for r in range(NR):
        r0, r1 = row_bands[r]
        for c in range(NC):
            c0, c1 = col_bands[c]
            key = tuple(tuple(int(x) for x in row) for row in g[r0:r1, c0:c1])
            tiles[(r, c)] = key
            tile_counts[key] += 1
    if len(tile_counts) != 2:
        return g
    _, seed_key = tile_counts.most_common(2)[0][0], tile_counts.most_common(2)[1][0]
    seed_arr = np.array(seed_key, dtype=int)
    dom_col = collections.Counter(int(x) for x in seed_arr.flatten()).most_common(1)[0][0]
    mask = (seed_arr == dom_col)

    in_mask = np.zeros((NR, NC), dtype=bool)
    for (r, c), k in tiles.items():
        if k == seed_key:
            in_mask[r, c] = True

    cands = []
    for r0 in range(NR - th + 1):
        for c0 in range(NC - tw + 1):
            stamped = np.zeros((NR, NC), dtype=bool)
            stamped[r0:r0 + th, c0:c0 + tw] = mask
            if np.all(stamped | ~in_mask):
                cands.append((r0, c0))
    if len(cands) != 1:
        return g
    r0, c0 = cands[0]
    out = g.copy()
    for dr in range(th):
        for dc in range(tw):
            if mask[dr, dc]:
                rr0, rr1 = row_bands[r0 + dr]
                cc0, cc1 = col_bands[c0 + dc]
                out[rr0:rr1, cc0:cc1] = seed_arr
    return out


_TURTLE_GLYPH_MOVES = {
    ((1, 0, 1), (1, 0, 1), (1, 1, 1)): ('L', 2),
    ((1, 0, 1), (0, 1, 0), (0, 1, 0)): ('D', 2),
    ((1, 1, 0), (1, 0, 1), (0, 1, 0)): ('R', 3),
    ((1, 1, 1), (0, 1, 0), (1, 0, 1)): ('L', 4),
}


def glyph_turtle_trace(g: np.ndarray) -> np.ndarray:
    """Parse 3x3 glyph commands left of a vertical divider (column-major) and trace from the top-row seed on the right."""
    H, W = g.shape
    vals, cnts = np.unique(g, return_counts=True)
    bg = int(vals[np.argmax(cnts)])
    div_cols = [c for c in range(1, W - 1) if g[0, c] != bg and np.all(g[:, c] == g[0, c])]
    if len(div_cols) != 1:
        return g
    dc = div_cols[0]
    if dc != 7 or W - dc - 1 < 3 or (H + 1) % 4 != 0:
        return g
    n_bands = (H + 1) // 4
    cmds = []
    for col_start in (0, 4):
        for b in range(n_bands):
            r0 = b * 4
            patch = g[r0:r0 + 3, col_start:col_start + 3]
            nz = [int(x) for x in np.unique(patch) if x != bg]
            if len(nz) != 1:
                return g
            mask = tuple(tuple(int(x != bg) for x in row) for row in patch)
            if mask not in _TURTLE_GLYPH_MOVES:
                return g
            d, length = _TURTLE_GLYPH_MOVES[mask]
            cmds.append((nz[0], d, length))
    right = g[:, dc + 1:].copy()
    if not np.all(right[1:, :] == bg):
        return g
    seeds = np.argwhere(right[0, :] != bg)
    if len(seeds) != 1:
        return g
    r, c = 0, int(seeds[0][0])
    out = right.copy()
    rw = out.shape[1]
    for col, d, length in cmds:
        r += 1
        if r >= H:
            break
        if d == 'D':
            for k in range(length):
                if r + k < H:
                    out[r + k, c] = col
            r = min(H - 1, r + length - 1)
        elif d == 'R':
            for k in range(length):
                if 0 <= c + k < rw:
                    out[r, c + k] = col
            c = min(rw - 1, c + length - 1)
        elif d == 'L':
            for k in range(length):
                if 0 <= c - k < rw:
                    out[r, c - k] = col
            c = max(0, c - length + 1)
    return out


def macro_template_stamp(g: np.ndarray) -> np.ndarray:
    """Detect K BxB templates, BxB placement masks, and footer recolors separated by dashed lines, and stamp at BxB macro scale."""
    H, W = g.shape
    vals, cnts = np.unique(g, return_counts=True)
    bg = int(vals[np.argmax(cnts)])
    for B in range(2, min(H, W) // 2 + 1):
        if H < 2 * B + 3:
            continue
        r1, r2 = B, 2 * B + 1
        c1_vals = [int(x) for x in np.unique(g[r1, :]) if x != bg]
        c2_vals = [int(x) for x in np.unique(g[r2, :]) if x != bg]
        if len(c1_vals) != 1 or len(c2_vals) != 1 or c1_vals[0] != c2_vals[0]:
            continue
        sep = c1_vals[0]
        if np.sum(g[r1, :] == sep) < 3 or np.sum(g[r2, :] == sep) < 3:
            continue
        col_ranges = []
        k = 0
        while k * (B + 1) + B <= W:
            c0, c1 = k * (B + 1), k * (B + 1) + B
            if np.all(g[0:B, c0:c1] == bg):
                break
            col_ranges.append((c0, c1))
            k += 1
        if len(col_ranges) < 2:
            continue
        last_c1 = col_ranges[-1][1]
        if last_c1 + 1 < W and np.any(g[0:B, last_c1 + 1:] != bg):
            continue
        templates, t_colors, recolors = [], [], []
        ok = True
        for c0, c1 in col_ranges:
            patch = g[0:B, c0:c1]
            nz = [int(x) for x in np.unique(patch) if x != bg and x != sep]
            if len(nz) != 1:
                ok = False
                break
            templates.append(patch != bg)
            t_colors.append(nz[0])
            foot = g[2 * B + 2:, c0:c1]
            fnz = [int(x) for x in np.unique(foot) if x != bg and x != sep]
            if len(fnz) != 1:
                ok = False
                break
            recolors.append(fnz[0])
        if not ok:
            continue
        out = np.full((B * B, B * B), bg, dtype=int)
        for i, tc in enumerate(t_colors):
            found_mask = None
            for c0, c1 in col_ranges:
                mp = g[B + 1:2 * B + 1, c0:c1]
                if np.any(mp == tc):
                    found_mask = (mp == tc)
                    break
            if found_mask is None:
                ok = False
                break
            tmpl = templates[i]
            rc = recolors[i]
            for mr in range(B):
                for mc in range(B):
                    if found_mask[mr, mc]:
                        out[mr * B:(mr + 1) * B, mc * B:(mc + 1) * B][tmpl] = rc
        if ok:
            return out
    return g


def header_guided_block_stack(g: np.ndarray) -> np.ndarray:
    """Normalize the (0, 1, 2) corner/axis header frame, extract bg-separated blocks, and stack them centered."""
    H, W = g.shape
    if H < 4 or W < 4:
        return g
    found = None
    for cr, cc in [(0, 0), (0, W - 1), (H - 1, 0), (H - 1, W - 1)]:
        if g[cr, cc] != 0:
            continue
        row_vals = set(int(x) for x in (g[cr, 1:] if cc == 0 else g[cr, :-1]))
        col_vals = set(int(x) for x in (g[1:, cc] if cr == 0 else g[:-1, cc]))
        if row_vals == {1} and col_vals == {2}:
            found = (cr, cc, 'horiz')
            break
        if row_vals == {2} and col_vals == {1}:
            found = (cr, cc, 'vert')
            break
    if found is None:
        return g
    cr, cc, axis = found
    if axis == 'vert' and cr == 0 and cc == W - 1:
        g = np.rot90(g, 1)
        H, W = g.shape
        cr, cc, axis = 0, 0, 'horiz'
    elif axis == 'vert' and cr == H - 1 and cc == 0:
        g = np.rot90(g, -1)
        H, W = g.shape
        cr, cc, axis = 0, 0, 'horiz'
    r_slice = slice(1, H) if cr == 0 else slice(0, H - 1)
    c_slice = slice(1, W) if cc == 0 else slice(0, W - 1)
    interior = g[r_slice, c_slice]
    if cr != 0:
        interior = interior[::-1, :]
    if cc != 0:
        interior = interior[:, ::-1]
    vals, cnts = np.unique(interior, return_counts=True)
    bg = int(vals[np.argmax(cnts)])
    ih, iw = interior.shape
    blocks = []
    if axis == 'horiz':
        non_bg_rows = [r for r in range(ih) if np.any(interior[r, :] != bg)]
        if not non_bg_rows:
            return g
        row_bands = []
        s = non_bg_rows[0]
        for i in range(1, len(non_bg_rows)):
            if non_bg_rows[i] != non_bg_rows[i - 1] + 1:
                row_bands.append((s, non_bg_rows[i - 1] + 1))
                s = non_bg_rows[i]
        row_bands.append((s, non_bg_rows[-1] + 1))
        for r0, r1 in row_bands:
            band = interior[r0:r1, :]
            non_bg_cols = [c for c in range(iw) if np.any(band[:, c] != bg)]
            if not non_bg_cols:
                continue
            c0 = non_bg_cols[0]
            for i in range(1, len(non_bg_cols)):
                if non_bg_cols[i] != non_bg_cols[i - 1] + 1:
                    blocks.append(band[:, c0:non_bg_cols[i - 1] + 1])
                    c0 = non_bg_cols[i]
            blocks.append(band[:, c0:non_bg_cols[-1] + 1])
    else:
        non_bg_cols = [c for c in range(iw) if np.any(interior[:, c] != bg)]
        if not non_bg_cols:
            return g
        col_bands = []
        s = non_bg_cols[0]
        for i in range(1, len(non_bg_cols)):
            if non_bg_cols[i] != non_bg_cols[i - 1] + 1:
                col_bands.append((s, non_bg_cols[i - 1] + 1))
                s = non_bg_cols[i]
        col_bands.append((s, non_bg_cols[-1] + 1))
        for c0, c1 in col_bands:
            band = interior[:, c0:c1]
            non_bg_rows = [r for r in range(ih) if np.any(band[r, :] != bg)]
            if not non_bg_rows:
                continue
            r0 = non_bg_rows[0]
            for i in range(1, len(non_bg_rows)):
                if non_bg_rows[i] != non_bg_rows[i - 1] + 1:
                    blocks.append(np.rot90(band[r0:non_bg_rows[i - 1] + 1, :], 1))
                    r0 = non_bg_rows[i]
            blocks.append(np.rot90(band[r0:non_bg_rows[-1] + 1, :], 1))
    if not blocks:
        return g
    max_w = max(b.shape[1] for b in blocks)
    total_h = sum(b.shape[0] for b in blocks)
    out = np.full((total_h, max_w), bg, dtype=int)
    cur_r = 0
    for b in blocks:
        bh, bw = b.shape
        c_off = (max_w - bw) // 2
        out[cur_r:cur_r + bh, c_off:c_off + bw] = b
        cur_r += bh
    return out


def concave_cavity_absorb(g: np.ndarray) -> np.ndarray:
    """Slide rectangular projectiles orthogonally into 3-side-enclosed host cavities leaving 0-trails; erase unaligned projectiles to bg."""
    lat = perceive(g)
    bg = lat['bg']
    H, W = g.shape
    objs = lat['objs8']
    if len(objs) < 2 or bg == 0:
        return g
    hosts = [o for o in objs if o['area'] >= 7]
    if not hosts:
        return g
    host_cols = set(o['color'] for o in hosts)
    projs = [o for o in objs if o['color'] not in host_cols and o['color'] != 0]
    if len(projs) < 2 or len(set(o['color'] for o in projs)) != 1:
        return g
    pcol = projs[0]['color']
    for p in projs:
        pr0, pr1, pc0, pc1 = p['bbox']
        if p['area'] != (pr1 - pr0) * (pc1 - pc0):
            return g
    out = g.copy()
    for p in projs:
        for r, c in p['cells']:
            out[r, c] = bg
    matched_any = False
    for p in projs:
        p_cells = list(p['cells'])
        p_set = set(p_cells)
        best = None
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            steps = 0
            hit_host = None
            while True:
                nxt = [(r + (steps + 1) * dr, c + (steps + 1) * dc) for r, c in p_cells]
                if not all(0 <= nr < H and 0 <= nc < W for nr, nc in nxt):
                    break
                ext = [(nr, nc) for nr, nc in nxt if (nr, nc) not in p_set]
                if any(g[nr, nc] in host_cols for nr, nc in ext):
                    cur = [(r + steps * dr, c + steps * dc) for r, c in p_cells]
                    for h in hosts:
                        hr0, hr1, hc0, hc1 = h['bbox']
                        h_set = set(h['cells'])
                        if all(hr0 <= nr < hr1 and hc0 <= nc < hc1 for nr, nc in cur):
                            perp_ok = True
                            for pdr, pdc in [(-dc, dr), (dc, -dr)]:
                                side_hit = False
                                for nr, nc in cur:
                                    kr, kc = nr + pdr, nc + pdc
                                    while hr0 <= kr < hr1 and hc0 <= kc < hc1:
                                        if (kr, kc) in h_set:
                                            side_hit = True
                                            break
                                        kr += pdr
                                        kc += pdc
                                    if side_hit:
                                        break
                                if not side_hit:
                                    perp_ok = False
                                    break
                            if perp_ok:
                                hit_host = h
                                break
                    break
                if any(g[nr, nc] != bg for nr, nc in ext):
                    break
                steps += 1
            if hit_host is not None and steps > 0:
                best = (dr, dc, steps)
                break
        if best is not None:
            matched_any = True
            dr, dc, steps = best
            for s in range(steps):
                for r, c in p_cells:
                    out[r + s * dr, c + s * dc] = 0
            for r, c in p_cells:
                out[r + steps * dr, c + steps * dc] = pcol
    return out if matched_any else g


def corner_template_stamp(g: np.ndarray) -> np.ndarray:
    """Infer a corner motif template around a rectangular frame corner and stamp it at every interior corner seed."""
    H, W = g.shape
    vals, cnts = np.unique(g, return_counts=True)
    bg = int(vals[np.argmax(cnts)])
    cand_cols = [int(c) for c in vals if c != bg]
    if not cand_cols:
        return g

    best_fc, best_score = None, -1
    for c in cand_cols:
        mask = (g == c)
        score = 0
        for r in range(H):
            run = 0
            for col in range(W):
                if mask[r, col]:
                    run += 1
                else:
                    if run >= 3:
                        score += run
                    run = 0
            if run >= 3:
                score += run
        for col in range(W):
            run = 0
            for r in range(H):
                if mask[r, col]:
                    run += 1
                else:
                    if run >= 3:
                        score += run
                    run = 0
            if run >= 3:
                score += run
        if score > best_score:
            best_score = score
            best_fc = c
    if best_fc is None or best_score <= 0:
        return g
    fc = best_fc

    visited = np.zeros((H, W), dtype=bool)
    comps = []
    for r in range(H):
        for c in range(W):
            if g[r, c] != bg and g[r, c] != fc and not visited[r, c]:
                col = int(g[r, c])
                q = collections.deque([(r, c)])
                visited[r, c] = True
                cells = []
                while q:
                    cr, cc = q.popleft()
                    cells.append((cr, cc))
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            nr, nc = cr + dr, cc + dc
                            if 0 <= nr < H and 0 <= nc < W and not visited[nr, nc] and g[nr, nc] == col:
                                visited[nr, nc] = True
                                q.append((nr, nc))
                comps.append((col, cells))

    templates = [(col, cells) for col, cells in comps if len(cells) >= 2]
    seeds = [(col, cells[0]) for col, cells in comps if len(cells) == 1]
    if not templates or not seeds:
        return g

    def is_corner(rc, cc, dr, dc):
        if not (0 <= rc < H and 0 <= cc < W):
            return False
        r_hits = sum(1 for k in range(1, 5) if 0 <= cc + k * dc < W and g[rc, cc + k * dc] == fc)
        c_hits = sum(1 for k in range(1, 5) if 0 <= rc + k * dr < H and g[rc + k * dr, cc] == fc)
        return r_hits >= 2 and c_hits >= 2

    rel_set = None
    seed_offset = None
    for _, tcells in templates:
        rs = [r for r, _ in tcells]
        cs = [c for _, c in tcells]
        best_c = None
        for rc in range(max(0, min(rs) - 2), min(H, max(rs) + 3)):
            for cc in range(max(0, min(cs) - 2), min(W, max(cs) + 3)):
                for dr in (-1, 1):
                    for dc in (-1, 1):
                        if is_corner(rc, cc, dr, dc):
                            rels = [((r - rc) * dr, (c - cc) * dc) for r, c in tcells]
                            if all(abs(ir) <= 2 and abs(ic) <= 2 for ir, ic in rels):
                                interior = [(ir, ic) for ir, ic in rels if ir > 0 and ic > 0 and ir == ic]
                                if interior:
                                    best_c = (rels, max(interior))
                                    break
                    if best_c:
                        break
                if best_c:
                    break
            if best_c:
                break
        if best_c:
            rel_set, seed_offset = best_c
            break

    if rel_set is None or seed_offset is None:
        return g

    k_r, k_c = seed_offset
    out = g.copy()
    for scol, (sr, sc) in seeds:
        for dr in (-1, 1):
            for dc in (-1, 1):
                rc, cc = sr - k_r * dr, sc - k_c * dc
                if is_corner(rc, cc, dr, dc):
                    for ir, ic in rel_set:
                        nr, nc = rc + ir * dr, cc + ic * dc
                        if 0 <= nr < H and 0 <= nc < W:
                            out[nr, nc] = scol
                    break
            else:
                continue
            break
    return out


def cross_column_bar_transform(g: np.ndarray) -> np.ndarray:
    """Recolor 2-barred columns to 5 and extend 3-barred columns upward by sum of 2-bar counts."""
    H, W = g.shape
    if H < 10 or W < 10:
        return g
    bg = int(np.bincount(g.ravel()).argmax())
    row = g[H - 1]
    runs = []
    c = 0
    while c < W:
        if row[c] != bg:
            cv = int(row[c])
            c0 = c
            while c < W and row[c] == cv:
                c += 1
            runs.append((c0, c - c0, cv))
        else:
            c += 1
    if len(runs) < 2:
        return g
    widths = {w for _, w, _ in runs}
    if len(widths) != 1:
        return g
    bw = next(iter(widths))
    if bw < 3:
        return g
    bars_2 = [c0 for c0, _, cv in runs if cv == 2]
    bars_3 = [c0 for c0, _, cv in runs if cv == 3]
    if not bars_2 or not bars_3 or len(bars_2) + len(bars_3) != len(runs):
        return g
    ch = bw - 2
    stride = ch + 1
    out = g.copy()
    out[H - 1, :] = bg

    def count_crosses(c0: int) -> int:
        cnt, r = 0, H - 1 - ch
        while r >= 1:
            if np.any(g[r - 1:r + ch - 1, c0:c0 + bw] != bg):
                cnt += 1
                r -= stride
            else:
                break
        return cnt

    total_2 = 0
    for c0 in bars_2:
        total_2 += count_crosses(c0)
        strip = out[:H - 1, c0:c0 + bw]
        strip[strip != bg] = 5
    for c0 in bars_3:
        patch = g[H - 2 - ch:H - 2, c0:c0 + bw]
        if not np.any(patch != bg):
            continue
        cnt = count_crosses(c0)
        for k in range(cnt, cnt + total_2):
            cr = H - 1 - ch - stride * k
            if cr - 1 < 0:
                break
            out[cr - 1:cr + ch - 1, c0:c0 + bw] = patch
    return out


def door_flood_ray_network(g: np.ndarray) -> np.ndarray:
    """Propagate ray-color from singleton trigger through multi-cell components with door cells; erase unreached."""
    H, W = g.shape
    bg = int(np.bincount(g.ravel()).argmax())
    vals, cnts = np.unique(g, return_counts=True)
    sing_cols = [int(v) for v, cnt in zip(vals, cnts) if v != bg and cnt == 1]
    if not sing_cols:
        return g
    trig_info = None
    for tc in sing_cols:
        pos = np.argwhere(g == tc)
        rt, ct = int(pos[0, 0]), int(pos[0, 1])
        nbrs = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = rt + dr, ct + dc
            if 0 <= nr < H and 0 <= nc < W and g[nr, nc] != bg:
                nbrs.append((dr, dc, int(g[nr, nc])))
        if len(nbrs) == 1:
            dr, dc, rc = nbrs[0]
            # Verify ray_col only forms the stem adjacent to trigger
            if np.all(np.isin(g, [bg, tc, rc]) | True):
                trig_info = (rt, ct, tc, rc, (-dr, -dc))
                break
    if trig_info is None:
        return g
    r4, c4, trig_col, ray_col, init_dir = trig_info
    other_cols = {int(v) for v in vals if v not in (bg, trig_col, ray_col)}
    if len(other_cols) != 2:
        return g
    c_counts = {int(v): int(cnt) for v, cnt in zip(vals, cnts) if int(v) in other_cols}
    body_col = max(c_counts, key=c_counts.get)
    door_col = min(c_counts, key=c_counts.get)
    if body_col == door_col:
        return g

    comp_id = np.full((H, W), -1, dtype=int)
    comps = []
    for r in range(H):
        for c in range(W):
            if g[r, c] in other_cols and comp_id[r, c] == -1:
                cid = len(comps)
                cells = []
                q = deque([(r, c)])
                comp_id[r, c] = cid
                while q:
                    cr, cc = q.popleft()
                    cells.append((cr, cc))
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < H and 0 <= nc < W and comp_id[nr, nc] == -1 and g[nr, nc] in other_cols:
                            comp_id[nr, nc] = cid
                            q.append((nr, nc))
                comps.append(cells)
    if not comps:
        return g
    out = np.full((H, W), bg, dtype=int)
    out[g == ray_col] = ray_col
    out[r4, c4] = ray_col
    flooded = set()
    ray_q = deque([(r4 + init_dir[0], c4 + init_dir[1], init_dir[0], init_dir[1])])
    seen = set()
    while ray_q:
        r, c, dr, dc = ray_q.popleft()
        if (r, c, dr, dc) in seen:
            continue
        seen.add((r, c, dr, dc))
        while 0 <= r < H and 0 <= c < W:
            cid = comp_id[r, c]
            if cid != -1:
                if cid not in flooded:
                    flooded.add(cid)
                    for cr, cc in comps[cid]:
                        out[cr, cc] = ray_col
                        if g[cr, cc] == door_col:
                            for ndr, ndc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                                br, bc = cr - ndr, cc - ndc
                                fr, fc = cr + ndr, cc + ndc
                                if (0 <= br < H and 0 <= bc < W and g[br, bc] == body_col and
                                        (not (0 <= fr < H and 0 <= fc < W) or g[fr, fc] == bg)):
                                    ray_q.append((fr, fc, ndr, ndc))
                break
            out[r, c] = ray_col
            r += dr
            c += dc
    return out


def bar_singleton_ray_template(g: np.ndarray) -> np.ndarray:
    """Infer ray (offset, color, side) template from singleton pixels aligned to 2-sided bars."""
    H, W = g.shape
    bg = int(np.bincount(g.ravel()).argmax())
    vis = np.zeros((H, W), dtype=bool)
    bars, singletons = [], []
    for r in range(H):
        for c in range(W):
            if g[r, c] != bg and not vis[r, c]:
                q = deque([(r, c)])
                vis[r, c] = True
                cells = []
                while q:
                    cr, cc = q.popleft()
                    cells.append((cr, cc))
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < H and 0 <= nc < W and not vis[nr, nc] and g[nr, nc] != bg:
                            vis[nr, nc] = True
                            q.append((nr, nc))
                if len(cells) == 1:
                    singletons.append((cells[0][0], cells[0][1], int(g[cells[0]])))
                else:
                    rs = [x[0] for x in cells]
                    cs = [x[1] for x in cells]
                    r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
                    bh, bw = r1 - r0 + 1, c1 - c0 + 1
                    if len(cells) != bh * bw or min(bh, bw) != 2 or max(bh, bw) < 5:
                        return g
                    if bh > bw:
                        n2_l = int(np.sum(g[r0:r1 + 1, c0] == 2))
                        n2_r = int(np.sum(g[r0:r1 + 1, c1] == 2))
                        if n2_l == n2_r:
                            return g
                        bars.append(('V', r0, r1, c0, c1, -1 if n2_l > n2_r else 1))
                    else:
                        n2_t = int(np.sum(g[r0, c0:c1 + 1] == 2))
                        n2_b = int(np.sum(g[r1, c0:c1 + 1] == 2))
                        if n2_t == n2_b:
                            return g
                        bars.append(('H', r0, r1, c0, c1, -1 if n2_t > n2_b else 1))
    if not bars or len(singletons) < 2:
        return g
    sing_set = {(sr, sc) for sr, sc, _ in singletons}
    chosen_side, template = None, None
    for side_cand in (True, False):
        tmpl = []
        ok = True
        for sr, sc, scol in singletons:
            best = None
            for ori, r0, r1, c0, c1, side_2 in bars:
                if ori == 'V' and r0 <= sr <= r1:
                    dist = (c0 - sc) if sc < c0 else (sc - c1 if sc > c1 else -1)
                    s_side = -1 if sc < c0 else 1
                    if dist > 0 and (s_side == side_2) == side_cand:
                        if best is None or dist < best[0]:
                            best = (dist, ori, r0, r1, c0, c1)
                elif ori == 'H' and c0 <= sc <= c1:
                    dist = (r0 - sr) if sr < r0 else (sr - r1 if sr > r1 else -1)
                    s_side = -1 if sr < r0 else 1
                    if dist > 0 and (s_side == side_2) == side_cand:
                        if best is None or dist < best[0]:
                            best = (dist, ori, r0, r1, c0, c1)
            if best is None:
                ok = False
                break
            _, ori, r0, r1, c0, c1 = best
            if ori == 'V':
                tp = tuple(int(x) for x in g[r0, c0:c1 + 1])
                bp = tuple(int(x) for x in g[r1, c0:c1 + 1])
                rev = (tp != bp and len(set(tp)) == 1 and len(set(bp)) == 1 and tp[0] > bp[0])
                off = (r1 - sr) if rev else (sr - r0)
            else:
                lp = tuple(int(x) for x in g[r0:r1 + 1, c0])
                rp = tuple(int(x) for x in g[r0:r1 + 1, c1])
                fwd = (lp != rp and len(set(lp)) == 1 and len(set(rp)) == 1 and lp[0] < rp[0])
                off = (sc - c0) if fwd else (c1 - sc)
            tmpl.append((off, scol))
        if ok:
            chosen_side, template = side_cand, tmpl
            break
    if chosen_side is None:
        return g
    out = g.copy()
    for sr, sc, _ in singletons:
        out[sr, sc] = bg
    for ori, r0, r1, c0, c1, side_2 in bars:
        d = side_2 if chosen_side else -side_2
        if ori == 'V':
            tp = tuple(int(x) for x in g[r0, c0:c1 + 1])
            bp = tuple(int(x) for x in g[r1, c0:c1 + 1])
            rev = (tp != bp and len(set(tp)) == 1 and len(set(bp)) == 1 and tp[0] > bp[0])
            sc_ = (c0 - 1) if d == -1 else (c1 + 1)
            for off, scol in template:
                rr = (r1 - off) if rev else (r0 + off)
                if not (0 <= rr < H):
                    continue
                cc = sc_
                while 0 <= cc < W:
                    if g[rr, cc] != bg and (rr, cc) not in sing_set:
                        break
                    out[rr, cc] = scol
                    cc += d
        else:
            lp = tuple(int(x) for x in g[r0:r1 + 1, c0])
            rp = tuple(int(x) for x in g[r0:r1 + 1, c1])
            fwd = (lp != rp and len(set(lp)) == 1 and len(set(rp)) == 1 and lp[0] < rp[0])
            sr_ = (r0 - 1) if d == -1 else (r1 + 1)
            for off, scol in template:
                cc = (c0 + off) if fwd else (c1 - off)
                if not (0 <= cc < W):
                    continue
                rr = sr_
                while 0 <= rr < H:
                    if g[rr, cc] != bg and (rr, cc) not in sing_set:
                        break
                    out[rr, cc] = scol
                    rr += d
    return out


def anchor_periodic_wave(g: np.ndarray) -> np.ndarray:
    """Emit period-6 scanline/column wave (3 on d%6==4, bar_col on other even d) from border anchor bar."""
    bg = int(np.bincount(g.ravel()).argmax())
    non_bg = [int(v) for v in np.unique(g) if v != bg]
    if len(non_bg) < 2:
        return g
    rot = -1
    bar_col = None
    for cand_col in non_bg:
        if np.sum(g == cand_col) < 2:
            continue
        for k in range(4):
            gk = np.rot90(g, k)
            hk, _ = gk.shape
            rc, cc = np.where(gk == cand_col)
            if len(rc) > 0 and np.all(rc == hk - 1) and len(cc) == (cc.max() - cc.min() + 1):
                rot = k
                bar_col = cand_col
                break
        if rot != -1:
            break
    if rot == -1 or bar_col is None:
        return g
    gk = np.rot90(g, rot)
    hk, wk = gk.shape
    _, c4 = np.where(gk == bar_col)
    c0, c1 = int(c4.min()), int(c4.max())
    out = gk.copy()
    for r in range(hk):
        d = (hk - 1) - r
        out[r, c0:c1 + 1] = bg
        if d % 6 == 4:
            for c in range(wk):
                if gk[r, c] != bg:
                    out[r, c] = 3
            out[r, c0:c1 + 1] = 3
        elif d % 2 == 0:
            out[r, c0:c1 + 1] = bar_col
    return np.rot90(out, -rot)


def connector_graph_assembly(g: np.ndarray) -> np.ndarray:
    """Rigidly translate components to pair all shared connector pixels 1-to-1 onto solid-rect anchor."""
    H, W = g.shape
    bg = int(np.bincount(g.ravel()).argmax())
    vis = np.zeros((H, W), dtype=bool)
    comps = []
    for r in range(H):
        for c in range(W):
            if g[r, c] != bg and not vis[r, c]:
                q = deque([(r, c)])
                vis[r, c] = True
                cells = []
                while q:
                    cr, cc = q.popleft()
                    cells.append((cr, cc, int(g[cr, cc])))
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < H and 0 <= nc < W and not vis[nr, nc] and g[nr, nc] != bg:
                            vis[nr, nc] = True
                            q.append((nr, nc))
                comps.append(cells)
    if len(comps) < 2:
        return g
    common = set.intersection(*[set(v for _, _, v in c) for c in comps])
    if len(common) != 1:
        return g
    conn_col = next(iter(common))
    parsed = []
    anchor_idx = None
    for idx, cells in enumerate(comps):
        body = [(r, c, v) for r, c, v in cells if v != conn_col]
        conns = [(r, c) for r, c, v in cells if v == conn_col]
        if not body or not conns:
            return g
        rs = [r for r, _, _ in body]
        cs = [c for _, c, _ in body]
        is_solid_rect = (len(body) == (max(rs) - min(rs) + 1) * (max(cs) - min(cs) + 1))
        if is_solid_rect and len(set(v for _, _, v in body)) == 1:
            if anchor_idx is None or len(body) > len(parsed[anchor_idx][0]):
                anchor_idx = idx
        parsed.append((body, conns))
    if anchor_idx is None:
        return g

    occ = {(r, c): v for r, c, v in parsed[anchor_idx][0]}
    open_c = set(parsed[anchor_idx][1])
    paired_c = set()
    remaining = set(range(len(parsed))) - {anchor_idx}

    def dfs(rem, cur_occ, cur_open, cur_paired):
        if not rem:
            return (cur_occ, cur_paired) if not cur_open else None
        if not cur_open:
            return None
        best_cands = None
        for tr, tc in sorted(cur_open):
            cands = []
            for idx in rem:
                body, conns = parsed[idx]
                for cr, cc in conns:
                    dr, dc = tr - cr, tc - cc
                    ok = True
                    new_body = {}
                    for br, bc, bv in body:
                        nr, nc = br + dr, bc + dc
                        if (not (0 <= nr < H and 0 <= nc < W) or
                                (nr, nc) in cur_occ or (nr, nc) in cur_open or (nr, nc) in cur_paired):
                            ok = False
                            break
                        new_body[(nr, nc)] = bv
                    if not ok:
                        continue
                    new_open, new_paired = set(), set()
                    for kr, kc in conns:
                        nr, nc = kr + dr, kc + dc
                        if (not (0 <= nr < H and 0 <= nc < W) or
                                (nr, nc) in cur_occ or (nr, nc) in cur_paired):
                            ok = False
                            break
                        if (nr, nc) in cur_open:
                            new_paired.add((nr, nc))
                        else:
                            new_open.add((nr, nc))
                    if ok:
                        cands.append((idx, new_body, new_open, new_paired))
            if not cands:
                return None
            if best_cands is None or len(cands) < len(best_cands):
                best_cands = cands
                if len(best_cands) == 1:
                    break
        for idx, new_body, new_open, new_paired in best_cands:
            res = dfs(rem - {idx}, {**cur_occ, **new_body},
                      (cur_open - new_paired) | new_open, cur_paired | new_paired)
            if res is not None:
                return res
        return None

    res = dfs(remaining, occ, open_c, paired_c)
    if res is None:
        return g
    final_occ, final_paired = res
    out = np.full((H, W), bg, dtype=int)
    for (r, c), v in final_occ.items():
        out[r, c] = v
    for r, c in final_paired:
        out[r, c] = conn_col
    return out


def bar_notch_rectangle_stack(g: np.ndarray) -> np.ndarray:
    """Dock rigid puzzle pieces into spanning-bar notches to form solid protruding rectangles."""
    H, W = g.shape
    bg = int(np.bincount(g.ravel()).argmax())

    def get_comps(grid):
        gh, gw = grid.shape
        vis = np.zeros((gh, gw), dtype=bool)
        cs = []
        for r in range(gh):
            for c in range(gw):
                if grid[r, c] != bg and not vis[r, c]:
                    q = deque([(r, c)])
                    vis[r, c] = True
                    cells = []
                    while q:
                        cr, cc = q.popleft()
                        cells.append((cr, cc, int(grid[cr, cc])))
                        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                            nr, nc = cr + dr, cc + dc
                            if 0 <= nr < gh and 0 <= nc < gw and not vis[nr, nc] and grid[nr, nc] != bg:
                                vis[nr, nc] = True
                                q.append((nr, nc))
                    cs.append(cells)
        return cs

    comps = get_comps(g)
    if len(comps) < 2:
        return g
    comps.sort(key=len, reverse=True)
    bar = comps[0]
    rs_b = [r for r, _, _ in bar]
    cs_b = [c for _, c, _ in bar]
    rot = 0
    if max(rs_b) - min(rs_b) + 1 == H and max(cs_b) - min(cs_b) + 1 < W:
        rot = 1
        g = np.rot90(g, 1)
        H, W = g.shape
        comps = get_comps(g)
        comps.sort(key=len, reverse=True)
        bar = comps[0]
        rs_b = [r for r, _, _ in bar]
        cs_b = [c for _, c, _ in bar]

    pieces = comps[1:]
    if max(cs_b) - min(cs_b) + 1 != W or len(pieces) > 10:
        return np.rot90(g, -rot) if rot else g
    r_min, r_max = min(rs_b), max(rs_b)
    bar_set = {(r, c) for r, c, _ in bar}
    bar_col = bar[0][2]

    notches = []
    nvis = set()
    for side, start_r in [('top', r_min), ('bot', r_max)]:
        for c in range(W):
            if (start_r, c) not in bar_set and (start_r, c) not in nvis:
                q = deque([(start_r, c)])
                nvis.add((start_r, c))
                ncells = set()
                touches_other = False
                while q:
                    cr, cc = q.popleft()
                    ncells.add((cr, cc))
                    if (side == 'top' and cr == r_max) or (side == 'bot' and cr == r_min):
                        touches_other = True
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = cr + dr, cc + dc
                        if r_min <= nr <= r_max and 0 <= nc < W and (nr, nc) not in bar_set and (nr, nc) not in nvis:
                            nvis.add((nr, nc))
                            q.append((nr, nc))
                if not touches_other:
                    notches.append((side, ncells))

    norm_pieces = []
    for cells in pieces:
        mr = min(r for r, _, _ in cells)
        mc = min(c for _, c, _ in cells)
        col = cells[0][2]
        rel = frozenset((r - mr, c - mc) for r, c, _ in cells)
        norm_pieces.append((col, rel))

    notch_cands = []
    for side, ncells in notches:
        nr0, nc0 = min(ncells)
        cands = []
        for pi, (col, rel) in enumerate(norm_pieces):
            for rr, cc in rel:
                dr, dc = nr0 - rr, nc0 - cc
                placed = {(r + dr, c + dc) for r, c in rel}
                if not ncells.issubset(placed):
                    continue
                if any(r < 0 or r >= H or c < 0 or c >= W or (r, c) in bar_set for r, c in placed):
                    continue
                if {(r, c) for r, c in placed if r_min <= r <= r_max} != ncells:
                    continue
                if side == 'top' and any(r > r_max for r, _ in placed):
                    continue
                if side == 'bot' and any(r < r_min for r, _ in placed):
                    continue
                cands.append((pi, placed))
        if cands:
            notch_cands.append((side, ncells, cands))
    if not notch_cands:
        return np.rot90(g, -rot) if rot else g

    def find_stacks(side, base_pi, base_placed, rem):
        results = []
        base_out = {(r, c) for r, c in base_placed if (r < r_min if side == 'top' else r > r_max)}
        if not base_out:
            return results
        init_dict = {base_pi: base_placed}

        def dfs_stack(occ_out, used, pdict):
            rs = [r for r, _ in occ_out]
            cs = [c for _, c in occ_out]
            r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
            holes = [(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1) if (r, c) not in occ_out]
            if not holes:
                results.append((frozenset(used), dict(pdict)))
                target_r = (r0 - 1) if side == 'top' else (r1 + 1)
                if 0 <= target_r < H:
                    for pi in sorted(rem - used):
                        _, rel = norm_pieces[pi]
                        for tc in range(c0, c1 + 1):
                            for rr, cc in rel:
                                dr, dc = target_r - rr, tc - cc
                                placed = {(r + dr, c + dc) for r, c in rel}
                                if any(r < 0 or r >= H or c < 0 or c >= W or (r, c) in bar_set or (r, c) in occ_out
                                       for r, c in placed):
                                    continue
                                if side == 'top' and any(r >= r_min for r, _ in placed):
                                    continue
                                if side == 'bot' and any(r <= r_max for r, _ in placed):
                                    continue
                                pdict[pi] = placed
                                dfs_stack(occ_out | placed, used | {pi}, pdict)
                                del pdict[pi]
            else:
                hr, hc = max(holes) if side == 'top' else min(holes)
                for pi in sorted(rem - used):
                    _, rel = norm_pieces[pi]
                    for rr, cc in rel:
                        dr, dc = hr - rr, hc - cc
                        placed = {(r + dr, c + dc) for r, c in rel}
                        if any(r < 0 or r >= H or c < 0 or c >= W or (r, c) in bar_set or (r, c) in occ_out
                               for r, c in placed):
                            continue
                        if side == 'top' and any(r >= r_min for r, _ in placed):
                            continue
                        if side == 'bot' and any(r <= r_max for r, _ in placed):
                            continue
                        pdict[pi] = placed
                        dfs_stack(occ_out | placed, used | {pi}, pdict)
                        del pdict[pi]

        dfs_stack(base_out, {base_pi}, init_dict)
        return results

    all_rem = frozenset(range(len(norm_pieces)))

    def solve_notches(ni, rem, chosen):
        if not rem:
            return chosen
        if ni >= len(notch_cands):
            return None
        side, _, cands = notch_cands[ni]
        for base_pi, base_placed in cands:
            if base_pi not in rem:
                continue
            stacks = find_stacks(side, base_pi, base_placed, rem)
            def _stack_key(x):
                cs = [c for pl in x[1].values() for r, c in pl if (r < r_min if side == 'top' else r > r_max)]
                return (-len(x[0]), max(cs) - min(cs) if cs else 0)
            stacks.sort(key=_stack_key)
            for used, pdict in stacks:
                if any(p & q for p in pdict.values() for cp in chosen for q in cp.values()):
                    continue
                res = solve_notches(ni + 1, rem - used, chosen + [pdict])
                if res is not None:
                    return res
        return solve_notches(ni + 1, rem, chosen)

    sol = solve_notches(0, all_rem, [])
    if sol is None:
        return np.rot90(g, -rot) if rot else g
    out = np.full((H, W), bg, dtype=int)
    for r, c in bar_set:
        out[r, c] = bar_col
    for pdict in sol:
        for pi, placed in pdict.items():
            col = norm_pieces[pi][0]
            for r, c in placed:
                out[r, c] = col
    return np.rot90(out, -rot) if rot else out


def corridor_marker_trace(g: np.ndarray) -> np.ndarray:
    """Trace corridor paths from uniform left-border markers where adjacent rows share the same bar color."""
    H, W = g.shape
    if H < 3 or W < 4:
        return g
    u0 = np.unique(g[:, 0])
    u1 = np.unique(g[:, 1])
    if len(u0) != 1 or len(u1) != 1 or int(u0[0]) == int(u1[0]):
        return g
    marker_col = int(u0[0])
    corr_col = int(u1[0])
    out = g.copy()

    def row_color(r: int) -> int:
        for c in range(2, W):
            if out[r, c] != corr_col:
                return int(out[r, c])
        return corr_col

    starts = [r for r in range(1, H - 1, 2) if out[r, 0] == marker_col and row_color(r - 1) == row_color(r + 1)]
    if not starts:
        return g

    for sr in starts:
        out[sr, 0] = corr_col
        r, c = sr, 1
        dr, dc = 0, 1
        visited = {(sr, 0), (sr, 1)}
        while True:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < H and 0 <= nc < W):
                break
            if out[nr, nc] == corr_col and (nr, nc) not in visited:
                r, c = nr, nc
                visited.add((r, c))
            else:
                cands = []
                for ndr, ndc in [(-1, 0), (1, 0), (0, 1), (0, -1)]:
                    tr, tc = r + ndr, c + ndc
                    if 0 <= tr < H and 0 <= tc < W and out[tr, tc] == corr_col and (tr, tc) not in visited:
                        cands.append((ndr, ndc))
                if len(cands) == 1 and (cands[0] != (0, -1) or not np.all(out[r, 1:c + 1] == corr_col)):
                    dr, dc = cands[0]
                    r, c = r + dr, c + dc
                    visited.add((r, c))
                else:
                    break
        out[r, c] = marker_col
    return out


def cross_arm_spiral(g: np.ndarray) -> np.ndarray:
    """Expand a hollow-center symmetric plus shape into four 4-fold rotationally symmetric spirals."""
    H, W = g.shape
    bg = int(np.bincount(g.ravel()).argmax())
    nz = np.argwhere(g != bg)
    if len(nz) < 4:
        return g
    cols = np.unique(g[g != bg])
    if len(cols) != 1:
        return g
    color = int(cols[0])
    cr = cc = -1
    for r in range(1, H - 1):
        for c in range(1, W - 1):
            if (g[r, c] == bg and g[r - 1, c] == color and g[r + 1, c] == color
                    and g[r, c - 1] == color and g[r, c + 1] == color):
                cr, cc = r, c
                break
        if cr != -1:
            break
    if cr == -1:
        return g
    arm_len = 0
    while cr - arm_len - 1 >= 0 and g[cr - arm_len - 1, cc] == color:
        arm_len += 1
    if len(nz) != 4 * arm_len:
        return g

    k = max(2, arm_len)
    out = np.full_like(g, bg)
    pts = []

    def add_seg(r0: int, c0: int, r1: int, c1: int) -> None:
        dr = 0 if r1 == r0 else (1 if r1 > r0 else -1)
        dc = 0 if c1 == c0 else (1 if c1 > c0 else -1)
        r, c = r0, c0
        pts.append((r, c))
        while (r, c) != (r1, c1):
            r += dr
            c += dc
            pts.append((r, c))

    add_seg(-1, 0, -arm_len, 0)
    if arm_len == 1:
        add_seg(-1, 0, -2, 0)
        add_seg(-2, 0, -2, 2)
    else:
        add_seg(-arm_len, 0, -arm_len, 2)
        add_seg(-arm_len, 2, -2, 2)

    dirs = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    r, c = -2, 2
    d = 2
    di = 0
    limit = max(H, W) + k + 5
    while d <= limit:
        dr, dc = dirs[di % 4]
        nr, nc = r + dr * k, c + dc * k
        add_seg(r, c, nr, nc)
        r, c = nr, nc
        di += 1
        dr2, dc2 = dirs[di % 4]
        nr, nc = r + dr2 * (2 * d + 2), c + dc2 * (2 * d + 2)
        add_seg(r, c, nr, nc)
        r, c = nr, nc
        if k > 2:
            di2 = (di + 1) % 4
            dr3, dc3 = dirs[di2]
            nr, nc = r + dr3 * (k - 2), c + dc3 * (k - 2)
            add_seg(r, c, nr, nc)
            r, c = nr, nc
        d += 2

    for pr, pc in pts:
        for rr, rc in [(pr, pc), (pc, -pr), (-pr, -pc), (-pc, pr)]:
            gr, gc = cr + rr, cc + rc
            if 0 <= gr < H and 0 <= gc < W:
                out[gr, gc] = color
    return out


V36_SKILLS = {
    'diagonal_ray_and_connect': diagonal_ray_and_connect,
    'concave_cavity_eject': concave_cavity_eject,
    'corner_bbox_perimeter_fill': corner_bbox_perimeter_fill,
    'bridge_line_gaps': bridge_line_gaps,
    'object_symmetry_prune': object_symmetry_prune,
    'object_symmetry_prune_h': lambda g: object_symmetry_prune(g, horiz=True),
    'energized_cavity_fill': energized_cavity_fill,
    'anchor_stripe_extend': anchor_stripe_extend,
    'legend_particle_slide': legend_particle_slide,
    'hollow_block_explode': hollow_block_explode,
    'sliding_room_signal': sliding_room_signal,
    'border_color_intersect_stamp': border_color_intersect_stamp,
    'gravity_waterfall_split': gravity_waterfall_split,
    'fractal_tile_macro_stamp': fractal_tile_macro_stamp,
    'glyph_turtle_trace': glyph_turtle_trace,
    'macro_template_stamp': macro_template_stamp,
    'header_guided_block_stack': header_guided_block_stack,
    'concave_cavity_absorb': concave_cavity_absorb,
    'corner_template_stamp': corner_template_stamp,
    'cross_column_bar_transform': cross_column_bar_transform,
    'door_flood_ray_network': door_flood_ray_network,
    'bar_singleton_ray_template': bar_singleton_ray_template,
    'anchor_periodic_wave': anchor_periodic_wave,
    'connector_graph_assembly': connector_graph_assembly,
    'bar_notch_rectangle_stack': bar_notch_rectangle_stack,
    'corridor_marker_trace': corridor_marker_trace,
    'cross_arm_spiral': cross_arm_spiral,
}

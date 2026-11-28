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

    legend = {}
    legend_coords = set()
    pair_cols = set()
    for (r, c) in small_cells:
        if (r, c + 1) in small_cells:
            legend[small_cells[(r, c)]] = small_cells[(r, c + 1)]
            legend_coords.add((r, c))
            legend_coords.add((r, c + 1))
            pair_cols.add(c)

    if pair_cols:
        for (r, c), col in list(small_cells.items()):
            if c in pair_cols and (r, c) not in legend_coords:
                if any((r + dr, c) in legend_coords for dr in (-1, 1)) and c + 1 < W and g[r, c + 1] == bg:
                    legend[col] = bg
                    legend_coords.add((r, c))

    if not legend:
        return g

    boxes = []
    protected = set()
    for k_col, f_col in legend.items():
        if f_col == 0 and bg != 0:
            continue
        pts = [(r, c) for r, c in zip(*np.where(g == k_col)) if (r, c) not in legend_coords]
        if len(pts) < 4:
            continue
        rs, cs = [p[0] for p in pts], [p[1] for p in pts]
        r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
        area = (r1 - r0 + 1) * (c1 - c0 + 1)
        boxes.append((area, r0, r1, c0, c1, k_col, f_col))
        if len(pts) < area:
            protected.update(pts)

    boxes.sort(key=lambda b: -b[0])
    for area, r0, r1, c0, c1, k_col, f_col in boxes:
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                if (r, c) not in protected:
                    out[r, c] = f_col
    return out


def bridge_line_gaps(g: np.ndarray) -> np.ndarray:
    """Resolve endpoint markers (2 -> adjacent line color, 4 -> erase & extend) and bridge 1-cell line gaps."""
    lat = perceive(g)
    bg = lat['bg']
    H, W = g.shape
    out = g.copy()

    for r in range(H):
        for c in range(W):
            if g[r, c] == 2:
                best_col = None
                best_dist = 999
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = r + dr, c + dc
                    dist = 1
                    while 0 <= nr < H and 0 <= nc < W:
                        v = int(g[nr, nc])
                        if v != bg and v != 2 and v != 4:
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
    for r in range(H):
        for c in range(W):
            if g[r, c] == 4:
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < H and 0 <= nc < W and out[nr, nc] != bg and out[nr, nc] != 4:
                        C = int(out[nr, nc])
                        er, ec = nr, nc
                        while 0 <= er < H and 0 <= ec < W:
                            if out[er, ec] == C:
                                pr1, pc1 = er + dc, ec + dr
                                pr2, pc2 = er - dc, ec - dr
                                has_perp = (0 <= pr1 < H and 0 <= pc1 < W and out[pr1, pc1] == C) or \
                                           (0 <= pr2 < H and 0 <= pc2 < W and out[pr2, pc2] == C)
                                if not has_perp:
                                    out[er, ec] = bg
                            er += dr
                            ec += dc
                        xr, xc = r, c
                        while 0 <= xr < H and 0 <= xc < W:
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
                    if base[r, c] != bg and ((l1 == 1 and c - 1 == 0) or (l2 == 1 and c + 1 == W - 1)):
                        pass
                    else:
                        cands.setdefault((r, c), []).append((l1 + l2, 0, col))

    for (r, c), lst in cands.items():
        lst.sort(key=lambda x: (-x[0], -x[1]))
        out[r, c] = lst[0][2]

    return out


def object_symmetry_prune(g: np.ndarray) -> np.ndarray:
    """Prune minimum stray pixels from each object so it becomes vertically-axisymmetric."""
    lat = perceive(g)
    bg = lat['bg']
    out = g.copy()
    for o in lat['objs8']:
        if o['area'] <= 2:
            continue
        pts = set(o['cells'])
        _, _, c0, c1 = o['bbox']
        best_keep = None
        best_cnt = -1
        for s_c in range(2 * c0, 2 * (c1 - 1) + 1):
            keep = {(r, c) for (r, c) in pts if (r, s_c - c) in pts}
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

    start = None
    fill_col = None
    for m in markers:
        mr, mc = m['cells'][0]
        if any(0 <= mr + dr < H and 0 <= mc + dc < W and g[mr + dr, mc + dc] != bg and (dr, dc) != (0, 0)
               for dr in (-1, 0, 1) for dc in (-1, 0, 1)):
            start = (mr, mc)
            fill_col = m['color']
            break
    if start is None:
        return g

    circuit = {start}
    q = collections.deque([start])
    while q:
        r, c = q.popleft()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and g[nr, nc] != bg and (nr, nc) not in circuit:
                    circuit.add((nr, nc))
                    q.append((nr, nc))

    for o in objs:
        if o['area'] < 4 or o['color'] == fill_col:
            continue
        if not any(cell in circuit for cell in o['cells']):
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
                    touches_wire = any(
                        (br + dr, bc + dc) in circuit and int(g[br + dr, bc + dc]) != int(g[br, bc])
                        for br, bc in boundary
                        for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                        if 0 <= br + dr < H and 0 <= bc + dc < W
                    )
                    if touches_wire:
                        for pr, pc in comp:
                            out[pr, pc] = fill_col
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

    anchor_col = anchor_objs[0]['color']
    seen = set()
    for o in anchor_objs:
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
        if len(pts_b) < len(pts_a) or (len(pts_b) == len(pts_a) and c_b > c_a):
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

    particles = [o for o in objs if o['area'] == 1 and o['color'] not in dirs]
    for p in particles:
        pr, pc = p['cells'][0]
        if any(r0 <= pr < r1 and c0 <= pc < c1 for r0, r1, c0, c1 in legend_bboxes):
            continue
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
            cr, cc = pr, pc
            while 0 <= cr + dr < H and 0 <= cc + dc < W and g[cr + dr, cc + dc] == bg:
                cr += dr
                cc += dc
            out[pr, pc] = bg
            out[cr, cc] = p['color']
    return out


V36_SKILLS = {
    'diagonal_ray_and_connect': diagonal_ray_and_connect,
    'concave_cavity_eject': concave_cavity_eject,
    'corner_bbox_perimeter_fill': corner_bbox_perimeter_fill,
    'bridge_line_gaps': bridge_line_gaps,
    'object_symmetry_prune': object_symmetry_prune,
    'energized_cavity_fill': energized_cavity_fill,
    'anchor_stripe_extend': anchor_stripe_extend,
    'legend_particle_slide': legend_particle_slide,
}

# Better UV - Blender 5.0+ Extension
# Copyright (c) 2026 Naho Studio. All rights reserved.

import math
import random
import threading
from collections import deque

import bpy
import bmesh
import numpy as np

from . import pack_native, uv_utils


class _PackSessionState:
    """Shared state between continuous modal Smart Pack and UI Apply/Cancel controls."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.running = False
        self.action = None  # None, "APPLY", "CANCEL"
        self.iteration = 0
        self.improvements = 0
        self.best_coverage = 0.0
        self.initial_coverage = 0.0
        self.island_count = 0
        self.capped_by_strip = False
        self.engine_label = ""


PACK_STATE = _PackSessionState()


_ROT_STEP_MAP = {
    "90": 4,
    "45": 8,
    "22.5": 16,
    "10": 36,
    "5": 72,
}


def _rot_step_to_count(step_str):
    return _ROT_STEP_MAP.get(str(step_str), 4)


def _resolve_native_packer(context, big_priority=False):
    """Return `(use_native, backend_const, engine_label)` according to installed binary & user preference."""
    if big_priority or not pack_native.is_native_available():
        return False, pack_native.BUV_BACKEND_AUTO, "Python"
    mode = "AUTO"
    try:
        from . import properties
        prefs = properties.get_addon_prefs(context)
        if prefs is not None:
            mode = str(getattr(prefs, "pack_engine", "AUTO"))
    except Exception:
        mode = "AUTO"
    if mode == "PYTHON":
        return False, pack_native.BUV_BACKEND_AUTO, "Python"
    if mode == "CPU":
        return True, pack_native.BUV_BACKEND_CPU, pack_native.get_engine_status_label("CPU")
    if mode == "GPU":
        return True, pack_native.BUV_BACKEND_VULKAN_GPU, pack_native.get_engine_status_label("GPU")
    return True, pack_native.BUV_BACKEND_AUTO, pack_native.get_engine_status_label("AUTO")


def _should_use_native_packer(context, big_priority=False):
    return _resolve_native_packer(context, big_priority=big_priority)[0]


def _rot_is_ortho_k(rot):
    """Return integer 0..3 if `rot` is an exact 90-deg multiple (int or float), else None."""
    if isinstance(rot, int):
        return rot & 3
    q = float(rot) / (math.pi * 0.5)
    rq = round(q)
    if abs(q - rq) <= 1e-6:
        return int(rq) & 3
    return None


def _rotated_group_frame(g, rot):
    """
    Return `(rw, rh, cr, sr, min_rx, min_ry, ortho_k)` for group `g` rotated by `rot`
    (integer `0..3` OR arbitrary float radians), matching the C++ engine's exact bbox re-anchoring.
    """
    ok = _rot_is_ortho_k(rot)
    iw, ih = g["w"], g["h"]
    if ok is not None:
        rw = ih if (ok & 1) else iw
        rh = iw if (ok & 1) else ih
        return rw, rh, 1.0, 0.0, 0.0, 0.0, ok
    ang = float(rot)
    cr, sr = math.cos(ang), math.sin(ang)
    polys = g.get("aligned_polys")
    if polys:
        min_rx = float("inf")
        min_ry = float("inf")
        max_rx = float("-inf")
        max_ry = float("-inf")
        for poly in polys:
            for lx, ly in poly:
                rx = lx * cr - ly * sr
                ry = lx * sr + ly * cr
                if rx < min_rx:
                    min_rx = rx
                if rx > max_rx:
                    max_rx = rx
                if ry < min_ry:
                    min_ry = ry
                if ry > max_ry:
                    max_ry = ry
        if math.isfinite(min_rx):
            return max(1e-6, max_rx - min_rx), max(1e-6, max_ry - min_ry), cr, sr, min_rx, min_ry, None
    corners = ((0.0, 0.0), (iw, 0.0), (iw, ih), (0.0, ih))
    rxs = [x * cr - y * sr for x, y in corners]
    rys = [x * sr + y * cr for x, y in corners]
    return max(1e-6, max(rxs) - min(rxs)), max(1e-6, max(rys) - min(rys)), cr, sr, min(rxs), min(rys), None


def _point_in_poly_2d(px, py, poly):
    """Exact even-odd ray casting for ANY simple polygon (convex OR concave ngon)."""
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-30) + xi):
            inside = not inside
        j = i
    return inside


def _seg_intersects_aabb(p0, p1, x0, y0, x1, y1):
    """Exact Liang-Barsky segment-vs-AABB intersection test."""
    ax, ay = p0
    bx, by = p1
    if max(ax, bx) < x0 or min(ax, bx) > x1 or max(ay, by) < y0 or min(ay, by) > y1:
        return False
    dx = bx - ax
    dy = by - ay
    t0 = 0.0
    t1 = 1.0
    for p, q in ((-dx, ax - x0), (dx, x1 - ax), (-dy, ay - y0), (dy, y1 - ay)):
        if abs(p) < 1e-15:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def _poly_aabb_intersects(poly, x0, y0, x1, y1):
    """
    100% EXACT intersection test between ANY simple polygon `poly` (including concave ngons!)
    and axis-aligned box [x0, x1] x [y0, y1].
    """
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    if max(xs) < x0 or min(xs) > x1 or max(ys) < y0 or min(ys) > y1:
        return False
    for px, py in poly:
        if x0 <= px <= x1 and y0 <= py <= y1:
            return True
    n = len(poly)
    for i in range(n):
        if _seg_intersects_aabb(poly[i], poly[(i + 1) % n], x0, y0, x1, y1):
            return True
    return _point_in_poly_2d(0.5 * (x0 + x1), 0.5 * (y0 + y1), poly)


def _segs_strict_intersect(a0, a1, b0, b1):
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    o1 = orient(a0, a1, b0)
    o2 = orient(a0, a1, b1)
    o3 = orient(b0, b1, a0)
    o4 = orient(b0, b1, a1)
    return (o1 * o2 < -1e-14) and (o3 * o4 < -1e-14)


def _polys_overlap_strict(poly_a, poly_b):
    """Exact 2D polygon-vs-polygon overlap test (handles both convex and concave ngons)."""
    na = len(poly_a)
    nb = len(poly_b)
    if na < 3 or nb < 3:
        return False
    for i in range(na):
        a0, a1 = poly_a[i], poly_a[(i + 1) % na]
        for j in range(nb):
            if _segs_strict_intersect(a0, a1, poly_b[j], poly_b[(j + 1) % nb]):
                return True
    cxa = sum(p[0] for p in poly_a) / na
    cya = sum(p[1] for p in poly_a) / na
    for px, py in poly_a:
        sx = cxa + (px - cxa) * 0.996
        sy = cya + (py - cya) * 0.996
        if _point_in_poly_2d(sx, sy, poly_b):
            return True
    cxb = sum(p[0] for p in poly_b) / nb
    cyb = sum(p[1] for p in poly_b) / nb
    for px, py in poly_b:
        sx = cxb + (px - cxb) * 0.996
        sy = cyb + (py - cyb) * 0.996
        if _point_in_poly_2d(sx, sy, poly_a):
            return True
    return False


def _detect_concave_pockets(aligned_polys, w, h, res=36, max_pockets=4, refine_walls=True):
    """
    NumPy-vectorized exact polygon-based multi-pocket empty-space finder (up to `max_pockets`):
      1. Fast area screen skips >= 85% filled convex/rectangular islands immediately.
      2. Rasterizes triangles/quads (and general concave ngons) onto a `(res, res)` NumPy grid
         with conservative half-cell padding (8x+ faster than Python cell loops!).
      3. Extracts largest disjoint unoccupied rectangles and verifies every final pocket with
         exact `_poly_aabb_intersects` for a 100% mathematical zero-overlap guarantee.
    Returns list of (kx0, ky0, kx1, ky1, touch_l, touch_b, touch_r, touch_t) in local [0,w]x[0,h].
    """
    if w < 1e-6 or h < 1e-6 or not aligned_polys:
        return []

    poly_a = 0.0
    tris_list = []
    poly_bbs = []
    all_tri_quad = True
    for pts in aligned_polys:
        n = len(pts)
        if n < 3:
            continue
        a2 = 0.0
        min_x = max_x = pts[0][0]
        min_y = max_y = pts[0][1]
        for i in range(n):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % n]
            a2 += x0 * y1 - x1 * y0
            if x0 < min_x:
                min_x = x0
            elif x0 > max_x:
                max_x = x0
            if y0 < min_y:
                min_y = y0
            elif y0 > max_y:
                max_y = y0
        poly_a += 0.5 * abs(a2)
        poly_bbs.append((pts, min_x, min_y, max_x, max_y))
        if n <= 4:
            p0 = pts[0]
            for i in range(1, n - 1):
                tris_list.append((p0[0], p0[1], pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]))
        else:
            all_tri_quad = False

    if poly_a >= 0.85 * w * h or not poly_bbs:
        return []

    n_polys = len(poly_bbs)
    if n_polys > 2500 and res > 28:
        res = 28
    cw = w / res
    ch = h / res
    occ = np.zeros((res, res), dtype=bool)

    gx = (np.arange(res, dtype=np.float64) + 0.5) * cw
    gy = (np.arange(res, dtype=np.float64) + 0.5) * ch
    pad_x = 0.52 * cw
    pad_y = 0.52 * ch

    if all_tri_quad and tris_list:
        t_arr = np.asarray(tris_list, dtype=np.float64)
        ax, ay = t_arr[:, 0], t_arr[:, 1]
        bx, by = t_arr[:, 2], t_arr[:, 3]
        cx, cy = t_arr[:, 4], t_arr[:, 5]
        cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        flip = cross < 0.0
        if np.any(flip):
            bx_t = bx.copy()
            by_t = by.copy()
            bx[flip], by[flip] = cx[flip], cy[flip]
            cx[flip], cy[flip] = bx_t[flip], by_t[flip]

        e0x, e0y = bx - ax, by - ay
        e1x, e1y = cx - bx, cy - by
        e2x, e2y = ax - cx, ay - cy
        m0 = np.abs(e0y) * pad_x + np.abs(e0x) * pad_y
        m1 = np.abs(e1y) * pad_x + np.abs(e1x) * pad_y
        m2 = np.abs(e2y) * pad_x + np.abs(e2x) * pad_y

        tbx0 = np.minimum(np.minimum(ax, bx), cx)
        tbx1 = np.maximum(np.maximum(ax, bx), cx)
        tby0 = np.minimum(np.minimum(ay, by), cy)
        tby1 = np.maximum(np.maximum(ay, by), cy)

        c0s = np.clip(np.floor(tbx0 / cw).astype(np.int32), 0, res - 1)
        c1s = np.clip(np.floor(tbx1 / cw).astype(np.int32), 0, res - 1)
        r0s = np.clip(np.floor(tby0 / ch).astype(np.int32), 0, res - 1)
        r1s = np.clip(np.floor(tby1 / ch).astype(np.int32), 0, res - 1)

        small = ((c1s - c0s) <= 1) & ((r1s - r0s) <= 1)
        for ti in np.flatnonzero(small):
            occ[r0s[ti]:r1s[ti] + 1, c0s[ti]:c1s[ti] + 1] = True

        for ti in np.flatnonzero(~small):
            r0, r1, c0, c1 = int(r0s[ti]), int(r1s[ti]), int(c0s[ti]), int(c1s[ti])
            xs = gx[c0:c1 + 1][None, :]
            ys = gy[r0:r1 + 1][:, None]
            s0 = (xs - ax[ti]) * e0y[ti] - (ys - ay[ti]) * e0x[ti] <= m0[ti]
            s1 = (xs - bx[ti]) * e1y[ti] - (ys - by[ti]) * e1x[ti] <= m1[ti]
            s2 = (xs - cx[ti]) * e2y[ti] - (ys - cy[ti]) * e2x[ti] <= m2[ti]
            occ[r0:r1 + 1, c0:c1 + 1] |= (s0 & s1 & s2)
    else:
        grid_x, grid_y = np.meshgrid(gx, gy)
        for poly, bx0, by0, bx1, by1 in poly_bbs:
            c0 = max(0, int(math.floor(bx0 / cw)))
            c1 = min(res - 1, int(math.floor(bx1 / cw)))
            r0 = max(0, int(math.floor(by0 / ch)))
            r1 = min(res - 1, int(math.floor(by1 / ch)))
            if (c1 - c0) <= 1 and (r1 - r0) <= 1:
                occ[r0:r1 + 1, c0:c1 + 1] = True
                continue
            sub_x = grid_x[r0:r1 + 1, c0:c1 + 1]
            sub_y = grid_y[r0:r1 + 1, c0:c1 + 1]
            inside = np.zeros(sub_x.shape, dtype=bool)
            near_edge = np.zeros(sub_x.shape, dtype=bool)
            p_arr = np.asarray(poly, dtype=np.float64)
            p_nxt = np.roll(p_arr, -1, axis=0)
            for k in range(len(poly)):
                x0, y0 = p_arr[k, 0], p_arr[k, 1]
                x1, y1 = p_nxt[k, 0], p_nxt[k, 1]
                cond_y = (y0 > sub_y) != (y1 > sub_y)
                if np.any(cond_y):
                    x_int = x0 + (sub_y - y0) * ((x1 - x0) / ((y1 - y0) + 1e-30))
                    inside ^= (cond_y & (sub_x < x_int))
                dx, dy = x1 - x0, y1 - y0
                l2 = dx * dx + dy * dy
                if l2 > 1e-16:
                    t = np.clip(((sub_x - x0) * dx + (sub_y - y0) * dy) / l2, 0.0, 1.0)
                    near_edge |= (np.abs(sub_x - (x0 + t * dx)) <= pad_x) & (np.abs(sub_y - (y0 + t * dy)) <= pad_y)
            occ[r0:r1 + 1, c0:c1 + 1] |= (inside | near_edge)

    def _box_hits_any(x0, y0, x1, y1):
        for poly, bx0, by0, bx1, by1 in poly_bbs:
            if bx1 < x0 or bx0 > x1 or by1 < y0 or by0 > y1:
                continue
            if _poly_aabb_intersects(poly, x0, y0, x1, y1):
                return True
        return False

    pockets = []
    min_cells = max(6, int(res * res * 0.04))
    eps = 1e-6 * max(w, h)
    do_refine = refine_walls and (n_polys <= 220)

    for _ in range(max_pockets):
        heights = [0] * res
        best_cells = 0
        best_rect = None
        for r in range(res):
            row = occ[r]
            for c in range(res):
                heights[c] = 0 if row[c] else heights[c] + 1
            stack = []
            for c in range(res + 1):
                cur_h = heights[c] if c < res else 0
                start = c
                while stack and stack[-1][1] > cur_h:
                    idx, hh = stack.pop()
                    area_c = hh * (c - idx)
                    if area_c > best_cells:
                        best_cells = area_c
                        best_rect = (idx, r - hh + 1, c, r + 1)
                    start = idx
                stack.append((start, cur_h))

        if best_rect is None or best_cells < min_cells:
            break

        c0, r0, c1, r1 = best_rect
        kx0 = c0 * cw
        ky0 = r0 * ch
        kx1 = c1 * cw
        ky1 = r1 * ch
        occ[r0:r1, c0:c1] = True

        if _box_hits_any(kx0 + eps, ky0 + eps, kx1 - eps, ky1 - eps):
            continue

        if do_refine:
            if c0 > 0:
                lo, hi = max(0.0, kx0 - cw), kx0
                for _ in range(8):
                    mid = 0.5 * (lo + hi)
                    if not _box_hits_any(mid + eps, ky0 + eps, kx1 - eps, ky1 - eps):
                        hi = mid
                    else:
                        lo = mid
                kx0 = hi
            if c1 < res:
                lo, hi = kx1, min(w, kx1 + cw)
                for _ in range(8):
                    mid = 0.5 * (lo + hi)
                    if not _box_hits_any(kx0 + eps, ky0 + eps, mid - eps, ky1 - eps):
                        lo = mid
                    else:
                        hi = mid
                kx1 = lo
            if r0 > 0:
                lo, hi = max(0.0, ky0 - ch), ky0
                for _ in range(8):
                    mid = 0.5 * (lo + hi)
                    if not _box_hits_any(kx0 + eps, mid + eps, kx1 - eps, ky1 - eps):
                        hi = mid
                    else:
                        lo = mid
                ky0 = hi
            if r1 < res:
                lo, hi = ky1, min(h, ky1 + ch)
                for _ in range(8):
                    mid = 0.5 * (lo + hi)
                    if not _box_hits_any(kx0 + eps, ky0 + eps, kx1 - eps, mid - eps):
                        lo = mid
                    else:
                        hi = mid
                ky1 = lo

            if any(not (kx1 <= ox0 or kx0 >= ox1 or ky1 <= oy0 or ky0 >= oy1) for ox0, oy0, ox1, oy1, *_ in pockets):
                kx0, ky0, kx1, ky1 = c0 * cw, r0 * ch, c1 * cw, r1 * ch

            if _box_hits_any(kx0 + eps, ky0 + eps, kx1 - eps, ky1 - eps):
                continue

        pockets.append((kx0, ky0, kx1, ky1, c0 == 0, r0 == 0, c1 == res, r1 == res))

    return pockets


def _has_inter_island_overlap(groups, placements, margin):
    """
    NumPy-accelerated exact 2D overlap verifier!
      - Broadphase uses vectorized NumPy AABB sweep-and-prune (`O(N log N)`) so 1000+ islands
        verify in < 1 ms instead of an O(N^2) Python loop.
      - Narrowphase checks exact polygon-vs-polygon intersection strictly on overlapping AABB pairs.
    Returns True if ANY inter-island overlap exists; False guarantees 0 overlaps!
    """
    n = len(groups)
    if n < 2:
        return False
    half_m = margin * 0.5

    bbs_arr = np.empty((n, 4), dtype=np.float64)
    frames = []
    for idx in range(n):
        px, py, rot, eff_scale = placements[idx]
        g = groups[idx]
        fr = _rotated_group_frame(g, rot)
        frames.append(fr)
        rw = fr[0] * eff_scale
        rh = fr[1] * eff_scale
        u0 = px + half_m
        v0 = py + half_m
        bbs_arr[idx, 0] = u0
        bbs_arr[idx, 1] = v0
        bbs_arr[idx, 2] = u0 + rw
        bbs_arr[idx, 3] = v0 + rh

    # Vectorized broadphase: broadcast for N <= 400, sorted X sweep-and-prune for N > 400!
    cand_pairs = []
    if n <= 400:
        x0 = bbs_arr[:, 0]
        y0 = bbs_arr[:, 1]
        x1 = bbs_arr[:, 2]
        y1 = bbs_arr[:, 3]
        ov = (
            (x1[:, None] > x0[None, :] + 1e-7)
            & (x1[None, :] > x0[:, None] + 1e-7)
            & (y1[:, None] > y0[None, :] + 1e-7)
            & (y1[None, :] > y0[:, None] + 1e-7)
        )
        ii, jj = np.nonzero(np.triu(ov, k=1))
        if ii.size == 0:
            return False
        cand_pairs = list(zip(ii.tolist(), jj.tolist()))
    else:
        order = np.argsort(bbs_arr[:, 0])
        sx0 = bbs_arr[order, 0]
        sy0 = bbs_arr[order, 1]
        sx1 = bbs_arr[order, 2]
        sy1 = bbs_arr[order, 3]
        ends = np.searchsorted(sx0, sx1 - 1e-7, side="right")
        for a_pos in range(n - 1):
            hi_pos = int(ends[a_pos])
            if hi_pos <= a_pos + 1:
                continue
            ay0 = sy0[a_pos]
            ay1 = sy1[a_pos]
            y_hit = (ay1 > sy0[a_pos + 1:hi_pos] + 1e-7) & (sy1[a_pos + 1:hi_pos] > ay0 + 1e-7)
            if np.any(y_hit):
                ia = int(order[a_pos])
                for off in np.flatnonzero(y_hit):
                    ib = int(order[a_pos + 1 + int(off)])
                    cand_pairs.append((ia, ib) if ia < ib else (ib, ia))
        if not cand_pairs:
            return False

    poly_cache = {}

    def get_world_polys(idx):
        if idx in poly_cache:
            return poly_cache[idx]
        px, py, rot, eff_scale = placements[idx]
        g = groups[idx]
        iw, ih = g["w"], g["h"]
        _, _, cr, sr, min_rx, min_ry, ok = frames[idx]
        out = []
        for poly in g["aligned_polys"]:
            wpoly = []
            for lx, ly in poly:
                if ok is not None:
                    if ok == 0:
                        rx, ry = lx, ly
                    elif ok == 1:
                        rx, ry = ih - ly, lx
                    elif ok == 2:
                        rx, ry = iw - lx, ih - ly
                    else:
                        rx, ry = ly, iw - lx
                else:
                    rx = (lx * cr - ly * sr) - min_rx
                    ry = (lx * sr + ly * cr) - min_ry
                wpoly.append((px + rx * eff_scale + half_m, py + ry * eff_scale + half_m))
            xs = [p[0] for p in wpoly]
            ys = [p[1] for p in wpoly]
            out.append((wpoly, min(xs), min(ys), max(xs), max(ys)))
        poly_cache[idx] = out
        return out

    for i, j in cand_pairs:
        ia0 = float(max(bbs_arr[i, 0], bbs_arr[j, 0]))
        ia1 = float(min(bbs_arr[i, 2], bbs_arr[j, 2]))
        ib0 = float(max(bbs_arr[i, 1], bbs_arr[j, 1]))
        ib1 = float(min(bbs_arr[i, 3], bbs_arr[j, 3]))
        if ia1 <= ia0 + 1e-7 or ib1 <= ib0 + 1e-7:
            continue
        pa_list = [
            it for it in get_world_polys(i)
            if it[3] > ia0 + 1e-7 and it[1] < ia1 - 1e-7 and it[4] > ib0 + 1e-7 and it[2] < ib1 - 1e-7
        ]
        if not pa_list:
            continue
        pb_list = [
            it for it in get_world_polys(j)
            if it[3] > ia0 + 1e-7 and it[1] < ia1 - 1e-7 and it[4] > ib0 + 1e-7 and it[2] < ib1 - 1e-7
        ]
        if not pb_list:
            continue
        if len(pa_list) * len(pb_list) <= 256:
            for pa, ax0, ay0, ax1, ay1 in pa_list:
                for pb, bx0, by0, bx1, by1 in pb_list:
                    if ax1 <= bx0 + 1e-7 or bx1 <= ax0 + 1e-7 or ay1 <= by0 + 1e-7 or by1 <= ay0 + 1e-7:
                        continue
                    if _polys_overlap_strict(pa, pb):
                        return True
        else:
            cw = max(ia1 - ia0, 1e-6) / 16.0
            ch = max(ib1 - ib0, 1e-6) / 16.0
            grid_b = {}
            for bi, (_, bx0, by0, bx1, by1) in enumerate(pb_list):
                c0 = max(0, min(15, int((bx0 - ia0) / cw)))
                c1 = max(0, min(15, int((bx1 - ia0) / cw)))
                r0 = max(0, min(15, int((by0 - ib0) / ch)))
                r1 = max(0, min(15, int((by1 - ib0) / ch)))
                for r in range(r0, r1 + 1):
                    for c in range(c0, c1 + 1):
                        grid_b.setdefault((r, c), []).append(bi)
            for pa, ax0, ay0, ax1, ay1 in pa_list:
                c0 = max(0, min(15, int((ax0 - ia0) / cw)))
                c1 = max(0, min(15, int((ax1 - ia0) / cw)))
                r0 = max(0, min(15, int((ay0 - ib0) / ch)))
                r1 = max(0, min(15, int((ay1 - ib0) / ch)))
                seen_b = set()
                for r in range(r0, r1 + 1):
                    for c in range(c0, c1 + 1):
                        for bi in grid_b.get((r, c), ()):
                            if bi in seen_b:
                                continue
                            seen_b.add(bi)
                            pb, bx0, by0, bx1, by1 = pb_list[bi]
                            if ax1 <= bx0 + 1e-7 or bx1 <= ax0 + 1e-7 or ay1 <= by0 + 1e-7 or by1 <= ay0 + 1e-7:
                                continue
                            if _polys_overlap_strict(pa, pb):
                                return True
    return False


def _pocket_to_free_rect(px, py, iw, ih, eff_scale, margin, rot_k, pocket):
    """
    Convert a verified local empty pocket into a 100% margin-safe MaxRects free rect
    for any 90-deg CCW rotation rot_k in {0, 1, 2, 3} (0°, 90°, 180°, 270°).
    """
    kx0, ky0, kx1, ky1, tl, tb, tr, tt = pocket
    if rot_k == 0:
        ax0 = px + kx0 * eff_scale + (0.0 if tl else margin)
        ay0 = py + ky0 * eff_scale + (0.0 if tb else margin)
        ax1 = px + kx1 * eff_scale + (margin if tr else 0.0)
        ay1 = py + ky1 * eff_scale + (margin if tt else 0.0)
    elif rot_k == 1:  # 90° CCW: (x, y) -> (ih - y, x)
        ax0 = px + (ih - ky1) * eff_scale + (0.0 if tt else margin)
        ax1 = px + (ih - ky0) * eff_scale + (margin if tb else 0.0)
        ay0 = py + kx0 * eff_scale + (0.0 if tl else margin)
        ay1 = py + kx1 * eff_scale + (margin if tr else 0.0)
    elif rot_k == 2:  # 180°: (x, y) -> (iw - x, ih - y)
        ax0 = px + (iw - kx1) * eff_scale + (0.0 if tr else margin)
        ax1 = px + (iw - kx0) * eff_scale + (margin if tl else 0.0)
        ay0 = py + (ih - ky1) * eff_scale + (0.0 if tt else margin)
        ay1 = py + (ih - ky0) * eff_scale + (margin if tb else 0.0)
    else:  # 270° CCW: (x, y) -> (y, iw - x)
        ax0 = px + ky0 * eff_scale + (0.0 if tb else margin)
        ax1 = px + ky1 * eff_scale + (margin if tt else 0.0)
        ay0 = py + (iw - kx1) * eff_scale + (0.0 if tr else margin)
        ay1 = py + (iw - kx0) * eff_scale + (margin if tl else 0.0)
    return ax0, ay0, ax1 - ax0, ay1 - ay0


def _compute_shell_world_areas(bm, matrix_world):
    """Map every visible face index in `bm` to the total 3D world surface area of its connected shell."""
    visible = [f for f in bm.faces if not f.hide]
    vis_set = set(visible)
    visited = set()
    face_shell_area = {}

    for f in visible:
        if f in visited:
            continue
        comp = []
        q = deque([f])
        visited.add(f)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for e in cur.edges:
                for nb in e.link_faces:
                    if nb in vis_set and nb not in visited:
                        visited.add(nb)
                        q.append(nb)
        s_area = sum(uv_utils.face_world_area(cf, matrix_world) for cf in comp)
        for cf in comp:
            face_shell_area[cf.index] = max(s_area, 1e-10)
    return face_shell_area


def _rects_xywh_to_np6(rects):
    """Convert list of (x, y, w, h) tuples into a NumPy (M, 6) array [x0, y0, x1, y1, w, h]."""
    if not rects:
        return np.empty((0, 6), dtype=np.float64)
    arr = np.empty((len(rects), 6), dtype=np.float64)
    for i, (x, y, w, h) in enumerate(rects):
        arr[i, 0] = x
        arr[i, 1] = y
        arr[i, 2] = x + w
        arr[i, 3] = y + h
        arr[i, 4] = w
        arr[i, 5] = h
    return arr


def _prune_free_rects_np6(kept, children, eps=1e-9, limit=180):
    """
    Vectorized NumPy containment pruning exploiting MaxRects maximality:
      - `kept`: (K, 6) mutually non-contained rects [x0, y0, x1, y1, w, h]
      - `children`: (C, 6) newly split / pocket rects
    Only compares children against kept and children against children in SIMD C!
    """
    if children.shape[0] == 0:
        res = kept
    else:
        if kept.shape[0] > 0:
            c_in_k = (
                (children[:, None, 0] >= kept[None, :, 0] - eps)
                & (children[:, None, 1] >= kept[None, :, 1] - eps)
                & (children[:, None, 2] <= kept[None, :, 2] + eps)
                & (children[:, None, 3] <= kept[None, :, 3] + eps)
            )
            children = children[~np.any(c_in_k, axis=1)]

        if children.shape[0] > 1:
            areas = children[:, 4] * children[:, 5]
            children = children[np.argsort(-areas)]
            c_in_c = np.tril(
                (children[:, None, 0] >= children[None, :, 0] - eps)
                & (children[:, None, 1] >= children[None, :, 1] - eps)
                & (children[:, None, 2] <= children[None, :, 2] + eps)
                & (children[:, None, 3] <= children[None, :, 3] + eps),
                k=-1,
            )
            children = children[~np.any(c_in_c, axis=1)]

        if kept.shape[0] == 0:
            res = children
        elif children.shape[0] == 0:
            res = kept
        else:
            res = np.concatenate((kept, children), axis=0)

    if res.shape[0] > limit:
        areas = res[:, 4] * res[:, 5]
        res = res[np.argpartition(-areas, limit)[:limit]]
    return res


def _subtract_and_prune_np6(fr, px, py, px1, py1, extra_xywh=None, eps=1e-9, limit=180):
    """Vectorized MaxRects rectangle subtraction + optional pocket injection + containment pruning."""
    inter = (px < fr[:, 2] - eps) & (px1 > fr[:, 0] + eps) & (py < fr[:, 3] - eps) & (py1 > fr[:, 1] + eps)
    if (not np.any(inter)) and (not extra_xywh):
        return fr

    kept = fr[~inter]
    hit = fr[inter]
    parts = []
    if hit.shape[0] > 0:
        m = px > hit[:, 0] + eps
        if np.any(m):
            h = hit[m].copy()
            h[:, 2] = px
            h[:, 4] = px - h[:, 0]
            parts.append(h)
        m = px1 < hit[:, 2] - eps
        if np.any(m):
            h = hit[m].copy()
            h[:, 0] = px1
            h[:, 4] = h[:, 2] - px1
            parts.append(h)
        m = py > hit[:, 1] + eps
        if np.any(m):
            h = hit[m].copy()
            h[:, 3] = py
            h[:, 5] = py - h[:, 1]
            parts.append(h)
        m = py1 < hit[:, 3] - eps
        if np.any(m):
            h = hit[m].copy()
            h[:, 1] = py1
            h[:, 5] = h[:, 3] - py1
            parts.append(h)
    if extra_xywh:
        parts.append(_rects_xywh_to_np6(extra_xywh))

    children = np.concatenate(parts, axis=0) if parts else np.empty((0, 6), dtype=np.float64)
    return _prune_free_rects_np6(kept, children, eps=eps, limit=limit)


def _skyline_try_pack(
    items,
    order,
    base_s,
    alpha,
    margin,
    lock_rotation=False,
    num_tiles=1,
    tile_offset_u=0.0,
    orient_overrides=None,
):
    """
    Ultra-fast O(N * S) continuous Skyline Bottom-Left packer (where skyline segments S ~ 20..50).
    Packs 500-2000+ islands in milliseconds with 100% zero overlaps and high coverage!
    """
    n = len(items)
    n_tiles = max(1, int(num_tiles))
    skylines = [[(0.0, 0.0, 1.0)] for _ in range(n_tiles)]
    placements = [None] * n
    eps = 1e-9
    max_usable = max(1e-4, 1.0 - margin)

    for idx in order:
        iw, ih, _, wt = items[idx]
        eff_scale = base_s * ((1.0 - alpha) + alpha * wt)
        if (iw if iw > ih else ih) * eff_scale > max_usable + eps:
            return None
        sw = iw * eff_scale + margin
        sh = ih * eff_scale + margin
        if sw > 1.0 + eps and sh > 1.0 + eps:
            return None

        if lock_rotation:
            cands = ((sw, sh, 0),)
        elif orient_overrides is not None and idx in orient_overrides:
            rk = orient_overrides[idx] % 4
            cands = ((sw, sh, rk),) if rk in (0, 2) else ((sh, sw, rk),)
        elif abs(sw - sh) < 1e-7:
            cands = ((sw, sh, 0),)
        else:
            cands = ((sw, sh, 0), (sh, sw, 1))

        best_y = 1e18
        best_w = 1e18
        best_choice = None

        for t_idx in range(n_tiles):
            sky = skylines[t_idx]
            m_sky = len(sky)
            t_pen = t_idx * 1e-4
            for rw, rh, rot_k in cands:
                if rw > 1.0 + eps or rh > 1.0 + eps:
                    continue
                for i in range(m_sky):
                    sx, sy, sw_i = sky[i]
                    if sx + rw > 1.0 + eps:
                        break
                    max_y = sy
                    w_left = rw - sw_i
                    j = i + 1
                    while w_left > eps and j < m_sky:
                        if sky[j][1] > max_y:
                            max_y = sky[j][1]
                        w_left -= sky[j][2]
                        j += 1
                    top_y = max_y + rh
                    if top_y <= 1.0 + eps:
                        sc_y = top_y + t_pen
                        if sc_y < best_y - 1e-12 or (abs(sc_y - best_y) <= 1e-12 and sw_i < best_w):
                            best_y = sc_y
                            best_w = sw_i
                            best_choice = (t_idx, i, sx, max_y, rw, rh, rot_k)

        if best_choice is None:
            return None

        t_idx, i, px, py, rw, rh, rot_k = best_choice
        placements[idx] = (px + float(t_idx) + float(tile_offset_u), py, rot_k, eff_scale)

        sky = skylines[t_idx]
        px1 = px + rw
        new_sky = sky[:i]
        new_sky.append((px, py + rh, rw))
        j = i
        m_sky = len(sky)
        while j < m_sky:
            sx, sy, sw_j = sky[j]
            sx1 = sx + sw_j
            if sx1 > px1 + eps:
                if sx < px1 - eps:
                    new_sky.append((px1, sy, sx1 - px1))
                else:
                    new_sky.append((sx, sy, sw_j))
                j += 1
                break
            j += 1
        if j < m_sky:
            new_sky.extend(sky[j:])

        merged = [new_sky[0]]
        for seg in new_sky[1:]:
            prev = merged[-1]
            if abs(prev[1] - seg[1]) <= 1e-9:
                merged[-1] = (prev[0], prev[1], prev[2] + seg[2])
            else:
                merged.append(seg)
        skylines[t_idx] = merged

    return placements


def _maxrects_try_pack(
    items,
    order,
    base_s,
    alpha,
    margin,
    heuristic=0,
    orient_bias=0,
    orient_overrides=None,
    lock_rotation=False,
    num_tiles=1,
    initial_free_rects=None,
    tile_offset_u=0.0,
):
    """
    NumPy-vectorized continuous floating-point MaxRects packer into 1 or multiple UDIM tiles [0, 1]^2
    (or into custom `initial_free_rects` for Pack to Free Space) with exact UV `margin`:
      - Strictly Horizontal/Vertical (0°, 90°, 180°, 270° — NEVER oblique!).
      - 100% ZERO OVERLAPS guaranteed across all tiles (regular AABBs + verified concave pockets!).
      - Vectorized NumPy candidate scoring, rectangle splitting, and containment pruning (~30x faster!).
    """
    n = len(items)
    if initial_free_rects is not None:
        if isinstance(initial_free_rects, np.ndarray):
            tile_frees = [initial_free_rects.copy()]
        else:
            tile_frees = [_rects_xywh_to_np6(initial_free_rects)]
        n_tiles = 1
    else:
        n_tiles = max(1, int(num_tiles))
        tile_frees = [np.array([[0.0, 0.0, 1.0, 1.0, 1.0, 1.0]], dtype=np.float64) for _ in range(n_tiles)]

    fr_limit = 180 if n <= 200 else (84 if n <= 500 else 56)
    h_eff = heuristic if (heuristic != 4 or n <= 140) else 0
    tile_placed = ([[] for _ in range(n_tiles)] if h_eff == 4 else None)
    placements = [None] * n
    eps = 1e-9
    max_usable = max(1e-4, 1.0 - margin)

    for idx in order:
        iw, ih, pockets, wt = items[idx]
        rel = (1.0 - alpha) + alpha * wt
        eff_scale = base_s * rel
        longest = iw if iw > ih else ih
        if longest * eff_scale > max_usable + eps:
            return None

        sw = iw * eff_scale + margin
        sh = ih * eff_scale + margin
        if sw > 1.0 + eps and sh > 1.0 + eps:
            return None

        if lock_rotation:
            cands = ((sw, sh, 0),)
        elif orient_overrides is not None and idx in orient_overrides:
            rk = orient_overrides[idx] % 4
            cands = ((sw, sh, rk),) if rk in (0, 2) else ((sh, sw, rk),)
        elif abs(sw - sh) < 1e-7:
            cands = ((sw, sh, 0), (sw, sh, 2)) if pockets else ((sw, sh, 0),)
        else:
            cands = ((sw, sh, 0), (sh, sw, 1))

        best_key = 1e18
        best_choice = None

        for t_idx in range(n_tiles):
            fr = tile_frees[t_idx]
            if fr.shape[0] == 0:
                continue
            fw = fr[:, 4]
            fh = fr[:, 5]
            tile_pen = t_idx * 1e-4
            placed_rects = tile_placed[t_idx] if tile_placed is not None else None

            for rw, rh, rot_k in cands:
                if rw > 1.0 + eps or rh > 1.0 + eps:
                    continue
                f_idx = np.flatnonzero((fw >= rw - eps) & (fh >= rh - eps))
                if f_idx.size == 0:
                    continue
                rx = fw[f_idx] - rw
                ry = fh[f_idx] - rh
                ob_pen = tile_pen + (0.003 if ((orient_bias == 1 and rw < rh) or (orient_bias == 2 and rw > rh)) else 0.0)

                if h_eff == 0:  # Best Short Side Fit
                    keys = np.minimum(rx, ry) + ob_pen + 1e-5 * np.maximum(rx, ry)
                elif h_eff == 1:  # Best Area Fit
                    keys = (fw[f_idx] * fh[f_idx] - rw * rh) + ob_pen + 1e-5 * np.minimum(rx, ry)
                elif h_eff == 2:  # Best Long Side Fit
                    keys = np.maximum(rx, ry) + ob_pen + 1e-5 * np.minimum(rx, ry)
                elif h_eff == 3:  # Bottom-Left
                    keys = (fr[f_idx, 1] + rh) + ob_pen + 1e-5 * fr[f_idx, 0]
                else:  # Contact-Point (N <= 140)
                    fxs = fr[f_idx, 0]
                    fys = fr[f_idx, 1]
                    fx1s = fxs + rw
                    fy1s = fys + rh
                    contacts = np.where((fxs <= eps) | (np.abs(fx1s - 1.0) <= eps), rh, 0.0) + np.where(
                        (fys <= eps) | (np.abs(fy1s - 1.0) <= eps), rw, 0.0
                    )
                    if placed_rects:
                        pr = np.asarray(placed_rects, dtype=np.float64)
                        mx = (np.abs(pr[None, :, 0] - fx1s[:, None]) <= 1e-5) | (np.abs(pr[None, :, 2] - fxs[:, None]) <= 1e-5)
                        if np.any(mx):
                            ovy = np.maximum(0.0, np.minimum(fy1s[:, None], pr[None, :, 3]) - np.maximum(fys[:, None], pr[None, :, 1]))
                            contacts += np.sum(np.where(mx, ovy, 0.0), axis=1)
                        my = (np.abs(pr[None, :, 1] - fy1s[:, None]) <= 1e-5) | (np.abs(pr[None, :, 3] - fys[:, None]) <= 1e-5)
                        if np.any(my):
                            ovx = np.maximum(0.0, np.minimum(fx1s[:, None], pr[None, :, 2]) - np.maximum(fxs[:, None], pr[None, :, 0]))
                            contacts += np.sum(np.where(my, ovx, 0.0), axis=1)
                    keys = (-contacts) + ob_pen + 1e-5 * (fys + fxs)

                k_loc = int(np.argmin(keys))
                ck = float(keys[k_loc])
                if ck < best_key:
                    best_key = ck
                    fi = int(f_idx[k_loc])
                    best_choice = (t_idx, float(fr[fi, 0]), float(fr[fi, 1]), rw, rh, rot_k)

        if best_choice is None:
            return None

        t_idx, px, py, rw, rh, rot_k = best_choice
        if (not lock_rotation) and pockets and (orient_overrides is None or idx not in orient_overrides):
            p0 = pockets[0]
            cx_p = 0.5 * (p0[0] + p0[2]) / max(iw, 1e-7)
            cy_p = 0.5 * (p0[1] + p0[3]) / max(ih, 1e-7)
            if rot_k == 0 and (px < 0.25 and cx_p < 0.45 or py < 0.25 and cy_p < 0.45):
                rot_k = 2
            elif rot_k == 1 and (px < 0.25 and cy_p > 0.55 or py < 0.25 and cx_p < 0.45):
                rot_k = 3

        placements[idx] = (px + float(t_idx) + float(tile_offset_u), py, rot_k, eff_scale)
        px1, py1 = px + rw, py + rh
        if tile_placed is not None:
            tile_placed[t_idx].append((px, py, px1, py1))

        extra_pockets = None
        if pockets:
            extra_pockets = []
            for pkt in pockets:
                ax0, ay0, kw, kh = _pocket_to_free_rect(px, py, iw, ih, eff_scale, margin, rot_k, pkt)
                ax1 = min(px1, ax0 + kw)
                ay1 = min(py1, ay0 + kh)
                ax0 = max(px, ax0)
                ay0 = max(py, ay0)
                kw = ax1 - ax0
                kh = ay1 - ay0
                if kw > margin + 1e-4 and kh > margin + 1e-4:
                    extra_pockets.append((ax0, ay0, kw, kh))

        tile_frees[t_idx] = _subtract_and_prune_np6(
            tile_frees[t_idx], px, py, px1, py1, extra_xywh=extra_pockets, eps=eps, limit=fr_limit
        )

    return placements


def _flush_expand_placements(items, placements, margin, max_eff_scale=None, num_tiles=1, tile_offset_u=0.0):
    """
    Uniformly scale & translate packed islands inside their respective UDIM tile(s)
    so EVERY island sits strictly inside [tile_u + margin/2, tile_u + 1 - margin/2] x [margin/2, 1 - margin/2]
    with 100% identical proportional scaling across all tiles and ZERO overlaps!
    """
    half_m = margin * 0.5
    usable = max(1e-4, 1.0 - margin)
    cur_max_s = max((pl[3] for pl in placements), default=0.0)

    tile_bounds = {}
    pl_tiles = []
    for idx, (px, py, rot_k, eff_scale) in enumerate(placements):
        if num_tiles > 1:
            t_col = int(math.floor(px - tile_offset_u + 1e-6))
            t_col = max(0, min(num_tiles - 1, t_col))
        else:
            t_col = 0
        base_u = float(t_col) + float(tile_offset_u)
        pl_tiles.append(base_u)
        iw, ih, _, _ = items[idx]
        rw = (ih if (rot_k & 1) else iw) * eff_scale
        rh = (iw if (rot_k & 1) else ih) * eff_scale
        u0 = (px - base_u) + half_m
        v0 = py + half_m
        u1 = u0 + rw
        v1 = v0 + rh
        tb = tile_bounds.get(base_u)
        if tb is None:
            tile_bounds[base_u] = [u0, v0, u1, v1]
        else:
            if u0 < tb[0]:
                tb[0] = u0
            if v0 < tb[1]:
                tb[1] = v0
            if u1 > tb[2]:
                tb[2] = u1
            if v1 > tb[3]:
                tb[3] = v1

    max_span = max(
        (max(tb[2] - tb[0], tb[3] - tb[1], 1e-6) for tb in tile_bounds.values()),
        default=1e-6,
    )
    mult = usable / max_span
    if max_eff_scale is not None and cur_max_s > 1e-12:
        cap_mult = max_eff_scale / cur_max_s
        if mult > cap_mult:
            mult = cap_mult

    need_shift = any(
        tb[0] < half_m - 1e-9 or tb[1] < half_m - 1e-9 or tb[2] > 1.0 - half_m + 1e-9 or tb[3] > 1.0 - half_m + 1e-9
        for tb in tile_bounds.values()
    )
    if (not need_shift) and abs(mult - 1.0) <= 1e-4:
        return placements

    out = []
    for idx, (px, py, rot_k, eff_scale) in enumerate(placements):
        base_u = pl_tiles[idx]
        min_u, min_v = tile_bounds[base_u][0], tile_bounds[base_u][1]
        u0 = (px - base_u) + half_m
        v0 = py + half_m
        nu0 = half_m + (u0 - min_u) * mult
        nv0 = half_m + (v0 - min_v) * mult
        out.append((base_u + nu0 - half_m, nv0 - half_m, rot_k, eff_scale * mult))
    return out


def _snap_placements_to_pixels(
    items,
    placements,
    margin_pack,
    tex_w,
    tex_h,
    groups=None,
    fixed_groups=None,
    fixed_placements=None,
    num_tiles=1,
    tile_offset_u=0.0,
):
    """
    Snap every packed island's bottom-left UV corner `(min_u, min_v)` to exact integer pixel
    coordinates `(k_u / tex_w, k_v / tex_h)` while keeping:
      - Zero aspect-ratio distortion & exact uniform texel density
      - Every island strictly inside its tile `[tile_u, tile_u + 1] x [0, 1]`
      - Guaranteed 0 inter-island overlaps (because `margin_pack` reserved +1 full pixel of slack!).
    """
    if not placements or tex_w <= 0 or tex_h <= 0:
        return placements

    half_m = margin_pack * 0.5
    inv_w = 1.0 / float(tex_w)
    inv_h = 1.0 / float(tex_h)
    snapped = []

    for idx, (px, py, rot_k, eff_scale) in enumerate(placements):
        iw, ih, _, _ = items[idx]
        if groups is not None and idx < len(groups):
            fr = _rotated_group_frame(groups[idx], rot_k)
            rw = fr[0] * eff_scale
            rh = fr[1] * eff_scale
        else:
            ok = _rot_is_ortho_k(rot_k)
            rw = (ih if (ok is not None and (ok & 1)) else iw) * eff_scale
            rh = (iw if (ok is not None and (ok & 1)) else ih) * eff_scale
        if num_tiles > 1:
            t_col = max(0, min(num_tiles - 1, int(math.floor(px - tile_offset_u + 1e-6))))
        else:
            t_col = 0
        base_u = float(t_col) + float(tile_offset_u)

        u0_local = (px - base_u) + half_m
        v0_local = py + half_m

        # Nearest integer pixel inside [0 .. tex_w - ceil(rw*tex_w)] x [0 .. tex_h - ceil(rh*tex_h)]
        max_iu = max(0, tex_w - int(math.ceil(rw * tex_w - 1e-9)))
        max_iv = max(0, tex_h - int(math.ceil(rh * tex_h - 1e-9)))
        iu = max(0, min(max_iu, int(round(u0_local * tex_w))))
        iv = max(0, min(max_iv, int(round(v0_local * tex_h))))

        nu0 = base_u + float(iu) * inv_w
        nv0 = float(iv) * inv_h
        snapped.append((nu0 - half_m, nv0 - half_m, rot_k, eff_scale))

    if _check_overlap_with_fixed(groups, snapped, margin_pack, fixed_groups, fixed_placements):
        return placements
    return snapped


def _boost_small_islands_in_free_space(items, areas, groups, placements, margin, lock_rotation=True, max_boost=2.8):
    """
    Expand small detail islands (e.g. doorknobs, bolts, hinges, caps) cleanly into leftover
    empty UV space WITHOUT shrinking or moving ANY big/medium island (NumPy-accelerated)!
    """
    n = len(items)
    if n < 2 or groups is None or n > 300:
        return placements

    packed_areas = [areas[i] * (placements[i][3] ** 2) for i in range(n)]
    max_pa = max(packed_areas)
    if max_pa <= 1e-9:
        return placements

    small_idxs = [i for i in range(n) if packed_areas[i] < 0.016 and packed_areas[i] < 0.20 * max_pa]
    small_set = set(small_idxs)
    fixed_idxs = [i for i in range(n) if i not in small_set]
    if not small_idxs or not fixed_idxs:
        return placements

    eps = 1e-9
    base_free = np.array([[0.0, 0.0, 1.0, 1.0, 1.0, 1.0]], dtype=np.float64)

    for idx in fixed_idxs:
        px, py, rot_k, eff_scale = placements[idx]
        iw, ih, pockets, _ = items[idx]
        fr = _rotated_group_frame(groups[idx], rot_k)
        rw = fr[0] * eff_scale + margin
        rh = fr[1] * eff_scale + margin
        px1, py1 = px + rw, py + rh
        extra_pkts = None
        ok_rot = fr[6]
        if pockets and ok_rot is not None:
            extra_pkts = []
            for pkt in pockets:
                ax0, ay0, kw, kh = _pocket_to_free_rect(px, py, iw, ih, eff_scale, margin, ok_rot, pkt)
                ax1 = min(px1, ax0 + kw)
                ay1 = min(py1, ay0 + kh)
                ax0 = max(px, ax0)
                ay0 = max(py, ay0)
                kw = ax1 - ax0
                kh = ay1 - ay0
                if kw > margin + 1e-4 and kh > margin + 1e-4:
                    extra_pkts.append((ax0, ay0, kw, kh))
        base_free = _subtract_and_prune_np6(base_free, px, py, px1, py1, extra_xywh=extra_pkts, eps=eps, limit=180)

    if base_free.shape[0] == 0:
        return placements

    small_sorted = sorted(
        small_idxs,
        key=lambda i: max(items[i][0], items[i][1]) * placements[i][3],
        reverse=True,
    )

    max_small_pa = max(packed_areas[i] for i in small_idxs)
    safe_cap = min(max_boost, math.sqrt(max(0.032, 0.35 * max_pa) / max(max_small_pa, 1e-10)))
    if safe_cap <= 1.04:
        return placements

    def _try_place_small(boost, heur):
        fr = base_free.copy()
        out = list(placements)
        for idx in small_sorted:
            iw, ih, _, _ = items[idx]
            eff_scale = placements[idx][3] * boost
            sw = iw * eff_scale + margin
            sh = ih * eff_scale + margin
            if sw > 1.0 + eps and sh > 1.0 + eps:
                return None
            cands = ((sw, sh, 0),) if (lock_rotation or abs(sw - sh) < 1e-7) else ((sw, sh, 0), (sh, sw, 1))
            if fr.shape[0] == 0:
                return None
            fw = fr[:, 4]
            fh = fr[:, 5]
            best_k = 1e18
            best_ch = None
            for rw, rh, rk in cands:
                if rw > 1.0 + eps or rh > 1.0 + eps:
                    continue
                f_idx = np.flatnonzero((fw >= rw - eps) & (fh >= rh - eps))
                if f_idx.size == 0:
                    continue
                rx = fw[f_idx] - rw
                ry = fh[f_idx] - rh
                if heur == 0:
                    keys = np.minimum(rx, ry) + 1e-5 * np.maximum(rx, ry)
                elif heur == 1:
                    keys = (fw[f_idx] * fh[f_idx] - rw * rh) + 1e-5 * np.minimum(rx, ry)
                else:
                    keys = (fr[f_idx, 1] + rh) + 1e-5 * fr[f_idx, 0]
                kl = int(np.argmin(keys))
                ck = float(keys[kl])
                if ck < best_k:
                    best_k = ck
                    fi = int(f_idx[kl])
                    best_ch = (float(fr[fi, 0]), float(fr[fi, 1]), rw, rh, rk)
            if best_ch is None:
                return None
            px, py, rw, rh, rk = best_ch
            out[idx] = (px, py, rk, eff_scale)
            fr = _subtract_and_prune_np6(fr, px, py, px + rw, py + rh, eps=eps, limit=180)

        if _has_inter_island_overlap(groups, out, margin):
            return None
        return out

    def _try_any_heur(boost):
        for h in (0, 1, 2):
            res = _try_place_small(boost, h)
            if res is not None:
                return res
        return None

    pl_lo = _try_any_heur(1.04)
    if pl_lo is None:
        return placements

    pl_hi = _try_any_heur(safe_cap)
    if pl_hi is not None:
        return pl_hi

    lo = 1.04
    hi = safe_cap
    best_out = pl_lo
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        pl_m = _try_any_heur(mid)
        if pl_m is not None:
            lo = mid
            best_out = pl_m
        else:
            hi = mid
    return best_out


def _eval_coverage(areas, placements, num_tiles=1):
    return min(100.0, (sum(a * (pl[3] * pl[3]) for a, pl in zip(areas, placements)) / max(1, int(num_tiles))) * 100.0)


def _check_overlap_with_fixed(groups, placements, margin, fixed_groups=None, fixed_placements=None):
    if groups is None:
        return False
    if fixed_groups and fixed_placements:
        all_g = list(fixed_groups) + list(groups)
        all_p = list(fixed_placements) + list(placements)
        return _has_inter_island_overlap(all_g, all_p, margin)
    return _has_inter_island_overlap(groups, placements, margin)


def _find_best_pack(
    items,
    areas,
    order,
    margin,
    big_priority=False,
    alpha=0.28,
    heuristic=0,
    orient_bias=0,
    orient_overrides=None,
    best_cov_lb=0.0,
    groups=None,
    lock_rotation=False,
    num_tiles=1,
    initial_free_rects=None,
    fixed_groups=None,
    fixed_placements=None,
    tile_offset_u=0.0,
    use_skyline_only=False,
):
    """
    Hybrid Skyline-BL warm-start + NumPy-vectorized MaxRects binary search:
      - For small/medium scenes (`N < 250`): full NumPy MaxRects with 13 binary search steps.
      - For dense kitbash scenes (`N >= 250`, empty tile): instant Skyline-BL warm-start finds a
        tight valid lower bound in milliseconds, then NumPy MaxRects refines strictly above it
        (or runs pure Skyline-BL on fast exploration passes when `use_skyline_only=True`)!
    """
    n = len(items)
    n_tiles = 1 if initial_free_rects is not None else max(1, int(num_tiles))
    max_usable = max(1e-4, 1.0 - margin)
    use_alpha = alpha if big_priority else 0.0

    eff_area = sum(a * (((1.0 - use_alpha) + use_alpha * wt) ** 2) for (_, _, _, wt), a in zip(items, areas))
    max_eff_side = max(max(w, h) * ((1.0 - use_alpha) + use_alpha * wt) for w, h, _, wt in items)
    if initial_free_rects is not None:
        if isinstance(initial_free_rects, np.ndarray):
            area_cap = max(1e-6, float(np.sum(initial_free_rects[:, 4] * initial_free_rects[:, 5])))
        else:
            area_cap = max(1e-6, sum(fw * fh for _, _, fw, fh in initial_free_rects))
    else:
        area_cap = float(n_tiles)
    hi_s = min(max_usable / max(max_eff_side, 1e-8), math.sqrt(area_cap / max(eff_area, 1e-10)))
    if hi_s <= 1e-7:
        return 0.0, None

    def _try_mr(s_val):
        return _maxrects_try_pack(
            items, order, s_val, use_alpha, margin, heuristic, orient_bias, orient_overrides,
            lock_rotation=lock_rotation, num_tiles=n_tiles,
            initial_free_rects=initial_free_rects, tile_offset_u=tile_offset_u,
        )

    def _try_sky(s_val):
        return _skyline_try_pack(
            items, order, s_val, use_alpha, margin,
            lock_rotation=lock_rotation, num_tiles=n_tiles,
            tile_offset_u=tile_offset_u, orient_overrides=orient_overrides,
        )

    can_skyline = (initial_free_rects is None)
    use_sky = can_skyline and (use_skyline_only or (n >= 400 and heuristic == 3))
    _try = _try_sky if use_sky else _try_mr

    lo_s = 0.0
    best_pl = None

    if best_cov_lb > 0.0:
        test_s = math.sqrt(((best_cov_lb / 100.0) * float(n_tiles) * 1.0002) / max(eff_area, 1e-10))
        if test_s > hi_s:
            return 0.0, None
        pl = _try(test_s)
        if pl is None:
            return 0.0, None
        lo_s = test_s
        best_pl = pl
    else:
        # Fast Skyline-BL warm-start for dense 200+ island meshes -> tight initial lower bound in milliseconds!
        if can_skyline and n >= 200 and not use_sky:
            sky_lo = hi_s * 0.72
            sky_pl = None
            while sky_lo > 1e-6:
                pl_s = _try_sky(sky_lo)
                if pl_s is not None:
                    sky_pl = pl_s
                    break
                sky_lo *= 0.65
            if sky_pl is not None:
                sky_hi = hi_s
                for _ in range(7):
                    sm = 0.5 * (sky_lo + sky_hi)
                    pl_s = _try_sky(sm)
                    if pl_s is not None:
                        sky_lo = sm
                        sky_pl = pl_s
                    else:
                        sky_hi = sm
                lo_s = sky_lo
                best_pl = sky_pl
                # Jump straight into testing slightly above Skyline's scale with MaxRects!
                pl_probe = _try_mr(min(hi_s, lo_s * 1.002))
                if pl_probe is not None:
                    lo_s = min(hi_s, lo_s * 1.002)
                    best_pl = pl_probe
        if best_pl is None:
            pl_hi = _try(hi_s)
            if pl_hi is not None:
                if initial_free_rects is None:
                    pl_hi = _flush_expand_placements(items, pl_hi, margin, num_tiles=n_tiles, tile_offset_u=tile_offset_u)
                if not _check_overlap_with_fixed(groups, pl_hi, margin, fixed_groups, fixed_placements):
                    return _eval_coverage(areas, pl_hi, num_tiles=n_tiles), pl_hi
            lo_s = hi_s * (0.76 if n >= 120 else 0.45)
            while lo_s > 1e-6:
                pl = _try(lo_s)
                if pl is not None:
                    best_pl = pl
                    break
                lo_s *= 0.60 if n >= 120 else 0.50
            if best_pl is None:
                return 0.0, None

    bs_iters = 8 if n >= 500 else (10 if n >= 200 else 13)
    for _ in range(bs_iters):
        if (hi_s - lo_s) <= hi_s * 5e-4:
            break
        mid = 0.5 * (lo_s + hi_s)
        pl = _try(mid)
        if pl is not None:
            lo_s = mid
            best_pl = pl
        else:
            hi_s = mid

    if initial_free_rects is None:
        best_pl = _flush_expand_placements(items, best_pl, margin, num_tiles=n_tiles, tile_offset_u=tile_offset_u)
    if _check_overlap_with_fixed(groups, best_pl, margin, fixed_groups, fixed_placements):
        no_pkt_items = [(w, h, [], wt) for (w, h, _, wt) in items]
        safe_free = (
            _build_free_rects_from_fixed(fixed_groups, fixed_placements, margin, include_pockets=False)
            if (initial_free_rects is not None and fixed_groups and fixed_placements)
            else initial_free_rects
        )
        return _find_best_pack(
            no_pkt_items, areas, order, margin,
            big_priority=big_priority, alpha=alpha, heuristic=heuristic,
            orient_bias=orient_bias, orient_overrides=orient_overrides,
            best_cov_lb=best_cov_lb, groups=None, lock_rotation=lock_rotation,
            num_tiles=n_tiles, initial_free_rects=safe_free,
            fixed_groups=None, fixed_placements=None, tile_offset_u=tile_offset_u,
            use_skyline_only=use_skyline_only,
        )
    return _eval_coverage(areas, best_pl, num_tiles=n_tiles), best_pl


def _find_best_pack_keep_scale(
    items,
    areas,
    order,
    margin,
    heuristic=0,
    orient_bias=0,
    orient_overrides=None,
    best_score_lb=0.0,
    groups=None,
    lock_rotation=False,
    num_tiles=1,
    initial_free_rects=None,
    fixed_groups=None,
    fixed_placements=None,
    tile_offset_u=0.0,
    use_skyline_only=False,
):
    """
    Fixed-scale MaxRects/Skyline packer (`Keep Scale = ON`) STRICTLY constrained inside [0, 1]^2
    (or `num_tiles` UDIM tiles, or `initial_free_rects` around fixed islands).
    """
    if not items:
        return 0.0, None

    n = len(items)
    n_tiles = 1 if initial_free_rects is not None else max(1, int(num_tiles))
    total_area = sum(areas)
    max_usable = max(1e-4, 1.0 - margin)
    max_side_raw = max(max(w, h) for w, h, _, _ in items)
    min_box_area = sum((w + margin) * (h + margin) for w, h, _, _ in items)
    use_sky = (initial_free_rects is None) and (use_skyline_only or (n >= 400 and heuristic == 3))

    def _try_s(s_val):
        if use_sky:
            return _skyline_try_pack(
                items, order, s_val, 0.0, margin,
                lock_rotation=lock_rotation, num_tiles=n_tiles,
                tile_offset_u=tile_offset_u, orient_overrides=orient_overrides,
            )
        return _maxrects_try_pack(
            items, order, s_val, 0.0, margin, heuristic, orient_bias, orient_overrides,
            lock_rotation=lock_rotation, num_tiles=n_tiles,
            initial_free_rects=initial_free_rects, tile_offset_u=tile_offset_u,
        )

    def _try_unit_bin_single(bin_b):
        if bin_b > 1.0 + 1e-9 or bin_b <= 1e-6:
            return None
        inv_b = 1.0 / bin_b
        m_scaled = margin * inv_b
        if use_sky:
            pl = _skyline_try_pack(
                items, order, inv_b, 0.0, m_scaled,
                lock_rotation=lock_rotation, num_tiles=1,
                tile_offset_u=0.0, orient_overrides=orient_overrides,
            )
        else:
            pl = _maxrects_try_pack(
                items, order, inv_b, 0.0, m_scaled, heuristic, orient_bias, orient_overrides,
                lock_rotation=lock_rotation, num_tiles=1, tile_offset_u=0.0,
            )
        if pl is None:
            return None
        return [(px * bin_b + float(tile_offset_u), py * bin_b, rk, 1.0) for (px, py, rk, _) in pl]

    # Phase 1: Try exact scale 1.0 strictly inside tile(s) / free space
    if max_side_raw <= max_usable + 1e-9:
        if initial_free_rects is not None or n_tiles > 1:
            pl_exact = _try_s(1.0)
            if pl_exact is not None:
                if initial_free_rects is None:
                    pl_exact = _flush_expand_placements(
                        items, pl_exact, margin, max_eff_scale=1.0, num_tiles=n_tiles, tile_offset_u=tile_offset_u
                    )
                if not _check_overlap_with_fixed(groups, pl_exact, margin, fixed_groups, fixed_placements):
                    return 100.0 + _eval_coverage(areas, pl_exact, num_tiles=n_tiles), pl_exact
        else:
            lo_b = min(1.0, max(max_side_raw + margin, math.sqrt(max(min_box_area, 1e-10)) * 0.72, 1e-4))
            if best_score_lb >= 100.0:
                target_comp = max((best_score_lb - 100.0) / 100.0, 1e-6)
                hi_b = min(1.0, math.sqrt(max(total_area, 1e-12) / (target_comp * 1.0002)))
                if hi_b < lo_b * 0.999:
                    return 0.0, None
                pl_hi = _try_unit_bin_single(hi_b)
            else:
                hi_b = 1.0
                pl_hi = _try_unit_bin_single(1.0)

            if pl_hi is not None:
                best_pl = pl_hi
                comp_iters = 6 if n >= 300 else 9
                for _ in range(comp_iters):
                    mid = 0.5 * (lo_b + hi_b)
                    pl_m = _try_unit_bin_single(mid)
                    if pl_m is not None:
                        hi_b = mid
                        best_pl = pl_m
                    else:
                        lo_b = mid
                best_pl = _flush_expand_placements(
                    items, best_pl, margin, max_eff_scale=1.0, num_tiles=1, tile_offset_u=tile_offset_u
                )
                half_m = margin * 0.5
                max_u = max((px - tile_offset_u) + half_m + (items[i][1] if (rk & 1) else items[i][0]) for i, (px, py, rk, _) in enumerate(best_pl))
                max_v = max(py + half_m + (items[i][0] if (rk & 1) else items[i][1]) for i, (px, py, rk, _) in enumerate(best_pl))
                span = max(max_u + half_m, max_v + half_m, 1e-6)
                if span <= 1.0 + 1e-6:
                    if not _check_overlap_with_fixed(groups, best_pl, margin, fixed_groups, fixed_placements):
                        compact_score = 100.0 + min(100.0, (total_area / max(span * span, 1e-10)) * 100.0)
                        return compact_score, best_pl

    # Phase 2: Exact scale 1.0 cannot fit -> find maximum uniform scale s < 1.0 inside tile(s) / free space
    if best_score_lb >= 100.0:
        return 0.0, None

    if initial_free_rects is not None:
        if isinstance(initial_free_rects, np.ndarray):
            area_cap = max(1e-6, float(np.sum(initial_free_rects[:, 4] * initial_free_rects[:, 5])))
        else:
            area_cap = max(1e-6, sum(fw * fh for _, _, fw, fh in initial_free_rects))
    else:
        area_cap = float(n_tiles)
    hi_s = min(1.0, max_usable / max(max_side_raw, 1e-8), math.sqrt(area_cap / max(total_area, 1e-10)))
    if hi_s <= 1e-7:
        return 0.0, None

    if best_score_lb > 0.0:
        test_s = (best_score_lb / 100.0) * 1.0002
        if test_s >= hi_s:
            return 0.0, None
        pl = _try_s(test_s)
        if pl is None:
            return 0.0, None
        lo_s = test_s
        best_pl = pl
    else:
        lo_s = hi_s * 0.85
        best_pl = None
        while lo_s > 1e-6:
            pl = _try_s(lo_s)
            if pl is not None:
                best_pl = pl
                break
            lo_s *= 0.65
        if best_pl is None:
            return 0.0, None

    bs_iters = 8 if n >= 500 else (10 if n >= 200 else 13)
    for _ in range(bs_iters):
        if (hi_s - lo_s) <= hi_s * 5e-4:
            break
        mid = 0.5 * (lo_s + hi_s)
        pl = _try_s(mid)
        if pl is not None:
            lo_s = mid
            best_pl = pl
        else:
            hi_s = mid

    if initial_free_rects is None:
        best_pl = _flush_expand_placements(
            items, best_pl, margin, max_eff_scale=1.0, num_tiles=n_tiles, tile_offset_u=tile_offset_u
        )
    if _check_overlap_with_fixed(groups, best_pl, margin, fixed_groups, fixed_placements):
        no_pkt_items = [(w, h, [], wt) for (w, h, _, wt) in items]
        safe_free = (
            _build_free_rects_from_fixed(fixed_groups, fixed_placements, margin, include_pockets=False)
            if (initial_free_rects is not None and fixed_groups and fixed_placements)
            else initial_free_rects
        )
        return _find_best_pack_keep_scale(
            no_pkt_items, areas, order, margin,
            heuristic=heuristic, orient_bias=orient_bias, orient_overrides=orient_overrides,
            best_score_lb=best_score_lb, groups=None, lock_rotation=lock_rotation,
            num_tiles=n_tiles, initial_free_rects=safe_free,
            fixed_groups=None, fixed_placements=None, tile_offset_u=tile_offset_u,
            use_skyline_only=use_skyline_only,
        )

    final_s = min(1.0, best_pl[0][3])
    if final_s >= 0.9999:
        return 100.0 + _eval_coverage(areas, best_pl, num_tiles=n_tiles), best_pl
    return final_s * 100.0, best_pl


def _build_free_rects_from_fixed(fixed_groups, fixed_placements, margin, include_pockets=True):
    """Build exact NumPy (M, 6) free rectangles inside [0, 1]^2 after carving out all fixed unselected islands."""
    eps = 1e-9
    free_rects = np.array([[0.0, 0.0, 1.0, 1.0, 1.0, 1.0]], dtype=np.float64)
    for g, (px, py, rot_k, eff_scale) in zip(fixed_groups, fixed_placements):
        iw, ih = g["w"], g["h"]
        rw = (ih if (rot_k & 1) else iw) * eff_scale + margin
        rh = (iw if (rot_k & 1) else ih) * eff_scale + margin
        px1, py1 = px + rw, py + rh
        if px1 <= eps or px >= 1.0 - eps or py1 <= eps or py >= 1.0 - eps:
            continue
        cx0, cy0 = max(0.0, px), max(0.0, py)
        cx1, cy1 = min(1.0, px1), min(1.0, py1)
        extra_pkts = None
        if include_pockets and g.get("pockets"):
            extra_pkts = []
            for pkt in g["pockets"]:
                ax0, ay0, kw, kh = _pocket_to_free_rect(px, py, iw, ih, eff_scale, margin, rot_k, pkt)
                ax1 = min(cx1, ax0 + kw)
                ay1 = min(cy1, ay0 + kh)
                ax0 = max(cx0, ax0)
                ay0 = max(cy0, ay0)
                kw = ax1 - ax0
                kh = ay1 - ay0
                if kw > margin + 1e-4 and kh > margin + 1e-4:
                    extra_pkts.append((ax0, ay0, kw, kh))
        free_rects = _subtract_and_prune_np6(free_rects, cx0, cy0, cx1, cy1, extra_xywh=extra_pkts, eps=eps, limit=200)
    return free_rects


def _group_stacked_islands(raw_groups):
    """
    Lock stacked or overlapping UV islands together into rigid groups so packing moves,
    scales, and rotates them as ONE unit without separating them:
      1. Vectorized NumPy broadphase skips distant islands cleanly even for 500+ islands.
      2. O(N) spatial-hash vertex check + exact 2D polygon overlap check.
    """
    n = len(raw_groups)
    if n < 2:
        return list(raw_groups)

    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    poly_bbs_cache = {}

    def get_poly_bbs(idx):
        res = poly_bbs_cache.get(idx)
        if res is None:
            res = []
            for fl in raw_groups[idx]["face_loops"]:
                if len(fl) >= 3:
                    xs = [p[0] for p in fl]
                    ys = [p[1] for p in fl]
                    res.append((fl, min(xs), min(ys), max(xs), max(ys)))
            poly_bbs_cache[idx] = res
        return res

    def _pts_match_full(pts_a, pts_b, tol):
        if not pts_a or not pts_b:
            return False
        cell = max(tol, 1e-6)
        grid_b = {}
        for bx, by in pts_b:
            grid_b.setdefault((int(math.floor(bx / cell)), int(math.floor(by / cell))), []).append((bx, by))
        sa = pts_a[::max(1, len(pts_a) // 64)]
        tol2 = tol * tol
        hits = 0
        for ax, ay in sa:
            cx = int(math.floor(ax / cell))
            cy = int(math.floor(ay / cell))
            found = False
            for gx in (cx - 1, cx, cx + 1):
                for gy in (cy - 1, cy, cy + 1):
                    for bx, by in grid_b.get((gx, gy), ()):
                        if (ax - bx) ** 2 + (ay - by) ** 2 <= tol2:
                            found = True
                            break
                    if found:
                        break
                if found:
                    break
            if found:
                hits += 1
        return hits >= max(1, int(math.ceil(len(sa) * 0.70)))

    def _islands_polygons_overlap(idx_a, idx_b, ov_box):
        ia0, ib0, ia1, ib1 = ov_box
        pa_list = [
            it for it in get_poly_bbs(idx_a)
            if it[3] > ia0 + 1e-7 and it[1] < ia1 - 1e-7 and it[4] > ib0 + 1e-7 and it[2] < ib1 - 1e-7
        ]
        if not pa_list:
            return False
        pb_list = [
            it for it in get_poly_bbs(idx_b)
            if it[3] > ia0 + 1e-7 and it[1] < ia1 - 1e-7 and it[4] > ib0 + 1e-7 and it[2] < ib1 - 1e-7
        ]
        if not pb_list:
            return False
        if len(pa_list) * len(pb_list) <= 256:
            for pa, ax0, ay0, ax1, ay1 in pa_list:
                for pb, bx0, by0, bx1, by1 in pb_list:
                    if ax1 <= bx0 + 1e-7 or bx1 <= ax0 + 1e-7 or ay1 <= by0 + 1e-7 or by1 <= ay0 + 1e-7:
                        continue
                    if _polys_overlap_strict(pa, pb):
                        return True
            return False
        cw = max(ia1 - ia0, 1e-6) / 16.0
        ch = max(ib1 - ib0, 1e-6) / 16.0
        grid_b = {}
        for bi, (_, bx0, by0, bx1, by1) in enumerate(pb_list):
            c0 = max(0, min(15, int((bx0 - ia0) / cw)))
            c1 = max(0, min(15, int((bx1 - ia0) / cw)))
            r0 = max(0, min(15, int((by0 - ib0) / ch)))
            r1 = max(0, min(15, int((by1 - ib0) / ch)))
            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    grid_b.setdefault((r, c), []).append(bi)
        for pa, ax0, ay0, ax1, ay1 in pa_list:
            c0 = max(0, min(15, int((ax0 - ia0) / cw)))
            c1 = max(0, min(15, int((ax1 - ia0) / cw)))
            r0 = max(0, min(15, int((ay0 - ib0) / ch)))
            r1 = max(0, min(15, int((ay1 - ib0) / ch)))
            seen_b = set()
            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    for bi in grid_b.get((r, c), ()):
                        if bi in seen_b:
                            continue
                        seen_b.add(bi)
                        pb, bx0, by0, bx1, by1 = pb_list[bi]
                        if ax1 <= bx0 + 1e-7 or bx1 <= ax0 + 1e-7 or ay1 <= by0 + 1e-7 or by1 <= ay0 + 1e-7:
                            continue
                        if _polys_overlap_strict(pa, pb):
                            return True
        return False

    # NumPy sweep-and-prune broadphase for candidate overlapping/stacked pairs!
    b_arr = np.asarray([g["bounds"] for g in raw_groups], dtype=np.float64)
    spans = np.maximum(np.maximum(b_arr[:, 2] - b_arr[:, 0], b_arr[:, 3] - b_arr[:, 1]), 1e-6)
    pad = spans * 0.06
    px0 = b_arr[:, 0] - pad
    px1 = b_arr[:, 2] + pad
    py0 = b_arr[:, 1] - pad
    py1 = b_arr[:, 3] + pad
    ord_x = np.argsort(px0)
    s_px0 = px0[ord_x]
    s_px1 = px1[ord_x]
    s_py0 = py0[ord_x]
    s_py1 = py1[ord_x]
    ends = np.searchsorted(s_px0, s_px1, side="right")

    for a_pos in range(n - 1):
        hi_pos = int(ends[a_pos])
        if hi_pos <= a_pos + 1:
            continue
        y_hit = (s_py1[a_pos] >= s_py0[a_pos + 1:hi_pos]) & (s_py1[a_pos + 1:hi_pos] >= s_py0[a_pos])
        if not np.any(y_hit):
            continue
        i = int(ord_x[a_pos])
        gi = raw_groups[i]
        ax0, ay0, ax1, ay1 = gi["bounds"]
        span_a = float(spans[i])
        for off in np.flatnonzero(y_hit):
            j = int(ord_x[a_pos + 1 + int(off)])
            if find(i) == find(j):
                continue
            gj = raw_groups[j]
            bx0, by0, bx1, by1 = gj["bounds"]
            span = max(span_a, float(spans[j]))
            tol_b = span * 0.06

            bounds_close = (
                abs(ax0 - bx0) <= tol_b
                and abs(ay0 - by0) <= tol_b
                and abs(ax1 - bx1) <= tol_b
                and abs(ay1 - by1) <= tol_b
            )
            if bounds_close and _pts_match_full(gi["pts"], gj["pts"], span * 0.05):
                union(i, j)
                continue

            ia0, ib0 = max(ax0, bx0), max(ay0, by0)
            ia1, ib1 = min(ax1, bx1), min(ay1, by1)
            if ia1 > ia0 + 1e-6 and ib1 > ib0 + 1e-6:
                if _islands_polygons_overlap(i, j, (ia0, ib0, ia1, ib1)):
                    union(i, j)

    merged = {}
    for i, g in enumerate(raw_groups):
        r = find(i)
        if r not in merged:
            merged[r] = {
                "members": list(g["members"]),
                "tris": list(g["tris"]),
                "face_loops": list(g["face_loops"]),
                "pts": list(g["pts"]),
                "area": g["area"],
                "world_area": g["world_area"],
                "shell_world_area": g["shell_world_area"],
                "max_area": g["area"],
                "world_snap90": g.get("world_snap90", 0.0),
                "selected": bool(g.get("selected", False)),
                "mat_key": g.get("mat_key", "__default__"),
            }
        else:
            merged[r]["members"].extend(g["members"])
            merged[r]["tris"].extend(g["tris"])
            merged[r]["face_loops"].extend(g["face_loops"])
            merged[r]["pts"].extend(g["pts"])
            merged[r]["max_area"] = max(merged[r]["max_area"], g["area"])
            merged[r]["area"] = merged[r]["max_area"]
            merged[r]["world_area"] = max(merged[r]["world_area"], g["world_area"])
            merged[r]["shell_world_area"] = max(merged[r]["shell_world_area"], g["shell_world_area"])
            merged[r]["selected"] = merged[r]["selected"] or bool(g.get("selected", False))
    return list(merged.values())


def _dominant_material_key(obj, island_faces):
    """Return a stable material key (material name or slot index) for an island."""
    counts = {}
    for f in island_faces:
        mi = getattr(f, "material_index", 0)
        counts[mi] = counts.get(mi, 0) + 1
    dom_mi = max(counts.keys(), key=lambda k: counts[k]) if counts else 0
    mats = getattr(getattr(obj, "data", None), "materials", None)
    if mats is not None and 0 <= dom_mi < len(mats) and mats[dom_mi] is not None:
        return f"MAT:{mats[dom_mi].name}"
    return f"SLOT:{dom_mi}"


def _prepare_group_geometry(groups, big_priority, coherent_rot, max_shell_area):
    """
    Precompute aligned local polygons, dimensions, concave pockets, and area list for `groups`.
    On large kitbash sets (> 140 islands), runs concave pocket detection ONLY on the top 64
    largest islands (tiny islands can't host nested islands anyway) for massive startup speed!
    """
    n_g = len(groups)
    pocket_eligible = None
    if n_g > 140:
        ranked = sorted(range(n_g), key=lambda i: groups[i]["area"], reverse=True)
        pocket_eligible = set(ranked[:64])
    refine_pockets = (n_g <= 120)

    items = []
    areas = []
    for g_idx, g in enumerate(groups):
        if big_priority and g["world_area"] > 1e-10 and g["area"] > 1e-10:
            norm_s = math.sqrt(g["world_area"] / g["area"])
        else:
            norm_s = 1.0
        g["norm_scale"] = norm_s

        base_ang = 0.0 if coherent_rot else uv_utils.dominant_hv_angle_from_loops(g["face_loops"])
        ca, sa = math.cos(base_ang), math.sin(base_ang)
        if abs(base_ang) > 1e-9:
            pts_arr = np.asarray(g["pts"], dtype=np.float64)
            rx = pts_arr[:, 0] * ca - pts_arr[:, 1] * sa
            ry = pts_arr[:, 0] * sa + pts_arr[:, 1] * ca
            min_x = float(np.min(rx))
            max_x = float(np.max(rx))
            min_y = float(np.min(ry))
            max_y = float(np.max(ry))
        else:
            pts_arr = np.asarray(g["pts"], dtype=np.float64)
            min_x = float(np.min(pts_arr[:, 0]))
            max_x = float(np.max(pts_arr[:, 0]))
            min_y = float(np.min(pts_arr[:, 1]))
            max_y = float(np.max(pts_arr[:, 1]))

        w = max((max_x - min_x) * norm_s, 1e-5)
        h = max((max_y - min_y) * norm_s, 1e-5)

        g["base_ang"] = base_ang
        g["min_x"] = min_x
        g["min_y"] = min_y
        g["w"] = w
        g["h"] = h

        aligned_polys = [
            [(((p[0] * ca - p[1] * sa) - min_x) * norm_s, ((p[0] * sa + p[1] * ca) - min_y) * norm_s) for p in fl]
            for fl in g["face_loops"]
            if len(fl) >= 3
        ]
        g["aligned_polys"] = aligned_polys
        if pocket_eligible is None or g_idx in pocket_eligible:
            pockets = _detect_concave_pockets(aligned_polys, w, h, res=36, max_pockets=4, refine_walls=refine_pockets)
        else:
            pockets = []
        g["pockets"] = pockets
        wt = (g["shell_world_area"] / max(max_shell_area, 1e-10)) ** 0.25
        items.append((w, h, pockets, wt))
        areas.append(g["area"] * norm_s * norm_s)
    return items, areas


def _prepare_pack_job(
    context,
    big_priority_override=None,
    keep_stacked_override=None,
    rotate_override=None,
    keep_scale_override=None,
    pack_mode_override=None,
    num_tiles_override=None,
    pixel_snap_override=None,
    boost_small_override=None,
    target_fidxs_override=None,
):
    """
    Build a unified packing job supporting:
      - Standard single-tile and Multi-Tile UDIM packing (`pack_udim_tiles = 1..10`)
      - Pack by Material (`pack_mode == "BY_MATERIAL"`)
      - Pack to Free Space (`pack_mode == "TO_FREE"`)
      - Pixel Snap (`pack_pixel_snap` -> snaps packed origins to exact integer pixel boundaries!)
      - Keep Scale, Rotate UVs, Keep Stacked, and real Pixel Padding!
    """
    props = context.scene.better_uv
    sync = uv_utils.is_uv_sync(context)
    objs = uv_utils.get_edit_mesh_objects(context)
    if not objs:
        return False, "No mesh in Edit Mode.", None

    tex_w, tex_h = uv_utils.get_texture_dimensions(props)
    raw_margin = uv_utils.get_effective_pack_margin(props)
    pixel_snap = bool(getattr(props, "pack_pixel_snap", False)) if pixel_snap_override is None else bool(pixel_snap_override)
    if pixel_snap:
        min_res = float(max(64, min(tex_w, tex_h)))
        px_step = 1.0 / min_res
        # Round margin up to whole integer pixels and reserve +1 full pixel of slack so ±0.5px snapping NEVER overlaps!
        margin = min(0.25, (math.ceil(raw_margin * min_res - 1e-9) * px_step) + px_step)
    else:
        margin = raw_margin

    pack_mode = getattr(props, "pack_mode", "ALL") if pack_mode_override is None else str(pack_mode_override)
    num_tiles = max(1, int(getattr(props, "pack_udim_tiles", 1))) if num_tiles_override is None else max(1, int(num_tiles_override))
    keep_scale = bool(getattr(props, "pack_keep_scale", False)) if keep_scale_override is None else bool(keep_scale_override)
    big_priority = False if (keep_scale or big_priority_override is None) else bool(big_priority_override)
    keep_stacked = bool(props.pack_keep_stacked) if keep_stacked_override is None else bool(keep_stacked_override)
    allow_rotate = bool(getattr(props, "pack_rotate", False)) if rotate_override is None else bool(rotate_override)
    rot_steps = _rot_step_to_count(getattr(props, "pack_rot_step", "90")) if allow_rotate else 1
    exact_shape = bool(getattr(props, "pack_exact_shape", True))
    use_native, native_backend, engine_label = _resolve_native_packer(context, big_priority=big_priority)
    boost_small_opt = bool(getattr(props, "pack_boost_small", False)) if boost_small_override is None else bool(boost_small_override)
    small_boost = boost_small_opt and (not big_priority) and (not keep_scale) and (pack_mode != "TO_FREE") and (num_tiles == 1)
    coherent_rot = not allow_rotate

    snapshot = {}
    raw_groups = []
    any_uv_selected = False

    for obj in objs:
        bm = bmesh.from_edit_mesh(obj.data)
        uv_layer = bm.loops.layers.uv.verify()
        bm.faces.index_update()
        bm.faces.ensure_lookup_table()

        has_face_sel = uv_utils.bmesh_has_face_selection(bm) if sync else False
        override_fset = target_fidxs_override.get(obj.name) if target_fidxs_override is not None else None
        shell_areas_map = _compute_shell_world_areas(bm, obj.matrix_world)
        islands = uv_utils.extract_uv_islands(bm, uv_layer, sync, selected_only=False, include_all_visible=True)
        obj_snap = {}

        for isl in islands:
            tris = []
            face_loops = []
            pts = []
            face_indices = []
            loop_cnt = 0
            shell_a = 1e-10
            isl_uv_sel = False
            isl_3d_sel = False
            for f in isl:
                face_indices.append(f.index)
                if override_fset is not None:
                    if f.index in override_fset:
                        isl_uv_sel = True
                        isl_3d_sel = True
                else:
                    if f.select:
                        isl_3d_sel = True
                    if uv_utils.is_face_uv_partially_selected(f, uv_layer, sync, has_face_sel=has_face_sel):
                        isl_uv_sel = True
                sa = shell_areas_map.get(f.index, 1e-10)
                if sa > shell_a:
                    shell_a = sa
                f_uvs = []
                for lp in f.loops:
                    uv = lp[uv_layer].uv.copy()
                    if not (math.isfinite(uv.x) and math.isfinite(uv.y)):
                        uv.x, uv.y = 0.0, 0.0
                        lp[uv_layer].uv = uv
                    f_uvs.append(uv)
                loop_cnt += len(f_uvs)
                obj_snap[f.index] = f_uvs
                loop_xy = [(uv.x, uv.y) for uv in f_uvs]
                face_loops.append(loop_xy)
                pts.extend(loop_xy)
                tris.extend(uv_utils.triangulate_face_uv(f, uv_layer))
            if not tris:
                continue
            if isl_uv_sel:
                any_uv_selected = True
            area = uv_utils.island_uv_area(isl, uv_layer)
            if not math.isfinite(area) or area < 1e-10:
                area = 1e-8
            w_area = uv_utils.island_world_area(isl, obj.matrix_world)
            bounds = uv_utils.island_uv_bounds(isl, uv_layer)
            raw_groups.append({
                "members": [(obj.name, face_indices)],
                "tris": tris,
                "face_loops": face_loops,
                "pts": pts,
                "topo": (len(isl), loop_cnt),
                "area": area,
                "world_area": max(w_area, 1e-10),
                "shell_world_area": max(shell_a, w_area, 1e-10),
                "bounds": bounds,
                "world_snap90": 0.0,
                "selected_uv": isl_uv_sel,
                "selected_3d": isl_3d_sel,
                "selected": isl_uv_sel,
                "mat_key": _dominant_material_key(obj, isl),
            })
        if obj_snap:
            snapshot[obj.name] = obj_snap

    if not raw_groups:
        return False, "No UV islands found — run Smart Unwrap first.", None

    if not any_uv_selected:
        for g in raw_groups:
            g["selected"] = g["selected_3d"]

    groups = _group_stacked_islands(raw_groups) if keep_stacked else raw_groups
    if sum(g["area"] for g in groups) <= 1e-9:
        return False, "UV islands have zero area — run Smart Unwrap first.", None

    max_shell_area = max(g["shell_world_area"] for g in groups)

    # --- MODE 1: PACK TO FREE SPACE ---
    if pack_mode == "TO_FREE":
        moving_groups = [g for g in groups if g.get("selected", False)]
        fixed_groups = [g for g in groups if not g.get("selected", False)]
        if not moving_groups or not fixed_groups:
            return False, "Select only the UV islands to pack into free space (unselected islands stay fixed).", None

        _prepare_group_geometry(fixed_groups, big_priority=False, coherent_rot=True, max_shell_area=max_shell_area)
        half_m = margin * 0.5
        fixed_placements = [(g["min_x"] - half_m, g["min_y"] - half_m, 0, 1.0) for g in fixed_groups]
        base_free_rects = _build_free_rects_from_fixed(fixed_groups, fixed_placements, margin, include_pockets=True)
        if base_free_rects.shape[0] == 0:
            return False, "No free UV space available inside 0-1 around the unselected islands.", None

        items, areas = _prepare_group_geometry(moving_groups, big_priority, coherent_rot, max_shell_area)
        sub = {
            "label": "To Free Space",
            "groups": moving_groups,
            "items": items,
            "areas": areas,
            "num_tiles": 1,
            "tile_offset_u": 0.0,
            "initial_free_rects": base_free_rects,
            "fixed_groups": fixed_groups,
            "fixed_placements": fixed_placements,
            "fixed_area": sum(g["area"] for g in fixed_groups),
        }
        return True, "", {
            "obj_names": [o.name for o in objs],
            "snapshot": snapshot,
            "pack_mode": "TO_FREE",
            "num_tiles": 1,
            "groups": moving_groups,
            "items": items,
            "areas": areas,
            "margin": margin,
            "pixel_snap": pixel_snap,
            "tex_w": tex_w,
            "tex_h": tex_h,
            "big_priority": big_priority,
            "keep_scale": keep_scale,
            "small_boost": False,
            "coherent_rot": coherent_rot,
            "allow_rotate": allow_rotate,
            "rot_steps": rot_steps,
            "exact_shape": exact_shape,
            "use_native": use_native,
            "native_backend": native_backend,
            "engine_label": engine_label,
            "capped_by_strip": False,
            "sub_jobs": [sub],
        }

    # --- MODE 2: PACK BY MATERIAL ---
    if pack_mode == "BY_MATERIAL":
        by_mat = {}
        mat_order = []
        for g in groups:
            mk = g.get("mat_key", "SLOT:0")
            if mk not in by_mat:
                by_mat[mk] = []
                mat_order.append(mk)
            by_mat[mk].append(g)

        use_udim_per_mat = (num_tiles > 1)
        sub_jobs = []
        all_items = []
        all_areas = []
        all_groups = []
        for m_idx, mk in enumerate(mat_order):
            mg = by_mat[mk]
            m_items, m_areas = _prepare_group_geometry(mg, big_priority, coherent_rot, max_shell_area)
            sub_jobs.append({
                "label": mk,
                "groups": mg,
                "items": m_items,
                "areas": m_areas,
                "num_tiles": 1,
                "tile_offset_u": float(m_idx) if use_udim_per_mat else 0.0,
                "initial_free_rects": None,
                "fixed_groups": None,
                "fixed_placements": None,
                "fixed_area": 0.0,
            })
            all_groups.extend(mg)
            all_items.extend(m_items)
            all_areas.extend(m_areas)

        return True, "", {
            "obj_names": [o.name for o in objs],
            "snapshot": snapshot,
            "pack_mode": "BY_MATERIAL",
            "num_tiles": len(sub_jobs) if use_udim_per_mat else 1,
            "mat_count": len(sub_jobs),
            "use_udim_per_mat": use_udim_per_mat,
            "groups": all_groups,
            "items": all_items,
            "areas": all_areas,
            "margin": margin,
            "pixel_snap": pixel_snap,
            "tex_w": tex_w,
            "tex_h": tex_h,
            "big_priority": big_priority,
            "keep_scale": keep_scale,
            "small_boost": boost_small_opt and (not big_priority) and (not keep_scale) and (not use_udim_per_mat),
            "coherent_rot": coherent_rot,
            "allow_rotate": allow_rotate,
            "rot_steps": rot_steps,
            "exact_shape": exact_shape,
            "use_native": use_native,
            "native_backend": native_backend,
            "engine_label": engine_label,
            "capped_by_strip": False,
            "sub_jobs": sub_jobs,
        }

    # --- MODE 3: ALL ISLANDS (SINGLE TILE OR MULTI-TILE UDIM) ---
    items, areas = _prepare_group_geometry(groups, big_priority, coherent_rot, max_shell_area)
    total_a = sum(areas)
    max_single = max(max(w, h) for w, h, _, _ in items)
    max_possible_uniform_cov = min(100.0, (total_a / max(max_single * max_single * num_tiles, 1e-10)) * 100.0)
    capped_by_strip = (not big_priority) and (not keep_scale) and (num_tiles == 1) and (max_possible_uniform_cov < 65.0)

    sub = {
        "label": "All",
        "groups": groups,
        "items": items,
        "areas": areas,
        "num_tiles": num_tiles,
        "tile_offset_u": 0.0,
        "initial_free_rects": None,
        "fixed_groups": None,
        "fixed_placements": None,
        "fixed_area": 0.0,
    }
    return True, "", {
        "obj_names": [o.name for o in objs],
        "snapshot": snapshot,
        "pack_mode": "ALL",
        "num_tiles": num_tiles,
        "groups": groups,
        "items": items,
        "areas": areas,
        "margin": margin,
        "pixel_snap": pixel_snap,
        "tex_w": tex_w,
        "tex_h": tex_h,
        "big_priority": big_priority,
        "keep_scale": keep_scale,
        "small_boost": small_boost,
        "coherent_rot": coherent_rot,
        "allow_rotate": allow_rotate,
        "rot_steps": rot_steps,
        "exact_shape": exact_shape,
        "use_native": use_native,
        "native_backend": native_backend,
        "engine_label": engine_label,
        "capped_by_strip": capped_by_strip,
        "sub_jobs": [sub],
    }


def _finalize_sub_placements(job, sub, pl):
    """Apply optional small-island boost and Pixel Snap cleanly to a sub-job's placements."""
    out = pl
    if job.get("small_boost") and sub["num_tiles"] == 1 and sub["initial_free_rects"] is None:
        off_u = sub["tile_offset_u"]
        shifted = [(px - off_u, py, rk, s) for (px, py, rk, s) in out] if off_u else out
        boosted = _boost_small_islands_in_free_space(
            sub["items"], sub["areas"], sub["groups"], shifted, job["margin"], lock_rotation=job["coherent_rot"]
        )
        out = [(px + off_u, py, rk, s) for (px, py, rk, s) in boosted] if off_u else boosted
    if job.get("pixel_snap"):
        out = _snap_placements_to_pixels(
            sub["items"],
            out,
            job["margin"],
            job.get("tex_w", 2048),
            job.get("tex_h", 2048),
            groups=sub["groups"],
            fixed_groups=sub["fixed_groups"],
            fixed_placements=sub["fixed_placements"],
            num_tiles=sub["num_tiles"],
            tile_offset_u=sub["tile_offset_u"],
        )
    return out


def _write_pack_placements(context, job, placements_or_sub_list):
    """Write exact continuous H/V packed coordinates for single or multi-material/UDIM jobs and update coverage."""
    margin = job["margin"]
    half_m = margin * 0.5
    snapshot = job["snapshot"]
    sub_jobs = job.get("sub_jobs")

    if sub_jobs and isinstance(placements_or_sub_list, list) and len(placements_or_sub_list) == len(sub_jobs) and (
        len(sub_jobs) > 1 or (placements_or_sub_list and isinstance(placements_or_sub_list[0], list))
    ):
        pairs = list(zip(sub_jobs, placements_or_sub_list))
    else:
        pairs = [(sub_jobs[0], placements_or_sub_list)] if sub_jobs else [(job, placements_or_sub_list)]

    bm_cache = {}
    for name in job.get("obj_names", ()):
        obj = bpy.data.objects.get(name)
        if obj is None or obj.type != "MESH" or obj.mode != "EDIT":
            continue
        bm = bmesh.from_edit_mesh(obj.data)
        bm.faces.ensure_lookup_table()
        uv_layer = bm.loops.layers.uv.verify()
        bm_cache[obj.name] = (obj, bm, uv_layer)

    cov_list = []
    for sub, placements in pairs:
        if placements is None:
            continue
        for g_idx, g in enumerate(sub["groups"]):
            px, py, rot_val, eff_scale = placements[g_idx]
            ca = math.cos(g["base_ang"])
            sa = math.sin(g["base_ang"])
            min_x = g["min_x"]
            min_y = g["min_y"]
            norm_s = g["norm_scale"]
            iw = g["w"]
            ih = g["h"]
            _, _, cr, sr, min_rx, min_ry, ok = _rotated_group_frame(g, rot_val)

            for obj_name, face_indices in g["members"]:
                if obj_name not in bm_cache:
                    continue
                _, bm, uv_layer = bm_cache[obj_name]
                snap_obj = snapshot[obj_name]
                n_faces = len(bm.faces)
                for f_idx in face_indices:
                    if f_idx < 0 or f_idx >= n_faces:
                        continue
                    face = bm.faces[f_idx]
                    orig_uvs = snap_obj.get(f_idx)
                    if not orig_uvs or len(orig_uvs) != len(face.loops):
                        continue
                    for lp, ouv in zip(face.loops, orig_uvs):
                        lx = ((ouv.x * ca - ouv.y * sa) - min_x) * norm_s
                        ly = ((ouv.x * sa + ouv.y * ca) - min_y) * norm_s
                        if ok is not None:
                            if ok == 0:
                                rx, ry = lx, ly
                            elif ok == 1:
                                rx, ry = ih - ly, lx
                            elif ok == 2:
                                rx, ry = iw - lx, ih - ly
                            else:
                                rx, ry = ly, iw - lx
                        else:
                            rx = (lx * cr - ly * sr) - min_rx
                            ry = (lx * sr + ly * cr) - min_ry
                        lp[uv_layer].uv.x = px + rx * eff_scale + half_m
                        lp[uv_layer].uv.y = py + ry * eff_scale + half_m

        sub_nt = sub.get("num_tiles", 1)
        sub_area = sum(a * (pl[3] * pl[3]) for a, pl in zip(sub["areas"], placements)) + sub.get("fixed_area", 0.0)
        cov_list.append(min(100.0, (sub_area / max(1, sub_nt)) * 100.0))

    for obj, _, _ in bm_cache.values():
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
    bm_cache.clear()

    cov = (sum(cov_list) / len(cov_list)) if cov_list else 0.0
    context.scene.better_uv.uv_coverage = cov
    return cov


_ALPHA_CYCLE = (0.28, 0.22, 0.34, 0.25, 0.31)


def _next_candidate_config(items, it, best_order, rng, lock_rotation=False):
    n = len(items)
    top_k = min(n, max(3, int(n * 0.45)))
    alpha = _ALPHA_CYCLE[it % len(_ALPHA_CYCLE)]

    if it == 0:
        order = sorted(range(n), key=lambda i: items[i][0] * items[i][1], reverse=True)
        return order, 0, 0, None, 0.28
    if it == 1:
        order = sorted(range(n), key=lambda i: max(items[i][0], items[i][1]), reverse=True)
        return order, 3, 0, None, 0.28
    if it == 2:
        order = sorted(range(n), key=lambda i: items[i][0] + items[i][1], reverse=True)
        return order, 1, 0, None, 0.22
    if it == 3:
        order = sorted(range(n), key=lambda i: max(items[i][0], items[i][1]), reverse=True)
        return order, 2, 1, None, 0.34
    if it == 4:
        order = sorted(range(n), key=lambda i: max(items[i][0], items[i][1]), reverse=True)
        return order, 4, 2, None, 0.28
    if it == 5:
        order = sorted(range(n), key=lambda i: min(items[i][0], items[i][1]), reverse=True)
        return order, 0, 1, None, 0.31
    if it == 6:
        order = sorted(range(n), key=lambda i: items[i][0] * items[i][1], reverse=True)
        return order, 4, 0, None, 0.25

    cand = list(best_order)
    if n > 1:
        r = rng.random()
        if r < 0.60:
            for _ in range(rng.randint(1, 3)):
                a = rng.randrange(top_k)
                b = rng.randrange(top_k)
                cand[a], cand[b] = cand[b], cand[a]
        elif r < 0.85:
            for _ in range(rng.randint(1, 4)):
                a = rng.randrange(n)
                b = rng.randrange(n)
                cand[a], cand[b] = cand[b], cand[a]
        else:
            k = min(10, n)
            sub = cand[:k]
            rng.shuffle(sub)
            cand[:k] = sub

    ov = None
    if (not lock_rotation) and rng.random() < 0.55:
        ov = {
            cand[k]: rng.randrange(4 if items[cand[k]][2] else 2)
            for k in range(min(10, n))
            if rng.random() < 0.45
        }

    h_id = it % 5
    ob = (it // 5) % 3
    return cand, h_id, ob, ov, alpha


def _redraw_all(context):
    wm = getattr(context, "window_manager", None)
    if not wm:
        return
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type in {"IMAGE_EDITOR", "VIEW_3D"}:
                area.tag_redraw()


def _adaptive_quick_pass_budget(n_items):
    """Choose responsive pass budget & timer batch size based on island count (handles 500-1000+ smoothly!)."""
    if n_items <= 80:
        return 24, 4
    if n_items <= 250:
        return 14, 2
    if n_items <= 600:
        return 8, 1
    return 5, 1


def _find_pack_for_subjob(job, sub, cand, h_id, ob, ov, alpha, best_score_lb, it=0):
    use_sky = (len(sub["items"]) >= 450) and (it >= 2) and (sub["initial_free_rects"] is None)
    if job.get("keep_scale", False):
        return _find_best_pack_keep_scale(
            sub["items"], sub["areas"], cand, job["margin"],
            heuristic=h_id, orient_bias=ob, orient_overrides=ov,
            best_score_lb=best_score_lb, groups=sub["groups"], lock_rotation=job["coherent_rot"],
            num_tiles=sub["num_tiles"], initial_free_rects=sub["initial_free_rects"],
            fixed_groups=sub["fixed_groups"], fixed_placements=sub["fixed_placements"],
            tile_offset_u=sub["tile_offset_u"], use_skyline_only=use_sky,
        )
    return _find_best_pack(
        sub["items"], sub["areas"], cand, job["margin"],
        big_priority=job["big_priority"], alpha=alpha, heuristic=h_id, orient_bias=ob,
        orient_overrides=ov, best_cov_lb=best_score_lb, groups=sub["groups"], lock_rotation=job["coherent_rot"],
        num_tiles=sub["num_tiles"], initial_free_rects=sub["initial_free_rects"],
        fixed_groups=sub["fixed_groups"], fixed_placements=sub["fixed_placements"],
        tile_offset_u=sub["tile_offset_u"], use_skyline_only=use_sky,
    )


def _format_pack_mode_label(job, best_pls):
    parts = []
    pm = job.get("pack_mode", "ALL")
    if pm == "TO_FREE":
        parts.append("to free space")
    elif pm == "BY_MATERIAL":
        mc = job.get("mat_count", len(job.get("sub_jobs", ())))
        if job.get("use_udim_per_mat"):
            parts.append(f"{mc} materials -> UDIM 1001-{1000 + mc}")
        else:
            parts.append(f"{mc} material(s) in 0-1")
    elif job.get("num_tiles", 1) > 1:
        nt = job["num_tiles"]
        parts.append(f"UDIM 1001-{1000 + nt}")

    if job.get("keep_scale"):
        scales = [pl[0][3] for pl in best_pls if pl]
        s_pct = min(100.0, (min(scales) * 100.0) if scales else 100.0)
        parts.append("keep scale 100%" if s_pct >= 99.9 else f"keep scale: fit {s_pct:.1f}%")
    else:
        parts.append("big-priority" if job.get("big_priority") else "proportional scale")

    if job.get("small_boost"):
        parts.append("boost small")
    if job.get("pixel_snap"):
        parts.append(f"pixel snap {job.get('tex_w', 2048)}x{job.get('tex_h', 2048)}")
    if job.get("use_native") and job.get("engine_label"):
        parts.append(job["engine_label"])
    return ", ".join(parts)


def _run_native_pack_subjob(job, sub, max_iterations=24, max_time_ms=0, seed=101, best_scale_hint=0.0, cancel_token=None):
    """Execute one sub-job on the Native C++17 / GPU engine (releases Python GIL inside ctypes)."""
    return pack_native.pack_subjob_native(
        sub,
        margin=job["margin"],
        allow_rotate=bool(job.get("allow_rotate", not job["coherent_rot"])),
        rot_steps=int(job.get("rot_steps", 4)),
        keep_scale=bool(job.get("keep_scale", False)),
        exact_shape=bool(job.get("exact_shape", True)),
        pixel_snap=bool(job.get("pixel_snap", False)),
        tex_w=int(job.get("tex_w", 2048)),
        tex_h=int(job.get("tex_h", 2048)),
        max_iterations=int(max_iterations),
        max_time_ms=int(max_time_ms),
        seed=int(seed),
        best_scale_hint=float(best_scale_hint),
        backend=int(job.get("native_backend", pack_native.BUV_BACKEND_AUTO)),
        cancel_token=cancel_token,
    )


class BETTERUV_OT_quick_pack(bpy.types.Operator):
    """Pack UV islands cleanly into the UV tile, UDIM layout, or free space"""
    bl_idname = "better_uv.quick_pack"
    bl_label = "Quick Pack"
    bl_options = {"REGISTER", "UNDO"}

    _timer = None
    _job = None
    _rng = None
    _total_passes = 24
    _batch_size = 4
    _pass_idx = 0
    _best_scores = None
    _best_pls = None
    _best_orders = None
    _native_thread = None
    _native_cancel = None
    _native_done = False
    _native_failed = False

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    def _run_one_pass_all_subs(self, it):
        job = self._job
        lock_rot = job["coherent_rot"]
        for s_idx, sub in enumerate(job["sub_jobs"]):
            items = sub["items"]
            if not items:
                continue
            cand, h_id, ob, ov, alpha = _next_candidate_config(
                items, it, self._best_orders[s_idx], self._rng, lock_rotation=lock_rot
            )
            sc, pl = _find_pack_for_subjob(job, sub, cand, h_id, ob, ov, alpha, self._best_scores[s_idx], it=it)
            if pl is not None and sc > self._best_scores[s_idx]:
                self._best_scores[s_idx] = sc
                self._best_pls[s_idx] = pl
                self._best_orders[s_idx] = cand

    def _finish_job(self, context):
        job = self._job
        sub_jobs = job["sub_jobs"]
        best_pls = self._best_pls
        if any(pl is None for pl in best_pls):
            self.report({"WARNING"}, "Could not pack UV islands into the available space.")
            return {"CANCELLED"}
        if job.get("small_boost") or job.get("pixel_snap"):
            uv_utils.PROGRESS_STATE.update(context, 0.94, "Finalizing UV layout...")
        out_pls = [_finalize_sub_placements(job, sub, pl) for sub, pl in zip(sub_jobs, best_pls)]

        cov = _write_pack_placements(context, job, out_pls)
        from . import ops_check
        ops_check.refresh_active_overlays(context)
        _redraw_all(context)
        mode_lbl = _format_pack_mode_label(job, out_pls)
        extra = " — long strip limits tile; run Smart Unwrap to auto-split" if job["capped_by_strip"] else ""
        self.report({"INFO"}, f"Packed {len(job['items'])} island(s) ({cov:.1f}% coverage, {mode_lbl}){extra}.")
        return {"FINISHED"}

    def _stop_native_worker(self):
        if self._native_cancel is not None:
            pack_native.request_cancel(self._native_cancel)
        if self._native_thread is not None and self._native_thread.is_alive():
            self._native_thread.join(timeout=1.5)
        self._native_thread = None
        if self._native_cancel is not None:
            pack_native.destroy_cancel_token(self._native_cancel)
            self._native_cancel = None

    def _run_native_all_subs(self, job, cancel_token):
        n_items = len(job["items"])
        n_iters = 24 if n_items <= 80 else (16 if n_items <= 250 else 12)
        time_cap = 2200 if n_items <= 250 else 3800
        for s_idx, sub in enumerate(job["sub_jobs"]):
            if not sub["items"]:
                continue
            sc, pl, _ = _run_native_pack_subjob(
                job, sub, max_iterations=n_iters, max_time_ms=time_cap,
                seed=101 + s_idx * 37, cancel_token=cancel_token,
            )
            if pl is None:
                return False
            self._best_scores[s_idx] = sc
            self._best_pls[s_idx] = pl
        return True

    def _cleanup_modal(self, context):
        self._stop_native_worker()
        if self._timer is not None:
            try:
                context.window_manager.event_timer_remove(self._timer)
            except Exception:
                pass
            self._timer = None
        uv_utils.PROGRESS_STATE.end(context)
        self._job = None

    def invoke(self, context, event):
        uv_utils.PROGRESS_STATE.begin(context, "Quick Pack", "Preparing UV islands...", 0.05, cancellable=True)
        ok, err, job = _prepare_pack_job(context)
        if not ok:
            uv_utils.PROGRESS_STATE.end(context)
            self.report({"WARNING"}, err)
            return {"CANCELLED"}

        n_items = len(job["items"])
        total_faces = sum(len(s) for s in job["snapshot"].values())
        self._job = job
        self._rng = random.Random()
        self._total_passes, self._batch_size = _adaptive_quick_pass_budget(n_items)
        self._pass_idx = 0
        self._best_scores = [0.0] * len(job["sub_jobs"])
        self._best_pls = [None] * len(job["sub_jobs"])
        self._best_orders = [list(range(len(sub["items"]))) for sub in job["sub_jobs"]]
        self._native_thread = None
        self._native_cancel = None
        self._native_done = False
        self._native_failed = False

        if job.get("use_native"):
            if n_items < 30 and total_faces < 4000:
                tok = pack_native.create_cancel_token()
                try:
                    ok_nat = self._run_native_all_subs(job, tok)
                    if ok_nat:
                        return self._finish_job(context)
                    job["use_native"] = False
                finally:
                    pack_native.destroy_cancel_token(tok)
                    if job.get("use_native"):
                        uv_utils.PROGRESS_STATE.end(context)
                        self._job = None
            else:
                self._native_cancel = pack_native.create_cancel_token()

                def _bg():
                    try:
                        ok_n = self._run_native_all_subs(job, self._native_cancel)
                        self._native_failed = not ok_n
                    except Exception:
                        self._native_failed = True
                    finally:
                        self._native_done = True

                self._native_thread = threading.Thread(target=_bg, daemon=True)
                self._native_thread.start()
                uv_utils.PROGRESS_STATE.update(context, 0.25, f"{job['engine_label']}: packing {n_items} islands...")
                self._timer = context.window_manager.event_timer_add(0.02, window=context.window)
                context.window_manager.modal_handler_add(self)
                return {"RUNNING_MODAL"}

        if n_items < 20 and total_faces < 2500:
            try:
                for it in range(self._total_passes):
                    self._run_one_pass_all_subs(it)
                return self._finish_job(context)
            finally:
                uv_utils.PROGRESS_STATE.end(context)
                self._job = None

        uv_utils.PROGRESS_STATE.update(context, 0.12, f"Packing {n_items} islands (0/{self._total_passes})...")
        self._timer = context.window_manager.event_timer_add(0.01, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if context.mode != "EDIT_MESH" or self._job is None:
            self._cleanup_modal(context)
            return {"CANCELLED"}

        if (event.type == "ESC" and event.value == "PRESS") or uv_utils.PROGRESS_STATE.cancel_requested:
            self._cleanup_modal(context)
            self.report({"INFO"}, "Quick Pack cancelled.")
            return {"CANCELLED"}

        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        job = self._job
        if self._native_thread is not None:
            if not self._native_done:
                return {"RUNNING_MODAL"}
            self._stop_native_worker()
            if not self._native_failed:
                res = self._finish_job(context)
                self._cleanup_modal(context)
                return res
            # Seamless fallback to Python engine if native worker returned no valid fit
            job["use_native"] = False
            job["engine_label"] = "Python"

        for _ in range(self._batch_size):
            if self._pass_idx >= self._total_passes:
                break
            self._run_one_pass_all_subs(self._pass_idx)
            self._pass_idx += 1

        if self._pass_idx < self._total_passes:
            frac = 0.12 + 0.80 * (self._pass_idx / max(1, self._total_passes))
            avg_sc = sum(self._best_scores) / max(1, len(self._best_scores))
            stage_txt = (
                f"Packing pass {self._pass_idx}/{self._total_passes} (scale {min(100.0, avg_sc):.0f}%)..."
                if job.get("keep_scale")
                else f"Packing pass {self._pass_idx}/{self._total_passes} ({avg_sc:.1f}%)..."
            )
            uv_utils.PROGRESS_STATE.update(context, frac, stage_txt)
            return {"RUNNING_MODAL"}

        res = self._finish_job(context)
        self._cleanup_modal(context)
        return res

    def execute(self, context):
        ok, err, job = _prepare_pack_job(context)
        if not ok:
            self.report({"WARNING"}, err)
            return {"CANCELLED"}

        self._job = job
        self._rng = random.Random()
        self._total_passes, self._batch_size = _adaptive_quick_pass_budget(len(job["items"]))
        self._best_scores = [0.0] * len(job["sub_jobs"])
        self._best_pls = [None] * len(job["sub_jobs"])
        self._best_orders = [list(range(len(sub["items"]))) for sub in job["sub_jobs"]]

        try:
            if job.get("use_native"):
                tok = pack_native.create_cancel_token()
                try:
                    if self._run_native_all_subs(job, tok):
                        return self._finish_job(context)
                    job["use_native"] = False
                finally:
                    pack_native.destroy_cancel_token(tok)
            for it in range(self._total_passes):
                self._run_one_pass_all_subs(it)
            return self._finish_job(context)
        finally:
            self._job = None


class BETTERUV_OT_smart_pack(bpy.types.Operator):
    """Continuously optimize UV island packing until applied"""
    bl_idname = "better_uv.smart_pack"
    bl_label = "Start Smart Pack"
    bl_options = {"REGISTER", "UNDO"}

    _timer = None
    _job = None
    _best_scores = None
    _best_orders = None
    _best_pls = None
    _rng = None
    _native_thread = None
    _native_cancel = None
    _native_lock = None
    _native_pending_pls = None
    _native_passes = 0
    _native_stop = False

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    def _restore_snapshot(self, context):
        job = self._job
        if not job:
            return
        for name in job.get("obj_names", ()):
            obj = bpy.data.objects.get(name)
            if obj is None or obj.type != "MESH" or obj.mode != "EDIT":
                continue
            bm = bmesh.from_edit_mesh(obj.data)
            bm.faces.ensure_lookup_table()
            uv_layer = bm.loops.layers.uv.verify()
            snap_obj = job["snapshot"].get(obj.name, {})
            n_faces = len(bm.faces)
            for f_idx, uvs in snap_obj.items():
                if 0 <= f_idx < n_faces:
                    face = bm.faces[f_idx]
                    if len(face.loops) == len(uvs):
                        for lp, ouv in zip(face.loops, uvs):
                            lp[uv_layer].uv = ouv.copy()
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        context.scene.better_uv.uv_coverage = PACK_STATE.initial_coverage

    def _cleanup(self, context):
        self._native_stop = True
        if self._native_cancel is not None:
            pack_native.request_cancel(self._native_cancel)
        if self._native_thread is not None and self._native_thread.is_alive():
            self._native_thread.join(timeout=1.5)
        self._native_thread = None
        if self._native_cancel is not None:
            pack_native.destroy_cancel_token(self._native_cancel)
            self._native_cancel = None
        self._native_pending_pls = None
        if self._timer is not None:
            try:
                context.window_manager.event_timer_remove(self._timer)
            except Exception:
                pass
            self._timer = None
        for window in context.window_manager.windows:
            for area in window.screen.areas:
                if area.type in {"IMAGE_EDITOR", "VIEW_3D"}:
                    area.header_text_set(None)
        PACK_STATE.reset()
        from . import ops_check
        ops_check.refresh_active_overlays(context)
        _redraw_all(context)

    def invoke(self, context, event):
        ok, err, job = _prepare_pack_job(context)
        if not ok:
            self.report({"WARNING"}, err)
            return {"CANCELLED"}

        self._job = job
        self._rng = random.Random()
        PACK_STATE.reset()
        PACK_STATE.running = True
        PACK_STATE.island_count = len(job["items"])
        PACK_STATE.capped_by_strip = job["capped_by_strip"]
        PACK_STATE.engine_label = job.get("engine_label", "Python")
        PACK_STATE.initial_coverage = uv_utils.compute_selection_uv_coverage(context, selected_only=False)
        n_sub = len(job["sub_jobs"])
        self._best_scores = [0.0] * n_sub
        self._best_orders = [list(range(len(sub["items"]))) for sub in job["sub_jobs"]]
        self._best_pls = [None] * n_sub
        self._native_thread = None
        self._native_cancel = None
        self._native_lock = threading.Lock()
        self._native_pending_pls = None
        self._native_passes = 0
        self._native_stop = False

        if job.get("use_native"):
            self._native_cancel = pack_native.create_cancel_token()
            best_scales = [0.0] * n_sub
            # Fast initial native pass so user immediately sees first layout
            any_ok = False
            for s_idx, sub in enumerate(job["sub_jobs"]):
                sc0, pl0, st0 = _run_native_pack_subjob(
                    job, sub, max_iterations=8, max_time_ms=450,
                    seed=101 + s_idx * 17, cancel_token=self._native_cancel,
                )
                if pl0 is not None:
                    self._best_scores[s_idx] = sc0
                    best_scales[s_idx] = float(st0.get("best_scale", 0.0)) if st0 else 0.0
                    self._best_pls[s_idx] = _finalize_sub_placements(job, sub, pl0)
                    any_ok = True
            if any_ok and all(pl is not None for pl in self._best_pls):
                PACK_STATE.iteration = 1
                PACK_STATE.improvements = 1
                PACK_STATE.best_coverage = _write_pack_placements(context, job, self._best_pls)

            def _smart_bg():
                batch_no = 1
                while not self._native_stop:
                    batch_improved = False
                    for s_idx, sub in enumerate(job["sub_jobs"]):
                        if self._native_stop:
                            break
                        sc_n, pl_n, st_n = _run_native_pack_subjob(
                            job, sub,
                            max_iterations=16,
                            max_time_ms=260,
                            seed=1000 + batch_no * 97 + s_idx * 31,
                            best_scale_hint=best_scales[s_idx],
                            cancel_token=self._native_cancel,
                        )
                        if pl_n is not None and sc_n > self._best_scores[s_idx] + 0.01:
                            self._best_scores[s_idx] = sc_n
                            if st_n:
                                best_scales[s_idx] = max(best_scales[s_idx], float(st_n.get("best_scale", 0.0)))
                            self._best_pls[s_idx] = _finalize_sub_placements(job, sub, pl_n)
                            batch_improved = True
                    batch_no += 1
                    with self._native_lock:
                        self._native_passes += 16
                        if batch_improved and all(pl is not None for pl in self._best_pls):
                            self._native_pending_pls = list(self._best_pls)

            self._native_thread = threading.Thread(target=_smart_bg, daemon=True)
            self._native_thread.start()
            self._timer = context.window_manager.event_timer_add(0.05, window=context.window)
            context.window_manager.modal_handler_add(self)
            _redraw_all(context)
            return {"RUNNING_MODAL"}

        lock_rot = job["coherent_rot"]
        any_ok = False
        for s_idx, sub in enumerate(job["sub_jobs"]):
            cand0, h0, ob0, ov0, a0 = _next_candidate_config(sub["items"], 0, self._best_orders[s_idx], self._rng, lock_rotation=lock_rot)
            sc0, pl0 = _find_pack_for_subjob(job, sub, cand0, h0, ob0, ov0, a0, 0.0, it=0)
            if pl0 is not None:
                self._best_scores[s_idx] = sc0
                self._best_orders[s_idx] = cand0
                self._best_pls[s_idx] = _finalize_sub_placements(job, sub, pl0)
                any_ok = True

        if any_ok and all(pl is not None for pl in self._best_pls):
            PACK_STATE.iteration = 1
            PACK_STATE.improvements = 1
            PACK_STATE.best_coverage = _write_pack_placements(context, job, self._best_pls)

        self._timer = context.window_manager.event_timer_add(0.03, window=context.window)
        context.window_manager.modal_handler_add(self)
        _redraw_all(context)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if context.mode != "EDIT_MESH" or not PACK_STATE.running:
            self._cleanup(context)
            return {"FINISHED"}

        if PACK_STATE.action == "APPLY":
            cov = PACK_STATE.best_coverage
            iters = PACK_STATE.iteration
            self._cleanup(context)
            self.report({"INFO"}, f"Smart Pack applied ({cov:.2f}% coverage after {iters} passes).")
            return {"FINISHED"}

        if PACK_STATE.action == "CANCEL":
            self._restore_snapshot(context)
            self._cleanup(context)
            self.report({"INFO"}, "Smart Pack cancelled. Original UVs restored.")
            return {"CANCELLED"}

        if event.type in {"RET", "NUMPAD_ENTER"} and event.value == "PRESS":
            cov = PACK_STATE.best_coverage
            iters = PACK_STATE.iteration
            self._cleanup(context)
            self.report({"INFO"}, f"Smart Pack applied ({cov:.2f}% coverage after {iters} passes).")
            return {"FINISHED"}

        if event.type == "ESC" and event.value == "PRESS":
            self._restore_snapshot(context)
            self._cleanup(context)
            self.report({"INFO"}, "Smart Pack cancelled. Original UVs restored.")
            return {"CANCELLED"}

        if event.type == "TIMER":
            job = self._job
            improved = False
            if self._native_thread is not None:
                pending = None
                with self._native_lock:
                    PACK_STATE.iteration = max(1, self._native_passes)
                    if self._native_pending_pls is not None:
                        pending = self._native_pending_pls
                        self._native_pending_pls = None
                if pending is not None:
                    PACK_STATE.improvements += 1
                    PACK_STATE.best_coverage = _write_pack_placements(context, job, pending)
                    improved = True
            else:
                lock_rot = job["coherent_rot"]
                n_items = len(job["items"])
                passes_per_tick = 3 if n_items <= 100 else (2 if n_items <= 250 else 1)
                for _ in range(passes_per_tick):
                    it = PACK_STATE.iteration
                    sub_improved = False
                    for s_idx, sub in enumerate(job["sub_jobs"]):
                        cand, h_id, ob, ov, alpha = _next_candidate_config(
                            sub["items"], it, self._best_orders[s_idx], self._rng, lock_rotation=lock_rot
                        )
                        sc, pl = _find_pack_for_subjob(job, sub, cand, h_id, ob, ov, alpha, self._best_scores[s_idx], it=it)
                        if pl is not None and sc > self._best_scores[s_idx] + 0.02:
                            self._best_scores[s_idx] = sc
                            self._best_orders[s_idx] = cand
                            self._best_pls[s_idx] = _finalize_sub_placements(job, sub, pl)
                            sub_improved = True
                    PACK_STATE.iteration += 1
                    if sub_improved and all(pl is not None for pl in self._best_pls):
                        PACK_STATE.improvements += 1
                        PACK_STATE.best_coverage = _write_pack_placements(context, job, self._best_pls)
                        improved = True

            eng_tag = f" ({PACK_STATE.engine_label})" if PACK_STATE.engine_label else ""
            header_msg = (
                f"Better UV Smart Pack{eng_tag}  |  Pass: {PACK_STATE.iteration}  |  "
                f"Coverage: {PACK_STATE.best_coverage:.2f}% ({PACK_STATE.improvements}x better)  |  "
                f"[Enter] Apply   [Esc] Cancel"
            )
            for window in context.window_manager.windows:
                for area in window.screen.areas:
                    if area.type in {"IMAGE_EDITOR", "VIEW_3D"}:
                        area.header_text_set(header_msg)
                        area.tag_redraw()
            if improved:
                _redraw_all(context)

        return {"PASS_THROUGH"}


class BETTERUV_OT_smart_pack_finish(bpy.types.Operator):
    """Apply or cancel the active continuous Smart Pack session"""
    bl_idname = "better_uv.smart_pack_finish"
    bl_label = "Finish Smart Pack"
    bl_options = {"INTERNAL"}

    apply: bpy.props.BoolProperty(default=True)

    @classmethod
    def description(cls, context, properties):
        if getattr(properties, "apply", True):
            return "Accept and keep the current best Smart Pack UV layout."
        return "Cancel Smart Pack and restore the previous UV layout."

    @classmethod
    def poll(cls, context):
        return PACK_STATE.running

    def execute(self, context):
        PACK_STATE.action = "APPLY" if self.apply else "CANCEL"
        return {"FINISHED"}


class BETTERUV_OT_measure_coverage(bpy.types.Operator):
    """Calculate current UV area coverage percentage"""
    bl_idname = "better_uv.measure_coverage"
    bl_label = "Measure Coverage"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy(ignore_pack=True)

    def execute(self, context):
        cov = uv_utils.compute_selection_uv_coverage(context, selected_only=False)
        context.scene.better_uv.uv_coverage = cov
        self.report({"INFO"}, f"Current UV Coverage: {cov:.2f}%")
        return {"FINISHED"}


CLASSES = (
    BETTERUV_OT_quick_pack,
    BETTERUV_OT_smart_pack,
    BETTERUV_OT_smart_pack_finish,
    BETTERUV_OT_measure_coverage,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    PACK_STATE.reset()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

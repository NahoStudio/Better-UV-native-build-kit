# Better UV - Blender 5.0+ Add-on
# Copyright (c) 2026 Naho Studio. All rights reserved.

import heapq
import json
import math
import time
from collections import deque

import bpy
import bmesh
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from bpy_extras import view3d_utils

try:
    import gpu
    from gpu_extras.batch import batch_for_shader
    _HAS_GPU = True
except ImportError:
    _HAS_GPU = False

from . import ops_check, ops_rectify, ops_unwrap, properties, uv_utils


ISLAND_ID_LAYER_NAME = "better_uv_island_id"
ISLAND_BACKUP_PROP_KEY = "_better_uv_custom_islands"


_UNIT_CORNERS = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))


def _is_face_uv_reset_or_empty(face, uv_layer):
    """
    Return True if `face`'s UV coordinates match Blender's native `UV -> Reset` output
    (unit-square quad, unit-corner triangle, or radius-0.5 centered unit ngon)
    OR a freshly created / zeroed UV map (all corners collapsed / zero area).
    """
    lps = list(face.loops)
    n = len(lps)
    if n < 3:
        return True
    pts = [(lp[uv_layer].uv.x, lp[uv_layer].uv.y) for lp in lps]

    # 1. Collapsed / newly created UV map (all corners collapsed to a single point / true zero area)
    # Use 1e-14 + span check so tiny real unwrapped faces (eyelids, navel, fingertips) NEVER trigger false reset!
    u_span = max(p[0] for p in pts) - min(p[0] for p in pts)
    v_span = max(p[1] for p in pts) - min(p[1] for p in pts)
    if (u_span < 1e-6 and v_span < 1e-6) or abs(uv_utils.face_uv_signed_area(face, uv_layer)) < 1e-14:
        return True

    # 2. Quad or Triangle reset -> every corner sits directly on (0,0), (1,0), (1,1), or (0,1)
    if n in (3, 4):
        tol = 1e-3
        matched = set()
        for px, py in pts:
            hit = None
            for ci, (cx, cy) in enumerate(_UNIT_CORNERS):
                if abs(px - cx) <= tol and abs(py - cy) <= tol:
                    hit = ci
                    break
            if hit is None:
                return False
            matched.add(hit)
        return len(matched) == n

    # 3. Ngon (n >= 5) reset -> regular polygon inscribed in circle center (0.5, 0.5), radius 0.5
    return all(abs(math.hypot(px - 0.5, py - 0.5) - 0.5) <= 2e-3 for px, py in pts)


def _is_persisted_island_uv_valid(bm, uv_layer, face_indices, check_boundary_weld=True):
    """
    Verify that a remembered custom UV island still matches real UVs on the mesh:
      - Returns False if >= 80% of its faces are reset/zeroed (`UV -> Reset` or recreated UVMap).
      - Returns False if >= 65% of its outer manifold boundary edges are now welded in UV space
        to faces OUTSIDE the island (e.g. user ran Blender's native `U -> Unwrap` / `Project from View`).
      - Legitimate UV edits (Move, Scale, Rotate, Pack, Average Scale, Relax, Follow Quads)
        ALWAYS return True!
    """
    if not face_indices:
        return False
    bm.faces.ensure_lookup_table()
    n_f = len(bm.faces)
    faces = [bm.faces[fi] for fi in face_indices if 0 <= fi < n_f]
    if not faces:
        return False

    reset_cnt = sum(1 for f in faces if _is_face_uv_reset_or_empty(f, uv_layer))
    if reset_cnt >= max(1, int(math.ceil(len(faces) * 0.80))):
        return False

    if check_boundary_weld:
        fset = set(faces)
        eps2 = uv_utils.UV_EPS * uv_utils.UV_EPS
        outer_manifold = 0
        welded_outside = 0
        seen_e = set()
        for f in faces:
            for lp in f.loops:
                e = lp.edge
                if e in seen_e:
                    continue
                if len(e.link_faces) != 2:
                    continue
                other_f = e.link_faces[1] if e.link_faces[0] == f else e.link_faces[0]
                if other_f in fset:
                    continue
                seen_e.add(e)
                outer_manifold += 1
                au0 = lp[uv_layer].uv
                au1 = lp.link_loop_next[uv_layer].uv
                va0 = lp.vert
                va1 = lp.link_loop_next.vert
                for olp in other_f.loops:
                    if olp.edge != e:
                        continue
                    bu0 = olp[uv_layer].uv
                    bu1 = olp.link_loop_next[uv_layer].uv
                    vb0 = olp.vert
                    vb1 = olp.link_loop_next.vert
                    if (
                        (va0 == vb0 and va1 == vb1 and (au0 - bu0).length_squared < eps2 and (au1 - bu1).length_squared < eps2)
                        or (va0 == vb1 and va1 == vb0 and (au0 - bu1).length_squared < eps2 and (au1 - bu0).length_squared < eps2)
                    ):
                        welded_outside += 1
                    break
        if outer_manifold >= 3 and welded_outside >= outer_manifold * 0.65:
            return False

    return True


def _compute_uv_boxes_for_faces(bm, uv_layer, face_indices):
    """Compute live UV bounding boxes [(u0, v0, u1, v1), ...] for UV-connected sub-islands inside `face_indices`."""
    if not face_indices:
        return []
    bm.faces.ensure_lookup_table()
    n_f = len(bm.faces)
    fset = {bm.faces[i] for i in face_indices if 0 <= i < n_f}
    if not fset:
        return []

    edge_loops = {}
    for f in fset:
        for lp in f.loops:
            edge_loops.setdefault(lp.edge, []).append(lp)

    face_adj = {f: [] for f in fset}
    eps2 = uv_utils.UV_EPS * uv_utils.UV_EPS
    for loops in edge_loops.values():
        n = len(loops)
        if n < 2:
            continue
        for i in range(n):
            a = loops[i]
            au0, au1 = a[uv_layer].uv, a.link_loop_next[uv_layer].uv
            va0, va1 = a.vert, a.link_loop_next.vert
            for j in range(i + 1, n):
                b = loops[j]
                if a.face == b.face:
                    continue
                bu0, bu1 = b[uv_layer].uv, b.link_loop_next[uv_layer].uv
                vb0, vb1 = b.vert, b.link_loop_next.vert
                if (
                    (va0 == vb0 and va1 == vb1 and (au0 - bu0).length_squared < eps2 and (au1 - bu1).length_squared < eps2)
                    or (va0 == vb1 and va1 == vb0 and (au0 - bu1).length_squared < eps2 and (au1 - bu0).length_squared < eps2)
                ):
                    face_adj[a.face].append(b.face)
                    face_adj[b.face].append(a.face)

    boxes = []
    vis = set()
    for f in fset:
        if f in vis:
            continue
        sub = []
        q = deque([f])
        vis.add(f)
        while q:
            cur = q.popleft()
            sub.append(cur)
            for nb in face_adj[cur]:
                if nb not in vis:
                    vis.add(nb)
                    q.append(nb)
        min_u, min_v, max_u, max_v = uv_utils.island_uv_bounds(sub, uv_layer)
        if (max_u - min_u) > 1e-6 or (max_v - min_v) > 1e-6:
            boxes.append((min_u, min_v, max_u, max_v))
    return boxes


def clear_persisted_islands_on_faces(obj, bm, face_indices=None):
    """Clear persisted custom island tags on `face_indices` (or ALL faces if `face_indices is None`)."""
    mesh_data = getattr(obj, "data", None)
    if mesh_data is None:
        return

    faces_layers = getattr(getattr(bm, "faces", None), "layers", None)
    int_layers = getattr(faces_layers, "int", None)
    isl_layer = int_layers.get(ISLAND_ID_LAYER_NAME) if int_layers is not None else None

    if face_indices is None:
        if isl_layer is not None:
            for f in bm.faces:
                f[isl_layer] = 0
        try:
            if ISLAND_BACKUP_PROP_KEY in mesh_data:
                del mesh_data[ISLAND_BACKUP_PROP_KEY]
        except Exception:
            pass
        return

    bm.faces.index_update()
    bm.faces.ensure_lookup_table()
    fset = set(face_indices)
    if isl_layer is not None:
        for fi in fset:
            if 0 <= fi < len(bm.faces):
                bm.faces[fi][isl_layer] = 0

    try:
        if ISLAND_BACKUP_PROP_KEY in mesh_data:
            raw = json.loads(mesh_data[ISLAND_BACKUP_PROP_KEY])
            if raw.get("face_count") == len(bm.faces):
                new_isls = []
                for flist in raw.get("islands", []):
                    rem = [fi for fi in flist if fi not in fset]
                    if rem:
                        new_isls.append(rem)
                if new_isls:
                    mesh_data[ISLAND_BACKUP_PROP_KEY] = json.dumps({
                        "face_count": len(bm.faces),
                        "islands": new_isls,
                    })
                else:
                    del mesh_data[ISLAND_BACKUP_PROP_KEY]
            else:
                del mesh_data[ISLAND_BACKUP_PROP_KEY]
    except Exception:
        pass


class _CustomUnwrapState:
    """Shared live state between modal Select/Edges Unwrap and the sidebar UI."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.running = False
        self.mode = "SELECT"          # "SELECT" or "EDGES"
        self.symmetrize_live = False  # Live symmetry toggle (OFF by default!)
        self.action = None            # None, "CREATE_ISLAND", "FLIP_SIDE", "TOGGLE_SYMMETRY", "ACCEPT_ALL", "MODE_SELECT", "MODE_EDGES"
        self.selected_face_count = 0
        self.selected_edge_count = 0
        self.enclosed_face_count = 0
        self.enclosed_alt_count = 0
        self.can_flip_last = False
        self.accepted_count = 0
        self.handle_3d = None


BRUSH_STATE = _CustomUnwrapState()


def _find_view3d_region_under_mouse(context, mouse_x, mouse_y):
    """
    Return (window, area, window_region, rv3d) ONLY when (mouse_x, mouse_y) is directly
    over an uncovered 3D Viewport canvas!
    Checks ALL overlay regions (UI N-panel, TOOLS T-panel, HEADER, TOOL_HEADER, HUD, etc.)
    FIRST so sidebar buttons ALWAYS receive clicks cleanly even with Region Overlap enabled!
    """
    wm = getattr(context, "window_manager", None)
    if not wm:
        return None, None, None, None
    win = getattr(context, "window", None)
    windows = [win] if win else list(wm.windows)
    for w in windows:
        for area in w.screen.areas:
            if area.type != "VIEW_3D":
                continue
            if not (
                area.x <= mouse_x <= area.x + area.width
                and area.y <= mouse_y <= area.y + area.height
            ):
                continue

            hit_win_region = None
            for region in area.regions:
                if region.type == "WINDOW":
                    if (
                        region.x <= mouse_x <= region.x + region.width
                        and region.y <= mouse_y <= region.y + region.height
                    ):
                        hit_win_region = region
                elif region.width > 1 and region.height > 1:
                    if (
                        region.x <= mouse_x <= region.x + region.width
                        and region.y <= mouse_y <= region.y + region.height
                    ):
                        return None, None, None, None

            if hit_win_region is not None:
                rv3d = area.spaces.active.region_3d if area.spaces.active else None
                return w, area, hit_win_region, rv3d
    return None, None, None, None


def _find_any_view3d_override(context):
    """Find a valid (window, area, region) for VIEW_3D so bpy.ops.uv.unwrap() never fails on TIMER events."""
    wm = getattr(context, "window_manager", None)
    if not wm:
        return None
    win = getattr(context, "window", None)
    windows = [win] if win else list(wm.windows)
    for w in windows:
        for area in w.screen.areas:
            if area.type == "VIEW_3D":
                for region in area.regions:
                    if region.type == "WINDOW":
                        return {"window": w, "area": area, "region": region}
    return None


def _redraw_all(context):
    wm = getattr(context, "window_manager", None)
    if not wm:
        return
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type in {"IMAGE_EDITOR", "VIEW_3D"}:
                area.tag_redraw()


def _point_to_seg_dist_2d(px, py, ax, ay, bx, by):
    dx = bx - ax
    dy = by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-10:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _build_visible_face_bvh(bm):
    """
    Build a BVHTree from ONLY visible triangulated faces so hidden faces NEVER block clicks
    and BVH holds zero live pointers into BMesh!
    Returns (bvh_tree, tri_to_face_idx).
    """
    bm.verts.index_update()
    bm.faces.index_update()
    verts = [v.co.copy() for v in bm.verts]
    tris = []
    tri_to_face = []

    if hasattr(bm, "calc_loop_triangles"):
        for tri_loops in bm.calc_loop_triangles():
            f = tri_loops[0].face
            if f.hide:
                continue
            tris.append((tri_loops[0].vert.index, tri_loops[1].vert.index, tri_loops[2].vert.index))
            tri_to_face.append(f.index)
    else:
        for f in bm.faces:
            if f.hide or len(f.verts) < 3:
                continue
            v0 = f.verts[0].index
            for i in range(1, len(f.verts) - 1):
                tris.append((v0, f.verts[i].index, f.verts[i + 1].index))
                tri_to_face.append(f.index)

    if not tris:
        return None, []
    return BVHTree.FromPolygons(verts, tris), tri_to_face


def _quad_loop_next_edge(e_in, v):
    """
    Return the strict topological quad-loop continuation edge of `e_in` through vertex `v`,
    or None if `v` is a pole / corner / boundary end where no unique quad-loop continuation exists.
      - Interior edge (2 visible faces f0, f1): unique visible edge at `v` sharing NEITHER f0 NOR f1
        (for a regular 4-valence quad vertex, this is exact 100% of the time!).
      - Boundary edge (1 visible face f0): unique other boundary edge at `v`.
    """
    vis_in_faces = [f for f in e_in.link_faces if not f.hide]
    cand_edges = [e for e in v.link_edges if e != e_in and not e.hide]
    if not cand_edges:
        return None

    if len(vis_in_faces) == 1:
        b_cands = [e for e in cand_edges if sum(1 for f in e.link_faces if not f.hide) == 1]
        return b_cands[0] if len(b_cands) == 1 else None

    if len(vis_in_faces) == 2:
        in_fset = set(vis_in_faces)
        opp_cands = [e for e in cand_edges if not any(f in in_fset for f in e.link_faces if not f.hide)]
        return opp_cands[0] if len(opp_cands) == 1 else None

    return None


def _trace_quad_edge_loop(bm, start_edge_idx, stop_edge_indices=None, max_steps=1000):
    """
    Trace the full strict 1-edge-wide topological quad edge loop through `start_edge_idx`
    in both directions (stops cleanly at poles, corners, or open ends — NEVER selects faces!).
    Returns a list of edge indices.
    """
    bm.edges.index_update()
    bm.edges.ensure_lookup_table()
    if start_edge_idx < 0 or start_edge_idx >= len(bm.edges):
        return []
    start_e = bm.edges[start_edge_idx]
    if start_e.hide:
        return []

    stop_set = set(stop_edge_indices) if stop_edge_indices else set()
    loop_idxs = [start_e.index]
    seen = {start_e}

    for v_init in (start_e.verts[0], start_e.verts[1]):
        cur_e = start_e
        cur_v = v_init
        for _ in range(max_steps):
            nxt = _quad_loop_next_edge(cur_e, cur_v)
            if nxt is None or nxt in seen:
                break
            seen.add(nxt)
            loop_idxs.append(nxt.index)
            if nxt.index in stop_set:
                break
            cur_v = nxt.verts[1] if nxt.verts[0] == cur_v else nxt.verts[0]
            cur_e = nxt

    return loop_idxs


def _find_line_following_edge_path(bm, matrix_world, start_edge_idx, target_edge_idx, max_expansions=6000):
    """
    Find the cleanest 1-edge-wide line connecting `start_edge_idx` to `target_edge_idx`,
    STRICTLY following quad edge loops & straightest flow (ZERO zig-zags, ZERO rectangle detours!):
      1. Direct adjacency fast path: if `start_e` and `target_e` already share a vertex, return
         `[start_edge_idx, target_edge_idx]` immediately (NEVER wraps around a rectangle!).
      2. Quad-loop fast path: checks BOTH directions along the topological quad edge loop from
         `start_e`; returns the shorter loop arc unless it wraps > 2.1x chord distance (U-turn pole).
      3. Local-scale turn-penalized quad-flow Dijkstra:
           - Step 0 leaving `start_e`: ZERO corner/U-turn penalty so you can turn freely in ANY
             direction from your anchor edge (even across acute 35°-55° sheared organic quads!).
           - Subsequent steps: follows topological quad loops (and straightest edge through 3/5-poles)
             with a local-scale corner penalty that strictly eliminates stair-step zig-zags while
             NEVER exceeding a 2-edge detour around a rectangle!
           - Forbids looping back through `start_e`'s vertices so closed detour boxes are impossible.
    """
    bm.edges.index_update()
    bm.edges.ensure_lookup_table()
    n_e = len(bm.edges)
    if target_edge_idx < 0 or target_edge_idx >= n_e or bm.edges[target_edge_idx].hide:
        return []
    if start_edge_idx is None or start_edge_idx < 0 or start_edge_idx >= n_e or bm.edges[start_edge_idx].hide:
        return [target_edge_idx]
    if start_edge_idx == target_edge_idx:
        return [start_edge_idx]

    start_e = bm.edges[start_edge_idx]
    target_e = bm.edges[target_edge_idx]
    start_verts = (start_e.verts[0], start_e.verts[1])
    target_verts = (target_e.verts[0], target_e.verts[1])

    # 1. Direct vertex adjacency: edges already touch at a shared vertex -> direct 2-edge corner!
    if (start_verts[0] in target_verts) or (start_verts[1] in target_verts):
        return [start_edge_idx, target_edge_idx]

    wpos_cache = {}

    def wpos(v):
        p = wpos_cache.get(v)
        if p is None:
            p = matrix_world @ v.co
            wpos_cache[v] = p
        return p

    base_len = max((wpos(start_verts[1]) - wpos(start_verts[0])).length, 1e-4)
    chord_dist = min(
        (wpos(sv) - wpos(tv)).length
        for sv in start_verts
        for tv in target_verts
    )

    # 2. Exact topological quad-loop check in both directions (pick shorter arc, reject huge U-turn wraps!)
    best_loop_path = None
    best_loop_len = float("inf")
    for v_init in start_verts:
        cur_e = start_e
        cur_v = v_init
        path = [start_e.index]
        seen = {start_e}
        acc_len = 0.0
        for _ in range(512):
            nxt = _quad_loop_next_edge(cur_e, cur_v)
            if nxt is None or nxt in seen:
                break
            seen.add(nxt)
            path.append(nxt.index)
            acc_len += (wpos(nxt.verts[1]) - wpos(nxt.verts[0])).length
            if nxt == target_e:
                if acc_len < best_loop_len:
                    best_loop_len = acc_len
                    best_loop_path = path
                break
            cur_v = nxt.verts[1] if nxt.verts[0] == cur_v else nxt.verts[0]
            cur_e = nxt

    if best_loop_path is not None:
        if len(best_loop_path) <= 4 or best_loop_len <= max(chord_dist * 2.1, base_len * 3.5):
            return best_loop_path

    # 3. Local-scale quad-flow Dijkstra (clean L-turns, zero zig-zags, zero sheared-quad rectangle detours!)
    start_v_set = {start_verts[0], start_verts[1]}
    dist = {}
    prev = {}
    pq = []
    tie = 0

    for v_end in start_verts:
        st = (start_e, v_end)
        dist[st] = 0.0
        tie += 1
        heapq.heappush(pq, (0.0, tie, start_e, v_end))

    end_state = None
    expansions = 0

    while pq and expansions < max_expansions:
        d, _, e_in, v = heapq.heappop(pq)
        st = (e_in, v)
        if d > dist.get(st, float("inf")):
            continue
        if e_in == target_e:
            end_state = st
            break

        expansions += 1
        v_prev = e_in.verts[1] if e_in.verts[0] == v else e_in.verts[0]
        pv = wpos(v)
        din = pv - wpos(v_prev)
        din_len = din.length
        din_hat = (din / din_len) if din_len > 1e-9 else Vector((1.0, 0.0, 0.0))

        is_anchor_step = (e_in == start_e)
        loop_cont = None if is_anchor_step else _quad_loop_next_edge(e_in, v)

        # At 3/5-valence poles where topological quad-loop continuation is undefined,
        # treat the straightest outgoing edge (`cos_a >= 0.80`) as a natural straight continuation!
        pole_straight = None
        if (not is_anchor_step) and (loop_cont is None):
            best_c = 0.80
            for cand_e in v.link_edges:
                if cand_e == e_in or cand_e.hide:
                    continue
                vn = cand_e.verts[1] if cand_e.verts[0] == v else cand_e.verts[0]
                dc = wpos(vn) - pv
                cl = dc.length
                if cl > 1e-9:
                    cc = din_hat.dot(dc / cl)
                    if cc > best_c:
                        best_c = cc
                        pole_straight = cand_e

        for e_out in v.link_edges:
            if e_out == e_in or e_out.hide:
                continue
            v_next = e_out.verts[1] if e_out.verts[0] == v else e_out.verts[0]
            # Never loop back into `start_e`'s endpoints (prevents closed rectangle detours around anchor!)
            if v_next in start_v_set:
                continue
            dout = wpos(v_next) - pv
            elen = dout.length
            if elen < 1e-9:
                continue
            dout_hat = dout / elen
            cos_a = max(-1.0, min(1.0, din_hat.dot(dout_hat)))

            if is_anchor_step:
                # Leaving the anchor edge: allow turning freely in ANY direction (even acute 35°-55° sheared quads!)
                step_cost = elen * (1.0 + 0.08 * (1.0 - cos_a))
            elif e_out == loop_cont or e_out == pole_straight:
                step_cost = elen * (1.0 + 0.12 * (1.0 - cos_a))
            else:
                # Local-scale corner penalty: strictly prevents stair-step zig-zags while NEVER forcing
                # a multi-edge rectangle detour on sheared organic quads or dense-to-coarse transitions!
                local_len = 0.5 * (din_len + elen) if din_len > 1e-9 else elen
                corner_pen = local_len * 0.45
                hairpin_extra = (elen * 0.80) if cos_a < -0.96 else 0.0
                step_cost = elen * (1.0 + 0.35 * (1.0 - cos_a)) + corner_pen + hairpin_extra

            nd = d + step_cost
            nst = (e_out, v_next)
            if nd < dist.get(nst, float("inf")):
                dist[nst] = nd
                prev[nst] = st
                tie += 1
                heapq.heappush(pq, (nd, tie, e_out, v_next))

    if end_state is None:
        return [target_edge_idx]

    path = []
    cur = end_state
    while cur in prev:
        path.append(cur[0].index)
        cur = prev[cur]
    path.append(cur[0].index)
    path.reverse()
    return path


def _trace_created_line_segment(bm, edge_pool, start_eidx):
    """
    Trace the full continuous 1-edge-wide created line segment containing `start_eidx`
    strictly within `edge_pool` (either yellow drawn edges or green island border/slit edges):
      - Walks outward in both directions through degree-2 vertices inside `edge_pool`.
      - Stops cleanly at endpoints (degree 1) AND T-junctions/crossroads (degree >= 3)
        where another created line meets it (e.g. armpit/hip junctions on a torso).
      - On a closed ring/circle with no T-junctions (e.g. neck, wrist, breast circle),
        traces the entire closed loop cleanly!
    """
    if not edge_pool or start_eidx not in edge_pool:
        return set()
    bm.edges.ensure_lookup_table()
    n_e = len(bm.edges)
    if start_eidx < 0 or start_eidx >= n_e or bm.edges[start_eidx].hide:
        return set()

    v_to_e = {}
    for ei in edge_pool:
        if 0 <= ei < n_e and not bm.edges[ei].hide:
            e = bm.edges[ei]
            v_to_e.setdefault(e.verts[0], []).append(ei)
            v_to_e.setdefault(e.verts[1], []).append(ei)

    segment = {start_eidx}
    start_e = bm.edges[start_eidx]

    for v_init in (start_e.verts[0], start_e.verts[1]):
        cur_eidx = start_eidx
        cur_v = v_init
        guard = 0
        limit = len(edge_pool) + 2
        while guard < limit:
            guard += 1
            inc = v_to_e.get(cur_v)
            if not inc or len(inc) != 2:
                break
            nxt_eidx = inc[1] if inc[0] == cur_eidx else inc[0]
            if nxt_eidx in segment:
                break
            segment.add(nxt_eidx)
            nxt_e = bm.edges[nxt_eidx]
            cur_v = nxt_e.verts[1] if nxt_e.verts[0] == cur_v else nxt_e.verts[0]
            cur_eidx = nxt_eidx

    return segment


def _can_unwrap_cleanly_without_new_cuts(bm, matrix_world, face_indices, kept_slits=None):
    """
    Return True if `face_indices` (using ONLY `kept_slits` as internal seams) can unwrap cleanly
    without the solver having to invent a brand-new automatic seam on a closed solid or 360° tube.
    """
    if not face_indices:
        return False
    bm.edges.index_update()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    kept_slits = set(kept_slits) if kept_slits else set()

    comp_lists = _split_face_indices_connected(bm, face_indices, include_hidden=False)
    if not comp_lists:
        return False

    for fidxs in comp_lists:
        comp_faces = [bm.faces[i] for i in fidxs]
        comp_edges = {e for f in comp_faces for e in f.edges}
        comp_slits = {e for e in comp_edges if e.index in kept_slits}
        sc = ops_unwrap._ShellContext(comp_faces, matrix_world, seam_side_sign=1.0)

        if not comp_slits:
            is_flat, _ = sc.should_planar_project_chart(comp_faces)
            if is_flat:
                continue

        _, _, _, _, chi, B = sc.analyze_chart(comp_faces, comp_slits)
        if B == 0:
            # Closed solid with 0 open boundaries and 0 slits -> needs cuts
            return False
        if chi == 1:
            # Exact topological disk (g = 0, single topological boundary, incl. 360° cylinder opened by a slit!)
            continue
        # Multi-hole open shell (`chi <= 0`): front-facing / hemispherical masks (`avg_cos >= 0.32`)
        # unwrap cleanly without adding cuts; 360° tubes (`avg_cos < 0.32`) require a slit cut!
        if chi <= 0:
            tot_a = 0.0
            avg_n = Vector((0.0, 0.0, 0.0))
            for f in comp_faces:
                a = max(sc.face_areas.get(f, 0.0), 1e-10)
                avg_n += sc.face_normals[f] * a
                tot_a += a
            if tot_a > 1e-10 and (avg_n.length / tot_a) >= 0.32:
                continue
        return False
    return True


def _extract_edges_segments_world(bm, matrix_world, edge_indices, normal_offset=0.0):
    """
    Return exact world-space line endpoints [p0, p1, ...] directly on the true mesh edges.
    Uses 0 world-space normal offset so consecutive segments meet seamlessly with ZERO gaps
    and never float off small or zoomed-in geometry; depth separation is handled in view space.
    """
    if not edge_indices:
        return []
    bm.edges.ensure_lookup_table()
    n_e = len(bm.edges)
    verts_out = []

    for ei in edge_indices:
        if ei < 0 or ei >= n_e:
            continue
        e = bm.edges[ei]
        if e.hide:
            continue
        p0 = matrix_world @ e.verts[0].co
        p1 = matrix_world @ e.verts[1].co
        verts_out.append((p0.x, p0.y, p0.z))
        verts_out.append((p1.x, p1.y, p1.z))
    return verts_out


def _boxes_overlap_with_margin(a, b, margin):
    """Return True if 2D boxes a=(u0,v0,u1,v1) and b=(u0,v0,u1,v1) overlap or come closer than `margin`."""
    eps = 1e-6
    return not (
        a[2] + margin <= b[0] + eps
        or b[2] + margin <= a[0] + eps
        or a[3] + margin <= b[1] + eps
        or b[3] + margin <= a[1] + eps
    )


def _find_non_overlapping_uv_spot(w, h, occupied_boxes, margin=0.025, preferred_anchor=None):
    """
    Find a guaranteed ZERO-OVERLAP bottom-left UV position (u, v) for an island of size (w, h)
    against all `occupied_boxes` = [(u0, v0, u1, v1), ...] with at least `margin` clearance.
    """
    w = max(w, 1e-5)
    h = max(h, 1e-5)
    start_pad = 0.02

    def is_free(u, v):
        cand = (u, v, u + w, v + h)
        return all(not _boxes_overlap_with_margin(cand, b, margin) for b in occupied_boxes)

    if preferred_anchor is not None:
        pu, pv = preferred_anchor
        if pu >= 0.0 and pv >= 0.0 and is_free(pu, pv):
            return pu, pv

    if not occupied_boxes:
        return start_pad, start_pad

    cand_pts = [(start_pad, start_pad)]
    for b in occupied_boxes:
        cand_pts.append((b[2] + margin, b[1]))
        cand_pts.append((b[0], b[3] + margin))
        cand_pts.append((start_pad, b[3] + margin))
        cand_pts.append((b[2] + margin, start_pad))

    xs = sorted({start_pad} | {b[0] for b in occupied_boxes} | {b[2] + margin for b in occupied_boxes})
    ys = sorted({start_pad} | {b[1] for b in occupied_boxes} | {b[3] + margin for b in occupied_boxes})
    if len(xs) * len(ys) <= 256:
        for ux in xs:
            for vy in ys:
                cand_pts.append((ux, vy))

    best_spot = None
    best_score = None
    seen = set()

    for u, v in cand_pts:
        if u < 0.0 or v < 0.0:
            continue
        k = (round(u, 5), round(v, 5))
        if k in seen:
            continue
        seen.add(k)
        if not is_free(u, v):
            continue
        u1 = u + w
        v1 = v + h
        in_tile = 0 if (u1 <= 1.0 - start_pad * 0.5 and v1 <= 1.0 - start_pad * 0.5) else 1
        span = max(u1, v1)
        score = (in_tile, round(span, 4), round(v, 4), round(u, 4))
        if best_score is None or score < best_score:
            best_score = score
            best_spot = (u, v)

    if best_spot is not None:
        return best_spot

    max_v = max(b[3] for b in occupied_boxes)
    return start_pad, max_v + margin


def _split_face_indices_connected(bm, face_indices, include_hidden=False, barrier_edge_indices=None):
    """
    Split a set of face indices in `bm` into 3D edge-connected components (returned as lists of face indices).
    When `barrier_edge_indices` is provided, NEVER crosses those seam edges — so accumulating cuts
    (e.g. Left Flank + Right Flank + Shoulders + Crotch, or touching symmetric loops) automatically
    splits cleanly into separate islands the exact moment they separate!
    """
    bm.faces.ensure_lookup_table()
    n_f = len(bm.faces)
    target_faces = [
        bm.faces[i] for i in face_indices
        if 0 <= i < n_f and (include_hidden or not bm.faces[i].hide)
    ]
    if not target_faces:
        return []
    barriers = set(barrier_edge_indices) if barrier_edge_indices else None
    if barriers:
        bm.edges.index_update()
    target_set = set(target_faces)
    visited = set()
    comps = []
    for f in target_faces:
        if f in visited:
            continue
        comp_idxs = []
        q = deque([f])
        visited.add(f)
        while q:
            cur = q.popleft()
            comp_idxs.append(cur.index)
            for e in cur.edges:
                if barriers and e.index in barriers:
                    continue
                for nb in e.link_faces:
                    if nb in target_set and nb not in visited:
                        visited.add(nb)
                        q.append(nb)
        comps.append(comp_idxs)
    return comps


def _filter_internal_slit_edges(bm, face_indices, candidate_edge_indices):
    """Return subset of `candidate_edge_indices` that lie strictly INTERNAL to `face_indices` (both sides inside)."""
    if not face_indices or not candidate_edge_indices:
        return set()
    bm.edges.index_update()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    n_e = len(bm.edges)
    n_f = len(bm.faces)
    fset = {bm.faces[i] for i in face_indices if 0 <= i < n_f}
    out = set()
    for ei in candidate_edge_indices:
        if 0 <= ei < n_e:
            e = bm.edges[ei]
            if sum(1 for nf in e.link_faces if nf in fset) >= 2:
                out.add(ei)
    return out


def _is_edge_uv_split_between_faces(edge, f0, f1, uv_layer):
    """Return True if manifold `edge` has disconnected (split/seam) UV coordinates between `f0` and `f1`."""
    if uv_layer is None:
        return False
    lp0 = None
    for lp in f0.loops:
        if lp.edge == edge:
            lp0 = lp
            break
    lp1 = None
    for lp in f1.loops:
        if lp.edge == edge:
            lp1 = lp
            break
    if lp0 is None or lp1 is None:
        return False
    eps2 = uv_utils.UV_EPS * uv_utils.UV_EPS
    au0, au1 = lp0[uv_layer].uv, lp0.link_loop_next[uv_layer].uv
    va0, va1 = lp0.vert, lp0.link_loop_next.vert
    bu0, bu1 = lp1[uv_layer].uv, lp1.link_loop_next[uv_layer].uv
    vb0, vb1 = lp1.vert, lp1.link_loop_next.vert
    welded = (
        (va0 == vb0 and va1 == vb1 and (au0 - bu0).length_squared < eps2 and (au1 - bu1).length_squared < eps2)
        or (va0 == vb1 and va1 == vb0 and (au0 - bu1).length_squared < eps2 and (au1 - bu0).length_squared < eps2)
    )
    return not welded


def _collect_internal_uv_split_edges(bm, uv_layer, face_indices):
    """Return set of edge indices inside `face_indices` that are split (unwelded) in UV space (e.g. centerline slit cuts)."""
    if uv_layer is None or not face_indices:
        return set()
    bm.edges.index_update()
    bm.faces.ensure_lookup_table()
    n_f = len(bm.faces)
    fset = {bm.faces[i] for i in face_indices if 0 <= i < n_f}
    if not fset:
        return set()
    split_edges = set()
    seen = set()
    for f in fset:
        for e in f.edges:
            if e in seen:
                continue
            seen.add(e)
            in_fs = [nf for nf in e.link_faces if nf in fset]
            if len(in_fs) == 2 and _is_edge_uv_split_between_faces(e, in_fs[0], in_fs[1], uv_layer):
                split_edges.add(e.index)
    return split_edges


def _extract_boundary_segments_world(bm, matrix_world, face_indices, include_uv_splits=False, explicit_slits=None):
    """
    Return flat list of world-space line endpoints [p0, p1, ...] for the TRUE UV rim of `face_indices`.
      - Evaluates membership against ALL faces of the island (including temporarily hidden ones) so hiding
        part of an existing island NEVER draws a fake green border along the hide cut!
      - When `include_uv_splits=True` (for accepted unwrapped islands), ALSO draws ALL explicit user
        slit cuts (`explicit_slits`) AND internal UV-split seam edges so created green lines NEVER vanish!
    """
    if not face_indices:
        return []
    bm.faces.ensure_lookup_table()
    if explicit_slits:
        bm.edges.index_update()
    n_f = len(bm.faces)
    fset = {bm.faces[i] for i in face_indices if 0 <= i < n_f}
    if not fset:
        return []

    uv_layer = bm.loops.layers.uv.active if include_uv_splits else None
    slit_set = set(explicit_slits) if explicit_slits else None
    verts_out = []
    seen_edges = set()

    for f in fset:
        for e in f.edges:
            if e in seen_edges or e.hide:
                continue
            in_fs = [nf for nf in e.link_faces if nf in fset]
            is_border = (len(in_fs) == 1)
            if (not is_border) and include_uv_splits and len(in_fs) == 2:
                is_border = (bool(slit_set) and e.index in slit_set) or _is_edge_uv_split_between_faces(e, in_fs[0], in_fs[1], uv_layer)
            if is_border:
                seen_edges.add(e)
                p0 = matrix_world @ e.verts[0].co
                p1 = matrix_world @ e.verts[1].co
                verts_out.append((p0.x, p0.y, p0.z))
                verts_out.append((p1.x, p1.y, p1.z))
    return verts_out


def _extract_face_triangles_world(bm, matrix_world, face_indices):
    """Return flat list of world-space triangle vertices [p0, p1, p2, ...] for translucent GPU fill preview."""
    if not face_indices:
        return []
    bm.faces.ensure_lookup_table()
    n_f = len(bm.faces)
    tris_out = []

    for fi in face_indices:
        if fi < 0 or fi >= n_f:
            continue
        f = bm.faces[fi]
        if f.hide or len(f.verts) < 3:
            continue
        pts = [matrix_world @ v.co for v in f.verts]
        p0 = pts[0]
        for i in range(1, len(pts) - 1):
            p1 = pts[i]
            p2 = pts[i + 1]
            tris_out.append((p0.x, p0.y, p0.z))
            tris_out.append((p1.x, p1.y, p1.z))
            tris_out.append((p2.x, p2.y, p2.z))
    return tris_out


def _detect_enclosed_regions_with_slits(
    bm,
    matrix_world,
    sel_edge_indices,
    accepted_faces_set=None,
    accepted_boundary_edge_indices=None,
    face_mirror_map=None,
):
    """
    Detect enclosed face region(s) bounded by `sel_edge_indices` COMBINED with:
      - `accepted_boundary_edge_indices` (green borders of already-created UV islands)
      - real open mesh boundaries (e.g. open neck bottom, open eye sockets)

    Handles ALL 3 topological cases cleanly:
      1. Closed loop(s) splitting the mesh (or splitting an unaccepted area between green borders):
         - Picks enclosed unaccepted region(s); if 2+ separate closed loops each enclose their own
           unaccepted pocket, combines ALL of them so every shape is created!
         - If Live Symmetry (`face_mirror_map`) is ON, pairs symmetric halves cleanly:
           * If user drew an outer symmetric loop -> merges seamlessly (0 center seam).
           * If user drew ONLY a centerline cut along the symmetry plane splitting Left/Right ->
             preserves the centerline edges as temporary unwrap seams!
      2. Complete Slit / Seam Cut on a topological ring/cylinder/scalp+neck (e.g. cutting along the
         centerline from the forehead green border over the top/back of the head to the open neck rim):
         - Flood-fill produces 1 unaccepted region where the yellow line lies inside it (`in_cnt == 2`).
         - Verified with a strict ZERO dead-end check (`v_deg >= 2` in `reg_wall_edges` for EVERY vertex
           of `slit_edges`, plus anchored on a green UV border or open mesh rim).
         - Returns the region TOGETHER WITH its exact `slit_edges` so `_unwrap_custom_patch` unfolds
           the cylinder cleanly open right along the user's yellow line (0 permanent seams)!
      3. Incomplete / half-drawn chain with any floating dead-end vertex -> returns `([], {})`.

    Returns `(candidates_list, slit_map)` where `slit_map` maps `frozenset(fidxs) -> set[edge_idx]`.
    """
    if not sel_edge_indices:
        return [], {}

    bm.edges.index_update()
    bm.edges.ensure_lookup_table()
    bm.faces.index_update()
    bm.faces.ensure_lookup_table()
    accepted_faces_set = accepted_faces_set or set()
    accepted_boundary_edge_indices = accepted_boundary_edge_indices or set()

    n_e = len(bm.edges)
    sel_edges = {bm.edges[i] for i in sel_edge_indices if 0 <= i < n_e and not bm.edges[i].hide}
    if not sel_edges:
        return [], {}
    acc_wall_edges = {
        bm.edges[i] for i in accepted_boundary_edge_indices if 0 <= i < n_e and not bm.edges[i].hide
    }

    seed_faces = set()
    for e in sel_edges:
        for f in e.link_faces:
            if not f.hide:
                seed_faces.add(f)
    if not seed_faces:
        return [], {}

    shells = []
    vis_shell = set()
    for sf in seed_faces:
        if sf in vis_shell:
            continue
        shell = set()
        q = deque([sf])
        vis_shell.add(sf)
        while q:
            cur = q.popleft()
            shell.add(cur)
            for e in cur.edges:
                for nb in e.link_faces:
                    if not nb.hide and nb not in vis_shell:
                        vis_shell.add(nb)
                        q.append(nb)
        shells.append(shell)

    per_shell_candidates = []
    slit_map = {}

    for shell in shells:
        shell_edges = {e for f in shell for e in f.edges}
        shell_sel = sel_edges & shell_edges
        if not shell_sel:
            continue
        # Anti-freeze safety guard: a UV seam loop never covers >= 45% of all edges on a shell!
        if len(shell_edges) > 48 and len(shell_sel) >= int(len(shell_edges) * 0.45):
            continue
        shell_acc = acc_wall_edges & shell_edges
        # Distinguish REAL open mesh boundaries (`len(e.link_faces) == 1`) from temporary hide-cut borders
        # (`any(lf.hide for lf in e.link_faces)`): hidden faces MUST NEVER act as fake UV island walls!
        shell_open = {e for e in shell_edges if len(e.link_faces) == 1}
        shell_hide_border = {
            e for e in shell_edges
            if len(e.link_faces) >= 2 and any(lf.hide for lf in e.link_faces)
        }
        shell_walls = shell_sel | shell_acc
        all_walls_and_open = shell_walls | shell_open
        new_sel = shell_sel - shell_acc

        vert_to_sel_e = {}
        for e in shell_sel:
            vert_to_sel_e.setdefault(e.verts[0], []).append(e)
            vert_to_sel_e.setdefault(e.verts[1], []).append(e)

        edge_to_loop_id = {}
        loop_id = 0
        for e0 in shell_sel:
            if e0 in edge_to_loop_id:
                continue
            q = deque([e0])
            edge_to_loop_id[e0] = loop_id
            while q:
                ce = q.popleft()
                for v in ce.verts:
                    for ne in vert_to_sel_e.get(v, ()):
                        if ne not in edge_to_loop_id:
                            edge_to_loop_id[ne] = loop_id
                            q.append(ne)
            loop_id += 1
        num_sel_loops = loop_id

        regions = []
        vis_reg = set()
        too_many_regions = False
        for f0 in shell:
            if f0 in vis_reg:
                continue
            if len(regions) >= 1024:
                too_many_regions = True
                break
            reg = []
            q = deque([f0])
            vis_reg.add(f0)
            while q:
                cur = q.popleft()
                reg.append(cur)
                for e in cur.edges:
                    if e in shell_walls:
                        continue
                    for nb in e.link_faces:
                        if nb in shell and nb not in vis_reg:
                            vis_reg.add(nb)
                            q.append(nb)
            regions.append(reg)
        if too_many_regions:
            continue

        # Single region across entire shell -> valid if closed open-border loop OR complete slit cut!
        if len(regions) == 1:
            reg0 = regions[0]
            reg0_set = set(reg0)
            if shell_hide_border and any(
                (e in shell_hide_border) and (e not in shell_walls)
                for f in reg0 for e in f.edges
            ):
                continue
            all_boundary = all(e in shell_open for e in shell_walls)
            if all_boundary and len(shell_walls) >= 3:
                v_deg = {}
                for e in shell_walls:
                    v_deg[e.verts[0]] = v_deg.get(e.verts[0], 0) + 1
                    v_deg[e.verts[1]] = v_deg.get(e.verts[1], 0) + 1
                if all(deg >= 2 for deg in v_deg.values()):
                    per_shell_candidates.append([{f.index for f in reg0}])
                    continue
            # Check complete slit cut on single visible region bounded by open mesh rim
            # AND/OR visible green UV borders of hidden accepted islands!
            outer_rim = shell_open | shell_acc
            slit_e = {e for e in new_sel if sum(1 for lf in e.link_faces if lf in reg0_set) >= 2}
            if slit_e and outer_rim:
                reg_walls = {e for f in reg0 for e in f.edges if e in all_walls_and_open}
                v_deg = {}
                for e in reg_walls:
                    v_deg[e.verts[0]] = v_deg.get(e.verts[0], 0) + 1
                    v_deg[e.verts[1]] = v_deg.get(e.verts[1], 0) + 1
                rim_verts = {v for e in outer_rim for v in e.verts}
                anchor_verts = {v for e in slit_e for v in e.verts if v in rim_verts}
                if all(v_deg.get(v, 0) >= 2 for e in slit_e for v in e.verts) and (
                    len(anchor_verts) >= 2 or (shell_open and any(v in rim_verts for e in slit_e for v in e.verts))
                ):
                    fidxs0 = {f.index for f in reg0}
                    slit_map[frozenset(fidxs0)] = {e.index for e in slit_e}
                    per_shell_candidates.append([fidxs0])
            continue

        valid_regs = []
        slit_regs = []

        for reg in regions:
            # Reject any region that bleeds across an un-walled edge into hidden faces!
            if shell_hide_border and any(
                (e in shell_hide_border) and (e not in shell_walls)
                for f in reg for e in f.edges
            ):
                continue
            reg_set = set(reg)
            true_sel_loops = set()
            true_new_cnt = 0
            dangling_new_edges = []

            seen_reg_edges = set()
            reg_new_edges = []
            has_interior_new_wall = False
            for f in reg:
                for e in f.edges:
                    if e in seen_reg_edges:
                        continue
                    seen_reg_edges.add(e)
                    if e not in shell_sel:
                        continue
                    in_cnt = sum(1 for lf in e.link_faces if lf in reg_set)
                    if in_cnt == 1:
                        true_sel_loops.add(edge_to_loop_id[e])
                        if e in new_sel:
                            true_new_cnt += 1
                            reg_new_edges.append(e)
                            if e not in shell_open:
                                has_interior_new_wall = True
                    elif in_cnt >= 2 and e in new_sel:
                        dangling_new_edges.append(e)

            fidxs = {f.index for f in reg}
            area_3d = sum(uv_utils.face_world_area(f, matrix_world) for f in reg)
            unacc_cnt = sum(1 for fi in fidxs if fi not in accepted_faces_set)
            fully_accepted = (unacc_cnt == 0)

            # Case A: Internal cut edges inside `reg` -> check if it's a COMPLETE SLIT CUT
            # (ZERO floating dead-ends AND anchored onto green UV border / open mesh rim!)
            if dangling_new_edges:
                reg_wall_edges = set()
                reg_outer_boundary_edges = set()
                for f in reg:
                    for e in f.edges:
                        if e in all_walls_and_open:
                            reg_wall_edges.add(e)
                            if (e in shell_acc) or sum(1 for lf in e.link_faces if lf in reg_set) == 1:
                                reg_outer_boundary_edges.add(e)
                v_deg = {}
                for e in reg_wall_edges:
                    v_deg[e.verts[0]] = v_deg.get(e.verts[0], 0) + 1
                    v_deg[e.verts[1]] = v_deg.get(e.verts[1], 0) + 1
                outer_b_verts = {v for e in reg_outer_boundary_edges for v in e.verts}
                slit_e_set = set(dangling_new_edges)
                # Every vertex of EVERY slit edge must have degree >= 2 (zero floating dead ends!)
                # AND at least 2 boundary anchor touches (cuts from boundary to boundary, e.g. Forehead green -> Neck open rim!)
                all_closed_ends = all(v_deg.get(v, 0) >= 2 for e in slit_e_set for v in e.verts)
                anchor_verts = {v for e in slit_e_set for v in e.verts if v in outer_b_verts}
                if all_closed_ends and len(anchor_verts) >= 2:
                    slit_regs.append({
                        "fidxs": fidxs,
                        "loops": true_sel_loops | {edge_to_loop_id[e] for e in slit_e_set},
                        "area_3d": area_3d,
                        "fully_accepted": fully_accepted,
                        "slits": {e.index for e in slit_e_set},
                    })
                continue

            if not true_sel_loops:
                continue
            if new_sel and true_new_cnt == 0:
                continue
            if new_sel and (not has_interior_new_wall):
                w_deg = {}
                for e in shell_walls:
                    w_deg[e.verts[0]] = w_deg.get(e.verts[0], 0) + 1
                    w_deg[e.verts[1]] = w_deg.get(e.verts[1], 0) + 1
                if not all(w_deg.get(v, 0) >= 2 for e in reg_new_edges for v in e.verts):
                    continue

            valid_regs.append({
                "fidxs": fidxs,
                "loops": true_sel_loops,
                "area_3d": area_3d,
                "fully_accepted": fully_accepted,
                "slits": set(),
            })

        # Prefer splitting regions if any exist; otherwise use complete slit-cut regions!
        active_regs = valid_regs if valid_regs else slit_regs

        if active_regs:
            scored = []
            if face_mirror_map and valid_regs:
                paired_used = set()
                n_vr = len(valid_regs)
                face_to_vr = {}
                for idx_vr, rv in enumerate(valid_regs):
                    for fi in rv["fidxs"]:
                        face_to_vr[fi] = idx_vr
                for i in range(n_vr):
                    if i in paired_used:
                        continue
                    ri = valid_regs[i]
                    mir_i = {face_mirror_map.get(fi, fi) for fi in ri["fidxs"]}
                    partner = None
                    if mir_i != ri["fidxs"]:
                        cand_counts = {}
                        for mfi in mir_i:
                            j = face_to_vr.get(mfi)
                            if j is not None and j > i and j not in paired_used:
                                cand_counts[j] = cand_counts.get(j, 0) + 1
                        best_ov = 0.0
                        len_mir = len(mir_i)
                        for j, inter in cand_counts.items():
                            union_sz = max(1, len_mir + len(valid_regs[j]["fidxs"]) - inter)
                            ov = inter / union_sz
                            if ov >= 0.75 and ov > best_ov:
                                best_ov = ov
                                partner = j
                    if partner is not None:
                        paired_used.add(i)
                        paired_used.add(partner)
                        rj = valid_regs[partner]
                        comb_f = ri["fidxs"] | rj["fidxs"]
                        comb_loops = ri["loops"] | rj["loops"]
                        comb_area = ri["area_3d"] + rj["area_3d"]
                        comb_acc = ri["fully_accepted"] and rj["fully_accepted"]
                        # Preserve EVERY wall edge (newly drawn OR already-green!) separating symmetric partners
                        # `ri` and `rj` so centerlines and touching symmetric loops NEVER weld shut and vanish!
                        ri_set = {bm.faces[fi] for fi in ri["fidxs"]}
                        rj_set = {bm.faces[fi] for fi in rj["fidxs"]}
                        shared_walls = {
                            e for e in shell_walls
                            if any(lf in ri_set for lf in e.link_faces) and any(lf in rj_set for lf in e.link_faces)
                        }
                        if shared_walls:
                            slit_map[frozenset(comb_f)] = {e.index for e in shared_walls}
                        scored.append((
                            -len(comb_loops),
                            1 if comb_acc else 0,
                            round(comb_area, 6),
                            len(comb_f),
                            min(comb_f),
                            comb_f,
                        ))
                    else:
                        paired_used.add(i)
                        scored.append((
                            -len(ri["loops"]),
                            1 if ri["fully_accepted"] else 0,
                            round(ri["area_3d"], 6),
                            len(ri["fidxs"]),
                            min(ri["fidxs"]),
                            ri["fidxs"],
                        ))
            else:
                # Also detect 2+ separate closed loops each enclosing its own unaccepted pocket!
                loop_pockets = {}
                for ri in active_regs:
                    if ri["slits"]:
                        slit_map[frozenset(ri["fidxs"])] = set(ri["slits"])
                    scored.append((
                        -len(ri["loops"]),
                        1 if ri["fully_accepted"] else 0,
                        round(ri["area_3d"], 6),
                        len(ri["fidxs"]),
                        min(ri["fidxs"]),
                        ri["fidxs"],
                    ))
                    if (not ri["slits"]) and len(ri["loops"]) == 1:
                        lid = next(iter(ri["loops"]))
                        prev_pk = loop_pockets.get(lid)
                        pk_acc = 1 if ri["fully_accepted"] else 0
                        if prev_pk is None or (pk_acc, ri["area_3d"]) < (prev_pk[0], prev_pk[1]):
                            loop_pockets[lid] = (pk_acc, ri["area_3d"], ri["fidxs"])

                if num_sel_loops >= 2 and len(loop_pockets) == num_sel_loops:
                    union_pockets = set()
                    for _, _, pfidxs in loop_pockets.values():
                        union_pockets.update(pfidxs)
                    if union_pockets:
                        any_acc = 1 if all(acc == 1 for acc, _, _ in loop_pockets.values()) else 0
                        scored.append((
                            -num_sel_loops,
                            any_acc,
                            round(sum(a for _, a, _ in loop_pockets.values()), 6),
                            len(union_pockets),
                            min(union_pockets),
                            union_pockets,
                        ))

            scored.sort(key=lambda item: item[:5])
            cands = []
            seen_cands = set()
            for item in scored:
                fk = frozenset(item[5])
                if fk not in seen_cands:
                    seen_cands.add(fk)
                    cands.append(item[5])
            per_shell_candidates.append(cands)

    if not per_shell_candidates:
        return [], {}

    if len(per_shell_candidates) == 1:
        return per_shell_candidates[0], slit_map

    max_opts = max(len(cands) for cands in per_shell_candidates)
    combined = []
    for k in range(max_opts):
        merged = set()
        merged_slits = set()
        for cands in per_shell_candidates:
            part = cands[k % len(cands)]
            merged.update(part)
            merged_slits.update(slit_map.get(frozenset(part), ()))
        if merged and merged not in combined:
            combined.append(merged)
            if merged_slits:
                slit_map[frozenset(merged)] = merged_slits
    return combined, slit_map


def _needs_tube_seam_cut(sc, comp_faces, uv_layer, matrix_world):
    """
    Return True ONLY when a `B >= 2` (genus-0) surface truly wraps 360° like a pipe/tube/sleeve
    (`avg_cos < 0.32`) AND its zero-cut `ANGLE_BASED(fill_holes=True)` unwrap genuinely collapsed
    or heavily folded (`fold_frac > 0.15` or severe area collapse).
    Front-facing / hemispherical masks with holes (like a human face mask with eye/mouth sockets!)
    ALWAYS return False so they NEVER get slashed across eyes or foreheads!
    """
    if not comp_faces:
        return False

    # 1. Check whether normals point generally forward (hemispherical mask/shield/face) vs 360° tube!
    tot_a = 0.0
    avg_n = Vector((0.0, 0.0, 0.0))
    for f in comp_faces:
        a = max(sc.face_areas.get(f, 0.0), 1e-10)
        avg_n += sc.face_normals[f] * a
        tot_a += a
    if tot_a > 1e-10:
        avg_cos = avg_n.length / tot_a
        if avg_cos >= 0.32:
            # Front-facing / hemispherical surface with holes -> NEVER slash holes open!
            return False

    # 2. For true 360° wrap-around surfaces (`avg_cos < 0.32`), verify whether 0-cut ABF actually collapsed/folded
    pos_a = 0.0
    neg_a = 0.0
    ratios = []
    for f in comp_faces:
        sa = uv_utils.face_uv_signed_area(f, uv_layer)
        if sa > 1e-10:
            pos_a += sa
        elif sa < -1e-10:
            neg_a += -sa
        a3 = uv_utils.face_world_area(f, matrix_world)
        if a3 > 1e-10:
            ratios.append((math.sqrt(abs(sa) / a3), a3))

    tot_uv = pos_a + neg_a
    if tot_uv <= 1e-8 or not ratios:
        return True

    fold_frac = min(pos_a, neg_a) / tot_uv
    if fold_frac > 0.15:
        return True

    vals = sorted(r for r, _ in ratios)
    med = vals[len(vals) // 2]
    if med <= 1e-8:
        return True
    tot_3d = sum(a3 for _, a3 in ratios)
    collapsed_3d = sum(a3 for r, a3 in ratios if max(r / med, med / max(r, 1e-9)) > 10.0)
    if (collapsed_3d / max(tot_3d, 1e-10)) > 0.30:
        return True

    return False


def _continuous_world_up_angle(island_faces, uv_layer, matrix_world):
    """Compute exact continuous rotation (radians) to align 3D World +Z straight up (+V) on a vertical/organic island."""
    if not island_faces:
        return None
    norm_mat = matrix_world.inverted_safe().transposed().to_3x3()
    avg_n = Vector((0.0, 0.0, 0.0))
    for f in island_faces:
        a = uv_utils.face_world_area(f, matrix_world)
        if a > 1e-10:
            nw = norm_mat @ f.normal
            if nw.length > 1e-10:
                avg_n += nw.normalized() * a
    if avg_n.length > 1e-8:
        avg_n = avg_n.normalized()
        ref_3d = Vector((0.0, 0.0, 1.0)) if abs(avg_n.z) < 0.85 else Vector((0.0, 1.0, 0.0))
    else:
        ref_3d = Vector((0.0, 0.0, 1.0))

    up_uv = Vector((0.0, 0.0))
    for f in island_faces:
        lps = list(f.loops)
        if len(lps) < 3:
            continue
        p0 = matrix_world @ lps[0].vert.co
        uv0 = lps[0][uv_layer].uv
        for i in range(1, len(lps) - 1):
            p1 = matrix_world @ lps[i].vert.co
            p2 = matrix_world @ lps[i + 1].vert.co
            e1 = p1 - p0
            e2 = p2 - p0
            n_vec = e1.cross(e2)
            area = n_vec.length * 0.5
            if area < 1e-10:
                continue
            n_hat = n_vec.normalized()
            proj = ref_3d - n_hat * ref_3d.dot(n_hat)
            if proj.length < 1e-5:
                continue
            d11 = e1.dot(e1)
            d12 = e1.dot(e2)
            d22 = e2.dot(e2)
            denom = d11 * d22 - d12 * d12
            if abs(denom) < 1e-10:
                continue
            r1 = proj.dot(e1)
            r2 = proj.dot(e2)
            b1 = (d22 * r1 - d12 * r2) / denom
            b2 = (d11 * r2 - d12 * r1) / denom
            duv1 = lps[i][uv_layer].uv - uv0
            duv2 = lps[i + 1][uv_layer].uv - uv0
            tri_up = duv1 * b1 + duv2 * b2
            if tri_up.length > 1e-7:
                up_uv += tri_up.normalized() * area

    if up_uv.length < 1e-6:
        return None
    ang = (math.pi * 0.5) - math.atan2(up_uv.y, up_uv.x)
    while ang > math.pi:
        ang -= 2.0 * math.pi
    while ang < -math.pi:
        ang += 2.0 * math.pi
    return ang


def _unwrap_custom_patch(
    context,
    all_objs,
    target_obj,
    face_indices,
    ref_uv_per_m,
    occupied_boxes,
    preferred_anchors=None,
    margin=0.025,
    extra_seam_edge_indices=None,
):
    """
    Unwrap ONLY `face_indices` on `target_obj` as custom connected island(s),
    WITHOUT creating permanent seams, WITHOUT cutting front-facing surfaces with holes,
    WITHOUT touching any other island, WITHOUT auto-packing, and with ZERO overlaps!
    """
    if not face_indices or target_obj.mode != "EDIT":
        return []

    bm = bmesh.from_edit_mesh(target_obj.data)
    bm.normal_update()
    bm.faces.index_update()
    bm.faces.ensure_lookup_table()

    comp_idx_lists = _split_face_indices_connected(bm, face_indices)
    if not comp_idx_lists:
        return []

    planar_comp_infos = []
    curved_comp_idxs = []

    extra_seams_set = set(extra_seam_edge_indices) if extra_seam_edge_indices else set()
    bm.edges.index_update()

    for fidxs in comp_idx_lists:
        comp_faces = [bm.faces[i] for i in fidxs]
        has_user_slit = bool(extra_seams_set) and any(
            e.index in extra_seams_set for f in comp_faces for e in f.edges
        )
        if has_user_slit:
            curved_comp_idxs.append(fidxs)
            continue
        sc = ops_unwrap._ShellContext(comp_faces, target_obj.matrix_world, seam_side_sign=1.0)
        is_flat, avg_n = sc.should_planar_project_chart(comp_faces)
        if is_flat:
            planar_comp_infos.append((fidxs, avg_n.copy()))
        else:
            curved_comp_idxs.append(fidxs)

    # 1. Multi-angle / curved custom components -> Zero-Cut-First ANGLE_BASED unwrap on ONLY those faces!
    if curved_comp_idxs:
        saved_sel = {}
        saved_seams = {}
        saved_vert_cos = None

        for obj in all_objs:
            if not obj or obj.mode != "EDIT":
                continue
            obm = bmesh.from_edit_mesh(obj.data)
            saved_sel[obj.name] = (
                [v.select for v in obm.verts],
                [e.select for e in obm.edges],
                [f.select for f in obm.faces],
            )
            if obj == target_obj:
                saved_seams[obj.name] = [e.seam for e in obm.edges]
            for v in obm.verts:
                v.select = False
            for e in obm.edges:
                e.select = False
            for f in obm.faces:
                f.select = False
            if obj != target_obj:
                obm.select_flush(False)
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

        try:
            bm = bmesh.from_edit_mesh(target_obj.data)
            bm.faces.ensure_lookup_table()

            ring_check_idxs = []
            bm.edges.index_update()
            for fidxs in curved_comp_idxs:
                comp_faces = [bm.faces[i] for i in fidxs]
                comp_edges = {e for f in comp_faces for e in f.edges}
                user_slits = set()
                for e in comp_edges:
                    if e.index in extra_seams_set:
                        e.seam = True
                        user_slits.add(e)
                    else:
                        e.seam = False
                sc = ops_unwrap._ShellContext(comp_faces, target_obj.matrix_world, seam_side_sign=1.0)
                _, _, _, _, chi, B = sc.analyze_chart(comp_faces, user_slits)
                if B >= 2 and chi == (2 - B):
                    if not user_slits:
                        ring_check_idxs.append(fidxs)
                elif B == 0 or chi < (2 - B):
                    cuts = set(user_slits)
                    sc.open_all_charts_to_disks(cuts)
                    for e in cuts:
                        e.seam = True
                uv_layer_pre = bm.loops.layers.uv.verify()
                for f in comp_faces:
                    f.select = True
                    if hasattr(f, "uv_select"):
                        f.uv_select = True
                    for lp in f.loops:
                        lp.vert.select = True
                        lp.edge.select = True
                        if hasattr(lp, "uv_select_vert"):
                            lp.uv_select_vert = True
                        if hasattr(lp, "uv_select_edge"):
                            lp.uv_select_edge = True
                        lp[uv_layer_pre].uv.x = 0.0
                        lp[uv_layer_pre].uv.y = 0.0
                        if hasattr(lp[uv_layer_pre], "pin_uv"):
                            lp[uv_layer_pre].pin_uv = False

            m3 = target_obj.matrix_world.to_3x3()
            det3 = m3.determinant()
            eff_mw_check = target_obj.matrix_world
            if abs(det3) > 1e-12:
                norm_f = abs(det3) ** (1.0 / 3.0)
                m_bake = m3 * (1.0 / norm_f)
                if det3 < 0.0:
                    m_bake[0][0] = -m_bake[0][0]
                    m_bake[0][1] = -m_bake[0][1]
                    m_bake[0][2] = -m_bake[0][2]
                c0 = Vector((m_bake[0][0], m_bake[1][0], m_bake[2][0]))
                c1 = Vector((m_bake[0][1], m_bake[1][1], m_bake[2][1]))
                c2 = Vector((m_bake[0][2], m_bake[1][2], m_bake[2][2]))
                is_aniso = (
                    abs(c0.length - 1.0) > 1e-3
                    or abs(c1.length - 1.0) > 1e-3
                    or abs(c2.length - 1.0) > 1e-3
                    or abs(c0.dot(c1)) > 1e-3
                    or abs(c1.dot(c2)) > 1e-3
                    or abs(c0.dot(c2)) > 1e-3
                )
                if is_aniso:
                    saved_vert_cos = [v.co.copy() for v in bm.verts]
                    for v in bm.verts:
                        v.co = m_bake @ v.co
                    bm.normal_update()
                    from mathutils import Matrix
                    eff_mw_check = Matrix.Diagonal((norm_f, norm_f, norm_f, 1.0))

            bm.select_flush(True)
            bmesh.update_edit_mesh(target_obj.data, loop_triangles=False, destructive=False)

            used_min_stretch = [False]

            def _run_unwrap():
                ok_u, _, used_m = ops_unwrap.BETTERUV_OT_smart_unwrap._run_blender_unwrap(
                    context, "MINIMUM_STRETCH", 0.002
                )
                used_min_stretch[0] = bool(ok_u and used_m == "MINIMUM_STRETCH")

            def _exec_unwrap():
                ov = _find_any_view3d_override(context)
                if ov is not None and hasattr(context, "temp_override"):
                    with context.temp_override(**ov):
                        _run_unwrap()
                else:
                    _run_unwrap()

            _exec_unwrap()

            # ONLY cut a minimal tube seam if it's a TRUE 360° pipe/cylinder that collapsed/folded!
            # Front-facing masks with holes (human face with eyes, helmet visor, etc.) stay 100% UNCUT!
            if ring_check_idxs:
                bm = bmesh.from_edit_mesh(target_obj.data)
                bm.faces.ensure_lookup_table()
                uv_layer_chk = bm.loops.layers.uv.verify()
                need_cut_comps = []
                for fidxs in ring_check_idxs:
                    c_faces = [bm.faces[i] for i in fidxs if 0 <= i < len(bm.faces)]
                    if not c_faces:
                        continue
                    sc = ops_unwrap._ShellContext(c_faces, eff_mw_check, seam_side_sign=1.0)
                    if not _needs_tube_seam_cut(sc, c_faces, uv_layer_chk, eff_mw_check):
                        continue
                    need_cut_comps.append((fidxs, c_faces, sc))

                if need_cut_comps:
                    for v in bm.verts:
                        v.select = False
                    for e in bm.edges:
                        e.select = False
                    for f in bm.faces:
                        f.select = False
                    for _, c_faces, sc in need_cut_comps:
                        cuts = set()
                        sc.open_all_charts_to_disks(cuts)
                        for e in cuts:
                            e.seam = True
                        for f in c_faces:
                            f.select = True
                            for lp in f.loops:
                                lp.vert.select = True
                                lp.edge.select = True
                    bm.select_flush(True)
                    bmesh.update_edit_mesh(target_obj.data, loop_triangles=False, destructive=False)
                    _exec_unwrap()
        finally:
            bm = bmesh.from_edit_mesh(target_obj.data)
            if saved_vert_cos is not None and len(bm.verts) == len(saved_vert_cos):
                for v, orig_co in zip(bm.verts, saved_vert_cos):
                    v.co = orig_co
                bm.normal_update()
            if target_obj.name in saved_seams:
                for e, s_flag in zip(bm.edges, saved_seams[target_obj.name]):
                    e.seam = s_flag
            for obj in all_objs:
                if not obj or obj.name not in saved_sel or obj.mode != "EDIT":
                    continue
                v_sel, e_sel, f_sel = saved_sel[obj.name]
                obm = bmesh.from_edit_mesh(obj.data)
                for v, s in zip(obm.verts, v_sel):
                    v.select = s
                for e, s in zip(obm.edges, e_sel):
                    e.select = s
                for f, s in zip(obm.faces, f_sel):
                    f.select = s
                obm.select_flush_mode()
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

    bm = bmesh.from_edit_mesh(target_obj.data)
    bm.faces.ensure_lookup_table()
    uv_layer = bm.loops.layers.uv.verify()
    n_f = len(bm.faces)

    # 2. Planar components -> exact zero-seam orthographic projection
    planar_fidx_set = set()
    for idx_p, (fidxs, avg_n) in enumerate(planar_comp_infos):
        c_faces = [bm.faces[i] for i in fidxs if 0 <= i < n_f and not bm.faces[i].hide]
        if c_faces:
            ops_unwrap._ShellContext.project_faces_planar_uv(
                c_faces, uv_layer, avg_n, target_obj.matrix_world, offset_u=(idx_p + 1) * 100.0
            )
            planar_fidx_set.update(fidxs)

    # 3. Group resulting UV sub-islands strictly inside `face_indices`
    fset_all = {bm.faces[i] for i in face_indices if 0 <= i < n_f and not bm.faces[i].hide}
    if not fset_all:
        return []

    edge_loops = {}
    for f in fset_all:
        for lp in f.loops:
            edge_loops.setdefault(lp.edge, []).append(lp)
    face_adj = {f: [] for f in fset_all}
    eps2 = uv_utils.UV_EPS * uv_utils.UV_EPS
    for loops in edge_loops.values():
        n = len(loops)
        if n < 2:
            continue
        for i in range(n):
            a = loops[i]
            au0, au1 = a[uv_layer].uv, a.link_loop_next[uv_layer].uv
            va0, va1 = a.vert, a.link_loop_next.vert
            for j in range(i + 1, n):
                b = loops[j]
                if a.face == b.face:
                    continue
                bu0, bu1 = b[uv_layer].uv, b.link_loop_next[uv_layer].uv
                vb0, vb1 = b.vert, b.link_loop_next.vert
                if (
                    (va0 == vb0 and va1 == vb1 and (au0 - bu0).length_squared < eps2 and (au1 - bu1).length_squared < eps2)
                    or (va0 == vb1 and va1 == vb0 and (au0 - bu1).length_squared < eps2 and (au1 - bu0).length_squared < eps2)
                ):
                    face_adj[a.face].append(b.face)
                    face_adj[b.face].append(a.face)

    uv_sub_islands = []
    vis = set()
    for f in fset_all:
        if f in vis:
            continue
        sub = []
        q = deque([f])
        vis.add(f)
        while q:
            cur = q.popleft()
            sub.append(cur)
            for nb in face_adj[cur]:
                if nb not in vis:
                    vis.add(nb)
                    q.append(nb)
        uv_sub_islands.append(sub)

    # 4. Orient upright (H/V for flat/hard-surface; exact World +Z Up for organic/curved),
    #    equalize world-space scale, and place with ZERO overlaps!
    local_occupied = list(occupied_boxes)
    placed_boxes = []
    preferred_anchors = preferred_anchors or []

    used_native_slim = bool(curved_comp_idxs) and bool(locals().get("used_min_stretch", [False])[0])
    for idx_sub, sub in enumerate(uv_sub_islands):
        is_planar_sub = all(f.index in planar_fidx_set for f in sub)
        if (not is_planar_sub) and (not used_native_slim) and len(sub) >= 4:
            ops_rectify._slim_optimize_island(
                sub,
                uv_layer,
                target_obj.matrix_world,
                selected_node_keys=None,
                keep_borders=False,
                outer_iters=10,
                cg_iters=18,
                area_weight=1.15,
                preserve_area_center=True,
            )
        if is_planar_sub:
            ang = uv_utils.dominant_hv_angle_for_island(sub, uv_layer)
            if abs(ang) > 1e-4:
                c = uv_utils.island_uv_center(sub, uv_layer)
                uv_utils.transform_island_uv(sub, uv_layer, c, angle=ang)
            snap90 = uv_utils.world_up_snap_angle_for_island(sub, uv_layer, target_obj.matrix_world)
            if abs(snap90) > 1e-4:
                c = uv_utils.island_uv_center(sub, uv_layer)
                uv_utils.transform_island_uv(sub, uv_layer, c, angle=snap90)
        else:
            ops_unwrap._resolve_island_uv_overlaps(sub, uv_layer, max_iters=24)
            w_ang = _continuous_world_up_angle(sub, uv_layer, target_obj.matrix_world)
            if w_ang is not None and abs(w_ang) > 1e-4:
                c = uv_utils.island_uv_center(sub, uv_layer)
                uv_utils.transform_island_uv(sub, uv_layer, c, angle=w_ang)
            else:
                ang = uv_utils.dominant_hv_angle_for_island(sub, uv_layer)
                if abs(ang) > 1e-4:
                    c = uv_utils.island_uv_center(sub, uv_layer)
                    uv_utils.transform_island_uv(sub, uv_layer, c, angle=ang)

        a_uv = uv_utils.island_uv_area(sub, uv_layer)
        a_3d = uv_utils.island_world_area(sub, target_obj.matrix_world)
        if a_uv > 1e-10 and a_3d > 1e-10 and ref_uv_per_m > 1e-6:
            factor = ref_uv_per_m / math.sqrt(a_uv / a_3d)
            c = uv_utils.island_uv_center(sub, uv_layer)
            uv_utils.transform_island_uv(sub, uv_layer, c, scale_x=factor, scale_y=factor)

        min_u, min_v, max_u, max_v = uv_utils.island_uv_bounds(sub, uv_layer)
        w = max_u - min_u
        h = max_v - min_v
        pref = preferred_anchors[idx_sub] if idx_sub < len(preferred_anchors) else None
        nu, nv = _find_non_overlapping_uv_spot(w, h, local_occupied, margin=margin, preferred_anchor=pref)
        du = nu - min_u
        dv = nv - min_v
        for f in sub:
            for lp in f.loops:
                lp[uv_layer].uv.x += du
                lp[uv_layer].uv.y += dv

        box = (nu, nv, nu + w, nv + h)
        local_occupied.append(box)
        placed_boxes.append(box)

    bmesh.update_edit_mesh(target_obj.data, loop_triangles=False, destructive=False)
    return placed_boxes


class BETTERUV_OT_brush_unwrap(bpy.types.Operator):
    """Interactively select faces or trace edge loops in 3D to create custom UV islands"""
    bl_idname = "better_uv.brush_unwrap"
    bl_label = "Custom Unwrap"
    bl_options = {"REGISTER", "UNDO"}

    start_mode: bpy.props.EnumProperty(
        name="Start Mode",
        items=[
            ("SELECT", "Select Mode", "Click or select faces with native Blender tools and press Enter/U to create a UV island"),
            ("EDGES", "Edges Mode", "Trace boundary edges in 3D to create a UV island from the enclosed faces"),
        ],
        default="SELECT",
    )

    @classmethod
    def description(cls, context, properties):
        if getattr(properties, "start_mode", "SELECT") == "EDGES":
            return "Enter Edge Loop mode: trace boundary edges in 3D to enclose and unwrap custom UV islands."
        return "Enter Face Select mode: select faces in 3D to unwrap them into a clean custom UV island."

    _obj_names = None         # list of object names (NEVER store raw Object RNA pointers across events!)
    _bvhs = None              # obj_name -> (BVHTree, tri_to_face_idx) for exact front-most 3D edge picking
    _open_boundary_edges = None  # obj_name -> list[edge_idx] cached open-rim edges (eliminates O(E) hover scans!)
    _total_faces = 0          # total face count across live objects for adaptive dense-mesh throttling
    _last_hover_time = 0.0
    _last_slow_sync_time = 0.0
    _hidden_faces_map = None  # obj_name -> frozenset[face_idx] to detect H / Shift+H / Alt+H live!
    _initial_uvs = None       # obj_name -> {face_idx: [Vector, ...]}
    _accepted_islands = None  # list of {"obj_name": str, "faces": set, "boxes": list}
    _ref_uv_per_m = 0.5

    # Exact 1-step-at-a-time Undo/Redo state (tracks selection, chain anchor, AND island creations!)
    _current_uv_state = None
    _current_snap = None
    _undo_stack = None
    _redo_stack = None

    # Live Symmetry cache & interaction state
    _sym_cache = None         # (obj_name, axis, mode, topo_sig) -> {idx: mirrored_idx}
    _last_sym_axis = "X"
    _last_lmb_plain = False

    # Edges mode interactive click-line-tracer state
    _chain_anchor = None      # (obj_name, edge_idx) of last clicked edge for click-only line tracing
    _hover_edge_key = None    # (obj_name, edge_idx, erase_mode) currently under mouse
    _hover_path_verts = None  # GPU bright yellow line preview (hover edge or anchor->hover path + mirror!)
    _hover_erase_verts = None # GPU bright red line preview when holding Ctrl over a created line!
    _last_click_key = None    # (obj_name, edge_idx) for double-click full-loop detection
    _last_click_time = 0.0

    # Edges mode enclosed-region live preview state
    _edge_sel_sig = None
    _edge_candidates = None   # obj_name -> list[set[int]] ranked enclosed regions
    _edge_slit_maps = None    # obj_name -> {frozenset(fidxs): set[edge_idx]}
    _edge_alt_idx = 0
    _edge_preview_map = None  # obj_name -> set[int] currently previewed inside faces
    _last_auto_flip = None    # allows pressing [I] Flip Side immediately after an auto-created island!
    _edge_fill_tris = None    # GPU translucent cyan fill vertices
    _edge_outline_verts = None

    _timer = None
    _enabled_checker = False
    _saved_shading = None
    _orig_uv_sync = None
    _orig_mesh_select_mode = None
    _draw_handle_3d = None
    _accepted_edge_verts = None

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    def _get_live_objs(self):
        """Resolve tracked object names freshly from bpy.data.objects (100% immune to StructRNA ReferenceError)."""
        out = []
        if not self._obj_names:
            return out
        for name in self._obj_names:
            obj = bpy.data.objects.get(name)
            if obj is None:
                continue
            try:
                if obj.type == "MESH" and obj.mode == "EDIT":
                    out.append(obj)
            except ReferenceError:
                continue
        return out

    def _get_live_obj_map(self):
        return {o.name: o for o in self._get_live_objs()}

    def _persist_accepted_islands(self):
        """
        Save current `_accepted_islands` persistently onto each object's mesh via:
          1. Native BMesh face int layer `better_uv_island_id` (survives exiting mode, Object Mode,
             saving/reopening .blend files, AND topology edits like loop cuts/subdivisions!).
          2. JSON backup on `obj.data["_better_uv_custom_islands"]`.
        """
        by_obj = {}
        slits_by_obj = {}
        for isl in (self._accepted_islands or ()):
            if isl["faces"]:
                by_obj.setdefault(isl["obj_name"], []).append(sorted(isl["faces"]))
                slits_by_obj.setdefault(isl["obj_name"], []).append(sorted(isl.get("slits", ())))

        for obj in self._get_live_objs():
            bm = bmesh.from_edit_mesh(obj.data)
            bm.faces.index_update()
            bm.faces.ensure_lookup_table()
            n_f = len(bm.faces)
            n_e = len(bm.edges)
            obj_isls = by_obj.get(obj.name, [])
            obj_slits = slits_by_obj.get(obj.name, [])

            # 1. Native BMesh int face layer
            faces_layers = getattr(bm.faces, "layers", None)
            int_layers = getattr(faces_layers, "int", None)
            created_layer = False
            if int_layers is not None:
                isl_layer = int_layers.get(ISLAND_ID_LAYER_NAME)
                if isl_layer is None and obj_isls:
                    isl_layer = int_layers.new(ISLAND_ID_LAYER_NAME)
                    created_layer = True
                    bm.faces.ensure_lookup_table()
                    isl_layer = bm.faces.layers.int.get(ISLAND_ID_LAYER_NAME)
                if isl_layer is not None:
                    for f in bm.faces:
                        f[isl_layer] = 0
                    for isl_id, fidxs in enumerate(obj_isls, start=1):
                        for fi in fidxs:
                            if 0 <= fi < n_f:
                                bm.faces[fi][isl_layer] = isl_id
                    bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=created_layer)

            # 2. JSON backup on mesh data-block (stores faces AND explicit internal slits!)
            try:
                if obj_isls:
                    obj.data[ISLAND_BACKUP_PROP_KEY] = json.dumps({
                        "face_count": n_f,
                        "edge_count": n_e,
                        "islands": obj_isls,
                        "slits": obj_slits,
                    })
                elif ISLAND_BACKUP_PROP_KEY in obj.data:
                    del obj.data[ISLAND_BACKUP_PROP_KEY]
            except Exception:
                pass

    def _load_persisted_islands(self, live_objs):
        """
        Reload previously created custom UV islands from each object's persistent BMesh face layer
        (or JSON backup), recomputing live UV bounding boxes so new islands never overlap them and
        Edges mode immediately recognizes all their green borders!
        """
        loaded = []
        for obj in live_objs:
            bm = bmesh.from_edit_mesh(obj.data)
            bm.faces.index_update()
            bm.faces.ensure_lookup_table()
            uv_layer = bm.loops.layers.uv.verify()
            n_f = len(bm.faces)

            grouped_face_sets = []

            # Primary source: native BMesh face int layer (survives topology edits AND hidden faces!)
            faces_layers = getattr(bm.faces, "layers", None)
            int_layers = getattr(faces_layers, "int", None)
            isl_layer = int_layers.get(ISLAND_ID_LAYER_NAME) if int_layers is not None else None
            if isl_layer is not None:
                by_id = {}
                for f in bm.faces:
                    val = int(f[isl_layer])
                    if val > 0:
                        by_id.setdefault(val, set()).add(f.index)
                for isl_id in sorted(by_id.keys()):
                    for comp in _split_face_indices_connected(bm, by_id[isl_id], include_hidden=True):
                        if comp:
                            grouped_face_sets.append(set(comp))

            # Fallback source: JSON backup on `obj.data` (if int layer was absent/empty)
            if not grouped_face_sets:
                try:
                    if ISLAND_BACKUP_PROP_KEY in obj.data:
                        raw = json.loads(obj.data[ISLAND_BACKUP_PROP_KEY])
                        if raw.get("face_count") == n_f:
                            for flist in raw.get("islands", []):
                                valid = {fi for fi in flist if 0 <= fi < n_f}
                                if valid:
                                    for comp in _split_face_indices_connected(bm, valid, include_hidden=True):
                                        if comp:
                                            grouped_face_sets.append(set(comp))
                except Exception:
                    pass

            has_saved_slits_key = False
            saved_all_slits = set()
            try:
                if ISLAND_BACKUP_PROP_KEY in obj.data:
                    raw_bk = json.loads(obj.data[ISLAND_BACKUP_PROP_KEY])
                    if raw_bk.get("face_count") == n_f and raw_bk.get("edge_count") in (None, len(bm.edges)):
                        if "slits" in raw_bk:
                            has_saved_slits_key = True
                            for sl in raw_bk.get("slits", []):
                                saved_all_slits.update(ei for ei in sl if 0 <= ei < len(bm.edges))
            except Exception:
                pass

            stale_faces = set()
            valid_loaded_for_obj = []
            for fset in grouped_face_sets:
                if not _is_persisted_island_uv_valid(bm, uv_layer, fset, check_boundary_weld=True):
                    stale_faces.update(fset)
                    continue
                boxes = _compute_uv_boxes_for_faces(bm, uv_layer, fset)
                if has_saved_slits_key:
                    isl_slits = _filter_internal_slit_edges(bm, fset, saved_all_slits)
                else:
                    isl_slits = _collect_internal_uv_split_edges(bm, uv_layer, fset)
                valid_loaded_for_obj.append({
                    "obj_name": obj.name,
                    "faces": fset,
                    "boxes": boxes,
                    "slits": isl_slits,
                })

            if stale_faces:
                if not valid_loaded_for_obj:
                    clear_persisted_islands_on_faces(obj, bm, face_indices=None)
                else:
                    clear_persisted_islands_on_faces(obj, bm, face_indices=stale_faces)
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

            loaded.extend(valid_loaded_for_obj)
        return loaded

    def _clear_all_accepted_islands(self, context):
        """Clear all tracked green island markers (undoable via Ctrl+Z!) without wiping UVs."""
        self._sync_selection_history(context)
        if not self._accepted_islands:
            return False
        self._clear_last_auto_flip()
        self._accepted_islands = []
        self._persist_accepted_islands()
        self._rebuild_gpu_outlines()
        ops_check.refresh_active_overlays(context)
        if BRUSH_STATE.mode == "EDGES":
            self._refresh_edge_preview(force=True, context=context)
        new_uv = self._capture_uv_state()
        self._record_current_state_step(new_uv_state=new_uv)
        self._update_header(context)
        _redraw_all(context)
        self.report({"INFO"}, "Cleared saved island borders (Ctrl+Z to restore).")
        return True

    def _collect_occupied_boxes(self, exclude_accepted_idx=None):
        boxes = []
        for idx, isl in enumerate(self._accepted_islands):
            if idx == exclude_accepted_idx or not isl["faces"]:
                continue
            boxes.extend(isl["boxes"])
        return boxes

    def _all_touched_faces_by_obj(self):
        touched = {}
        for isl in self._accepted_islands:
            if isl["faces"]:
                touched.setdefault(isl["obj_name"], set()).update(isl["faces"])
        return touched

    def _accepted_faces_for_obj(self, obj_name):
        out = set()
        for isl in self._accepted_islands:
            if isl["obj_name"] == obj_name:
                out.update(isl["faces"])
        return out

    def _accepted_boundary_edges_for_obj(self, obj_name, bm):
        """Return edge indices forming the outer rim AND internal UV-split seams of EVERY already-created island on `obj_name`."""
        bm.edges.index_update()
        bm.faces.index_update()
        bm.faces.ensure_lookup_table()
        uv_layer = bm.loops.layers.uv.active
        n_f = len(bm.faces)
        b_edges = set()
        for isl in self._accepted_islands:
            if isl["obj_name"] != obj_name or not isl["faces"]:
                continue
            fset = {bm.faces[i] for i in isl["faces"] if 0 <= i < n_f}
            if not fset:
                continue
            isl_slits = isl.get("slits") or ()
            seen_isl = set()
            for f in fset:
                for e in f.edges:
                    if e in seen_isl or e.hide:
                        continue
                    seen_isl.add(e)
                    in_fs = [nf for nf in e.link_faces if nf in fset]
                    if len(in_fs) == 1:
                        b_edges.add(e.index)
                    elif len(in_fs) == 2 and (
                        (e.index in isl_slits) or _is_edge_uv_split_between_faces(e, in_fs[0], in_fs[1], uv_layer)
                    ):
                        b_edges.add(e.index)
        return b_edges

    def _get_selected_faces_by_obj(self):
        sel = {}
        for obj in self._get_live_objs():
            bm = bmesh.from_edit_mesh(obj.data)
            bm.faces.index_update()
            fidxs = {f.index for f in bm.faces if f.select and not f.hide}
            if fidxs:
                sel[obj.name] = fidxs
        return sel

    def _get_selected_edges_by_obj(self):
        sel = {}
        for obj in self._get_live_objs():
            bm = bmesh.from_edit_mesh(obj.data)
            bm.edges.index_update()
            eidxs = {e.index for e in bm.edges if e.select and not e.hide}
            if eidxs:
                sel[obj.name] = eidxs
        return sel

    @staticmethod
    def _freeze_sel_map(sel_map):
        return tuple((k, frozenset(v)) for k, v in sorted(sel_map.items()) if v)

    def _deselect_all_mesh(self):
        for obj in self._get_live_objs():
            bm = bmesh.from_edit_mesh(obj.data)
            for v in bm.verts:
                v.select = False
            for e in bm.edges:
                e.select = False
            for f in bm.faces:
                f.select = False
                if hasattr(f, "uv_select"):
                    f.uv_select = False
                for lp in f.loops:
                    if hasattr(lp, "uv_select_vert"):
                        lp.uv_select_vert = False
                    if hasattr(lp, "uv_select_edge"):
                        lp.uv_select_edge = False
            if hasattr(bm, "select_history"):
                try:
                    bm.select_history.clear()
                except Exception:
                    pass
            try:
                bm.faces.active = None
            except Exception:
                pass
            bm.select_flush(False)
            bm.select_flush_mode()
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        BRUSH_STATE.selected_face_count = 0
        BRUSH_STATE.selected_edge_count = 0

    def _set_selected_faces_by_obj(self, sel_map):
        total = 0
        for obj in self._get_live_objs():
            bm = bmesh.from_edit_mesh(obj.data)
            bm.faces.index_update()
            bm.faces.ensure_lookup_table()
            target = sel_map.get(obj.name, ())
            for v in bm.verts:
                v.select = False
            for e in bm.edges:
                e.select = False
            for f in bm.faces:
                is_sel = (f.index in target) and (not f.hide)
                f.select = is_sel
                if is_sel:
                    total += 1
                    for lp in f.loops:
                        lp.vert.select = True
                        lp.edge.select = True
            bm.select_flush_mode()
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        BRUSH_STATE.selected_face_count = total

    def _set_selected_edges_by_obj(self, edge_map):
        """Select STRICTLY the given edges — NEVER selects faces!"""
        total = 0
        for obj in self._get_live_objs():
            bm = bmesh.from_edit_mesh(obj.data)
            bm.edges.index_update()
            bm.edges.ensure_lookup_table()
            target = edge_map.get(obj.name, ())
            for f in bm.faces:
                f.select = False
            for e in bm.edges:
                e.select = False
            for v in bm.verts:
                v.select = False
            n_e = len(bm.edges)
            for ei in target:
                if 0 <= ei < n_e and not bm.edges[ei].hide:
                    e = bm.edges[ei]
                    e.select = True
                    e.verts[0].select = True
                    e.verts[1].select = True
                    total += 1
            # Keep faces explicitly unselected in Edge Mode so accidental face fills never highlight!
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        BRUSH_STATE.selected_edge_count = total

    def _pick_edge_under_mouse(self, context, mouse_x, mouse_y):
        """
        Pick the exact single visible front-most edge under `(mouse_x, mouse_y)` in 3D Viewport.
        Returns `(area, obj, edge_idx)` or `(area, None, None)`.
        """
        _, area, region, rv3d = _find_view3d_region_under_mouse(context, mouse_x, mouse_y)
        if region is None or rv3d is None:
            return None, None, None

        rx = mouse_x - region.x
        ry = mouse_y - region.y
        ray_origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, (rx, ry))
        ray_dir = view3d_utils.region_2d_to_vector_3d(region, rv3d, (rx, ry))
        if ray_origin is None or ray_dir is None or ray_dir.length < 1e-8:
            return area, None, None
        ray_dir = ray_dir.normalized()

        best_dist = float("inf")
        best_obj = None
        best_fidx = None

        for obj in self._get_live_objs():
            entry = (self._bvhs or {}).get(obj.name)
            if not entry or entry[0] is None:
                continue
            bvh, tri_to_face = entry
            mw = obj.matrix_world
            mw_inv = mw.inverted_safe()
            loc_o = mw_inv @ ray_origin
            loc_d = mw_inv.to_3x3() @ ray_dir
            if loc_d.length < 1e-10:
                continue
            loc_d = loc_d.normalized()
            hit_loc, _, tri_idx, _ = bvh.ray_cast(loc_o, loc_d)
            if hit_loc is not None and tri_idx is not None and 0 <= tri_idx < len(tri_to_face):
                world_hit = mw @ hit_loc
                w_dist = (world_hit - ray_origin).length
                if w_dist < best_dist:
                    best_dist = w_dist
                    best_obj = obj
                    best_fidx = tri_to_face[tri_idx]

        # Primary hit: pick the closest edge in 2D screen pixels on the front-most hit face!
        if best_obj is not None and best_fidx is not None:
            bm = bmesh.from_edit_mesh(best_obj.data)
            bm.faces.ensure_lookup_table()
            if 0 <= best_fidx < len(bm.faces):
                f = bm.faces[best_fidx]
                if any(e.index < 0 for e in f.edges):
                    bm.edges.index_update()
                mw = best_obj.matrix_world
                best_px = float("inf")
                best_eidx = None
                for e in f.edges:
                    if e.hide:
                        continue
                    p0 = view3d_utils.location_3d_to_region_2d(region, rv3d, mw @ e.verts[0].co)
                    p1 = view3d_utils.location_3d_to_region_2d(region, rv3d, mw @ e.verts[1].co)
                    if p0 is None or p1 is None:
                        continue
                    d_px = _point_to_seg_dist_2d(rx, ry, p0.x, p0.y, p1.x, p1.y)
                    if d_px < best_px:
                        best_px = d_px
                        best_eidx = e.index
                if best_eidx is not None:
                    return area, best_obj, best_eidx

        # Fast cached fallback: ONLY check cached open boundary edges (NEVER scan 200k interior edges on hover!)
        best_px = 14.0
        best_b_obj = None
        best_b_eidx = None
        for obj in self._get_live_objs():
            open_eidxs = (self._open_boundary_edges or {}).get(obj.name)
            if not open_eidxs or len(open_eidxs) > 4000:
                continue
            bm = bmesh.from_edit_mesh(obj.data)
            bm.edges.ensure_lookup_table()
            n_e = len(bm.edges)
            mw = obj.matrix_world
            for ei in open_eidxs:
                if ei < 0 or ei >= n_e:
                    continue
                e = bm.edges[ei]
                if e.hide:
                    continue
                p0 = view3d_utils.location_3d_to_region_2d(region, rv3d, mw @ e.verts[0].co)
                p1 = view3d_utils.location_3d_to_region_2d(region, rv3d, mw @ e.verts[1].co)
                if p0 is None or p1 is None:
                    continue
                d_px = _point_to_seg_dist_2d(rx, ry, p0.x, p0.y, p1.x, p1.y)
                if d_px < best_px:
                    best_px = d_px
                    best_b_obj = obj
                    best_b_eidx = ei

        return area, best_b_obj, best_b_eidx

    @staticmethod
    def _edges_are_connected(bm, edge_idxs, start_eidx, end_eidx):
        """Return True if `start_eidx` reaches `end_eidx` via shared vertices strictly within `edge_idxs`."""
        if start_eidx == end_eidx:
            return True
        bm.edges.ensure_lookup_table()
        n_e = len(bm.edges)
        v_to_e = {}
        for ei in edge_idxs:
            if 0 <= ei < n_e and not bm.edges[ei].hide:
                e = bm.edges[ei]
                v_to_e.setdefault(e.verts[0], []).append(ei)
                v_to_e.setdefault(e.verts[1], []).append(ei)
        if start_eidx not in edge_idxs or end_eidx not in edge_idxs:
            return False
        vis = {start_eidx}
        q = deque([start_eidx])
        while q:
            cur = q.popleft()
            if cur == end_eidx:
                return True
            e = bm.edges[cur]
            for v in e.verts:
                for nb in v_to_e.get(v, ()):
                    if nb not in vis:
                        vis.add(nb)
                        q.append(nb)
        return False

    def _compute_hover_edge_path_indices(self, context, obj, hover_eidx):
        """Return `(primary_edge_list, mirrored_full_set)` for hover preview or click execution."""
        bm = bmesh.from_edit_mesh(obj.data)
        bm.edges.ensure_lookup_table()
        anchor_eidx = None
        if self._chain_anchor is not None and self._chain_anchor[0] == obj.name:
            anchor_eidx = self._chain_anchor[1]

        if anchor_eidx is not None and anchor_eidx != hover_eidx:
            path = _find_line_following_edge_path(bm, obj.matrix_world, anchor_eidx, hover_eidx)
        else:
            path = [hover_eidx]

        full_set = set(path)
        if BRUSH_STATE.symmetrize_live:
            axis = getattr(context.scene.better_uv, "symmetrize_axis", "X")
            mmap = self._get_mirror_map(obj, bm, axis, "EDGE", context=context)
            n_e = len(bm.edges)
            mir_ordered = []
            for ei in path:
                mi = mmap.get(ei)
                if mi is not None and 0 <= mi < n_e and not bm.edges[mi].hide:
                    mir_ordered.append(mi)

            mir_set = set(mir_ordered)
            # If any intermediate edge on the opposite side had a local topology difference or missed lookup,
            # automatically bridge the mirrored chain from its first to last edge so it NEVER leaves gaps!
            if len(path) >= 2 and len(mir_ordered) >= 2:
                m_start, m_end = mir_ordered[0], mir_ordered[-1]
                if (len(mir_ordered) < len(path)) or (not self._edges_are_connected(bm, mir_set, m_start, m_end)):
                    bridge = _find_line_following_edge_path(bm, obj.matrix_world, m_start, m_end)
                    if bridge:
                        mir_set.update(bridge)
            full_set.update(mir_set)
        return path, full_set

    def _pick_deletable_edge_under_mouse(self, context, mouse_x, mouse_y):
        """
        Pick a created line edge under `(mouse_x, mouse_y)` when holding Ctrl in Edges mode:
          - Checks BOTH currently drawn yellow edges (`"YELLOW"`) AND created green UV island
            border/slit edges (`"GREEN"`).
          - Includes a 14 px magnetic snap across the hit face and its 1-ring neighborhood so
            Ctrl+Hover / Ctrl+Click hits thin lines effortlessly even on dense meshes!
        Returns `(area, obj, edge_idx, kind)` where `kind` is `"YELLOW"`, `"GREEN"`, or `None`.
        """
        area, hit_obj, hit_eidx = self._pick_edge_under_mouse(context, mouse_x, mouse_y)
        if hit_obj is None or hit_eidx is None:
            return area, None, None, None

        bm = bmesh.from_edit_mesh(hit_obj.data)
        bm.edges.index_update()
        bm.edges.ensure_lookup_table()
        if hit_eidx < 0 or hit_eidx >= len(bm.edges) or bm.edges[hit_eidx].hide:
            return area, None, None, None

        obj_sel = {e.index for e in bm.edges if e.select and not e.hide}
        acc_green = self._accepted_boundary_edges_for_obj(hit_obj.name, bm)

        if hit_eidx in obj_sel:
            return area, hit_obj, hit_eidx, "YELLOW"
        if hit_eidx in acc_green:
            return area, hit_obj, hit_eidx, "GREEN"

        # 14 px magnetic snap to nearby yellow/green edges in the 1-ring of `hit_eidx`
        _, _, region, rv3d = _find_view3d_region_under_mouse(context, mouse_x, mouse_y)
        if region is None or rv3d is None or (not obj_sel and not acc_green):
            return area, None, None, None

        rx = mouse_x - region.x
        ry = mouse_y - region.y
        mw = hit_obj.matrix_world
        hit_e = bm.edges[hit_eidx]
        cand_edges = set()
        for v in hit_e.verts:
            for ne in v.link_edges:
                if not ne.hide and (ne.index in obj_sel or ne.index in acc_green):
                    cand_edges.add(ne)
            for f in v.link_faces:
                if not f.hide:
                    for ne in f.edges:
                        if not ne.hide and (ne.index in obj_sel or ne.index in acc_green):
                            cand_edges.add(ne)

        best_px = 14.0
        best_eidx = None
        best_kind = None
        for ce in cand_edges:
            p0 = view3d_utils.location_3d_to_region_2d(region, rv3d, mw @ ce.verts[0].co)
            p1 = view3d_utils.location_3d_to_region_2d(region, rv3d, mw @ ce.verts[1].co)
            if p0 is None or p1 is None:
                continue
            d_px = _point_to_seg_dist_2d(rx, ry, p0.x, p0.y, p1.x, p1.y)
            if d_px < best_px:
                best_px = d_px
                best_eidx = ce.index
                best_kind = "YELLOW" if ce.index in obj_sel else "GREEN"

        if best_eidx is not None:
            return area, hit_obj, best_eidx, best_kind
        return area, None, None, None

    def _compute_erase_line_target(self, context, obj, hit_eidx, kind):
        """
        Trace the full created line segment (between T-junctions/endpoints, or full closed ring)
        for `hit_eidx`, expanding symmetrically to the full mirrored segment if Live Symmetry is ON!
        """
        bm = bmesh.from_edit_mesh(obj.data)
        bm.edges.index_update()
        bm.edges.ensure_lookup_table()
        if kind == "YELLOW":
            pool = {e.index for e in bm.edges if e.select and not e.hide}
        elif kind == "GREEN":
            pool = self._accepted_boundary_edges_for_obj(obj.name, bm)
        else:
            return set()

        del_edges = _trace_created_line_segment(bm, pool, hit_eidx)
        if not del_edges:
            return set()

        if BRUSH_STATE.symmetrize_live:
            axis = getattr(context.scene.better_uv, "symmetrize_axis", "X")
            mmap = self._get_mirror_map(obj, bm, axis, "EDGE", context=context)
            mir_seeds = {mmap[ei] for ei in del_edges if ei in mmap and mmap[ei] in pool}
            for ms in list(mir_seeds):
                if ms not in del_edges:
                    del_edges.update(_trace_created_line_segment(bm, pool, ms))
        return del_edges

    def _delete_green_line(self, context, obj, del_edges):
        """
        Delete a created green UV island border or internal slit cut (`del_edges`) on `obj`:
          - Seam between 2 accepted islands -> merges them cleanly (preserving any OTHER seams
            between them!) if the merged island unwraps cleanly; otherwise dissolves them back to unaccepted.
          - Internal green slit inside 1 accepted island -> heals the slit if the island unwraps
            cleanly without it; otherwise dissolves the island so no phantom seam appears elsewhere.
          - Outer green border of an accepted island -> dissolves the island and restores initial UVs.
        Records ONE atomic Undo step so `Ctrl+Z` restores the deleted line & UVs immediately!
        """
        if not del_edges:
            return False

        live_objs = self._get_live_objs()
        bm = bmesh.from_edit_mesh(obj.data)
        bm.edges.index_update()
        bm.edges.ensure_lookup_table()
        bm.faces.index_update()
        bm.faces.ensure_lookup_table()
        uv_layer = bm.loops.layers.uv.active

        obj_name = obj.name
        face_to_isl = {}
        orig_slits = {}
        for idx, isl in enumerate(self._accepted_islands):
            if isl["obj_name"] != obj_name or not isl["faces"]:
                continue
            for fi in isl["faces"]:
                face_to_isl[fi] = idx
            orig_slits[idx] = set(isl.get("slits", ())) | _collect_internal_uv_split_edges(bm, uv_layer, isl["faces"])

        n_e = len(bm.edges)
        merge_pairs = set()
        slit_isls = set()
        outer_remove_isls = set()

        for ei in del_edges:
            if ei < 0 or ei >= n_e:
                continue
            e = bm.edges[ei]
            isl_ids = [face_to_isl.get(f.index, -1) for f in e.link_faces]
            acc_ids = sorted({i for i in isl_ids if i >= 0})
            if len(acc_ids) >= 2:
                for k in range(len(acc_ids) - 1):
                    merge_pairs.add((acc_ids[k], acc_ids[k + 1]))
            elif len(acc_ids) == 1:
                isl_id = acc_ids[0]
                if len(isl_ids) == 2 and all(i == isl_id for i in isl_ids):
                    slit_isls.add(isl_id)
                else:
                    outer_remove_isls.add(isl_id)

        if not merge_pairs and not slit_isls and not outer_remove_isls:
            return False

        # Group merged islands via Union-Find
        uf_parent = {}

        def _uf_find(x):
            while uf_parent.get(x, x) != x:
                uf_parent[x] = uf_parent.get(uf_parent[x], uf_parent[x])
                x = uf_parent[x]
            return x

        def _uf_union(a, b):
            ra, rb = _uf_find(a), _uf_find(b)
            if ra != rb:
                uf_parent[rb] = ra

        for a, b in merge_pairs:
            if a not in outer_remove_isls and b not in outer_remove_isls:
                uf_parent.setdefault(a, a)
                uf_parent.setdefault(b, b)
                _uf_union(a, b)
        for s_idx in slit_isls:
            if s_idx not in outer_remove_isls:
                uf_parent.setdefault(s_idx, s_idx)

        groups_by_root = {}
        for idx in uf_parent:
            groups_by_root.setdefault(_uf_find(idx), set()).add(idx)

        affected_isls = set(outer_remove_isls)
        for grp in groups_by_root.values():
            affected_isls.update(grp)

        # Evaluate each merge/slit group: re-unwrap cleanly OR dissolve if removing the cut leaves a closed tube/solid
        new_merged_specs = []  # list of (merged_faces_set, kept_slits_set, preferred_anchors)
        dissolve_faces = set()
        for idx in outer_remove_isls:
            dissolve_faces.update(self._accepted_islands[idx]["faces"])

        for grp in groups_by_root.values():
            merged_faces = set()
            kept_slits = set()
            prefs = []
            for idx in sorted(grp):
                isl = self._accepted_islands[idx]
                merged_faces.update(isl["faces"])
                kept_slits.update(orig_slits.get(idx, ()))
                prefs.extend((b[0], b[1]) for b in isl["boxes"])

            # Preserve any OTHER boundary seam between two different islands in `grp` that was NOT deleted!
            if len(grp) >= 2:
                seen_me = set()
                for fi in merged_faces:
                    if 0 <= fi < len(bm.faces):
                        for e in bm.faces[fi].edges:
                            if e.index in seen_me:
                                continue
                            seen_me.add(e.index)
                            if e.index in del_edges:
                                continue
                            lfs = e.link_faces
                            if len(lfs) == 2:
                                ia = face_to_isl.get(lfs[0].index, -1)
                                ib = face_to_isl.get(lfs[1].index, -1)
                                if ia in grp and ib in grp and ia != ib:
                                    kept_slits.add(e.index)

            kept_slits.difference_update(del_edges)

            if _can_unwrap_cleanly_without_new_cuts(bm, obj.matrix_world, merged_faces, kept_slits=kept_slits):
                new_merged_specs.append((merged_faces, kept_slits, prefs))
            else:
                dissolve_faces.update(merged_faces)

        # Apply island list updates cleanly
        self._clear_last_auto_flip()
        self._accepted_islands = [
            isl for idx, isl in enumerate(self._accepted_islands)
            if idx not in affected_isls
        ]

        if dissolve_faces:
            self._restore_faces_initial_uv(obj, dissolve_faces)

        for merged_faces, kept_slits, prefs in new_merged_specs:
            occ = self._collect_occupied_boxes()
            boxes = _unwrap_custom_patch(
                context,
                live_objs,
                obj,
                merged_faces,
                self._ref_uv_per_m,
                occupied_boxes=occ,
                preferred_anchors=prefs,
                extra_seam_edge_indices=kept_slits if kept_slits else None,
            )
            bm_post = bmesh.from_edit_mesh(obj.data)
            final_slits = _filter_internal_slit_edges(bm_post, merged_faces, kept_slits)
            self._accepted_islands.append({
                "obj_name": obj_name,
                "faces": merged_faces,
                "boxes": boxes,
                "slits": final_slits,
            })

        self._hover_edge_key = None
        self._hover_path_verts = []
        self._hover_erase_verts = []
        self._persist_accepted_islands()
        self._rebuild_gpu_outlines()
        if BRUSH_STATE.mode == "EDGES":
            self._refresh_edge_preview(force=True, context=context)
        new_uv = self._capture_uv_state()
        self._record_current_state_step(new_uv_state=new_uv)
        self._update_header(context)
        _redraw_all(context)
        return True

    def _update_edge_hover(self, context, mouse_x, mouse_y, erase_mode=False):
        """
        Update live 3D hover preview:
          - Normal mode: bright YELLOW preview of hovered edge (or anchor -> hover line + mirror).
          - Ctrl held (`erase_mode=True`): bright RED preview of the full created yellow/green line
            that will be deleted on Ctrl+Click (+ symmetric counterpart if Symmetrize ON!).
        """
        if self._total_faces > 12000:
            now = time.monotonic()
            if (now - self._last_hover_time) < 0.02:
                return
            self._last_hover_time = now

        if erase_mode:
            area, hit_obj, hit_eidx, kind = self._pick_deletable_edge_under_mouse(context, mouse_x, mouse_y)
            new_key = (hit_obj.name, hit_eidx, "ERASE", kind) if (hit_obj is not None and hit_eidx is not None) else (None, None, "ERASE", None)
            if new_key == self._hover_edge_key:
                return
            self._hover_edge_key = new_key
            self._hover_path_verts = []
            if hit_obj is None or hit_eidx is None or kind is None:
                self._hover_erase_verts = []
            else:
                del_edges = self._compute_erase_line_target(context, hit_obj, hit_eidx, kind)
                bm = bmesh.from_edit_mesh(hit_obj.data)
                self._hover_erase_verts = _extract_edges_segments_world(bm, hit_obj.matrix_world, del_edges)
            if area is not None:
                area.tag_redraw()
            else:
                _redraw_all(context)
            return

        area, hit_obj, hit_eidx = self._pick_edge_under_mouse(context, mouse_x, mouse_y)
        new_key = (hit_obj.name, hit_eidx, "DRAW") if (hit_obj is not None and hit_eidx is not None) else None
        if new_key == self._hover_edge_key:
            return
        self._hover_edge_key = new_key
        self._hover_erase_verts = []
        if new_key is None:
            self._hover_path_verts = []
        else:
            _, full_set = self._compute_hover_edge_path_indices(context, hit_obj, hit_eidx)
            bm = bmesh.from_edit_mesh(hit_obj.data)
            self._hover_path_verts = _extract_edges_segments_world(bm, hit_obj.matrix_world, full_set)
        if area is not None:
            area.tag_redraw()
        else:
            _redraw_all(context)

    def _handle_edge_click(self, context, mouse_x, mouse_y, erase=False, full_loop=False):
        """
        Click-Only Line-Following Edges Mode (NO Shift / Ctrl+Shift needed!):
          - First click -> selects that edge (+ mirror if Symmetrize ON) & sets anchor.
          - Next click -> traces strict 1-edge-wide quad-flow line from anchor to clicked edge!
          - Double-click / Alt+click -> selects full clean 1-edge-wide quad loop!
          - Ctrl+click -> deletes the clicked created line (yellow drawn line OR green UV island border/slit)!
          - Clicking the exact anchor / an already-selected edge with no anchor -> deselects that edge cleanly!
          - Auto-resets anchor as soon as a closed enclosed region is formed!
        """
        self._sync_selection_history(context)

        # 0. Ctrl+Click -> Delete entire created line (YELLOW drawn line OR GREEN island border/slit)!
        if erase:
            _, del_obj, del_eidx, kind = self._pick_deletable_edge_under_mouse(context, mouse_x, mouse_y)
            if del_obj is None or del_eidx is None or kind is None:
                return False
            del_edges = self._compute_erase_line_target(context, del_obj, del_eidx, kind)
            if not del_edges:
                return False

            if kind == "GREEN":
                return self._delete_green_line(context, del_obj, del_edges)

            # kind == "YELLOW" -> delete the whole traced drawn line segment (+ symmetric counterpart)
            cur_sel_map = self._get_selected_edges_by_obj()
            obj_sel = set(cur_sel_map.get(del_obj.name, set()))
            obj_sel.difference_update(del_edges)
            if obj_sel:
                cur_sel_map[del_obj.name] = obj_sel
            else:
                cur_sel_map.pop(del_obj.name, None)
            if self._chain_anchor is not None and self._chain_anchor[0] == del_obj.name and self._chain_anchor[1] in del_edges:
                self._chain_anchor = None
            self._set_selected_edges_by_obj(cur_sel_map)
            self._refresh_edge_preview(force=True, sel_edges_map=cur_sel_map, context=context)
            self._hover_edge_key = None
            self._hover_path_verts = []
            self._hover_erase_verts = []
            self._record_current_state_step()
            self._update_header(context)
            _redraw_all(context)
            return True

        _, hit_obj, hit_eidx = self._pick_edge_under_mouse(context, mouse_x, mouse_y)
        if hit_obj is None or hit_eidx is None:
            return False

        now = time.monotonic()
        click_key = (hit_obj.name, hit_eidx)
        is_dbl_click = (click_key == self._last_click_key) and ((now - self._last_click_time) <= 0.36)
        self._last_click_key = click_key
        self._last_click_time = now

        bm = bmesh.from_edit_mesh(hit_obj.data)
        bm.edges.index_update()
        bm.edges.ensure_lookup_table()
        if hit_eidx < 0 or hit_eidx >= len(bm.edges) or bm.edges[hit_eidx].hide:
            return False

        cur_sel_map = self._get_selected_edges_by_obj()
        obj_sel = set(cur_sel_map.get(hit_obj.name, set()))
        axis = getattr(context.scene.better_uv, "symmetrize_axis", "X")
        mmap = self._get_mirror_map(hit_obj, bm, axis, "EDGE", context=context) if BRUSH_STATE.symmetrize_live else None

        def expand_sym(edge_idxs):
            out = set(edge_idxs)
            if mmap:
                n_e = len(bm.edges)
                for ei in list(out):
                    mi = mmap.get(ei)
                    if mi is not None and 0 <= mi < n_e and not bm.edges[mi].hide:
                        out.add(mi)
            return out

        # 1. Double-click or Alt+Click -> Full clean 1-edge-wide quad loop!
        if full_loop or is_dbl_click:
            loop_idxs = _trace_quad_edge_loop(bm, hit_eidx)
            obj_sel.update(expand_sym(loop_idxs))
            cur_sel_map[hit_obj.name] = obj_sel
            self._chain_anchor = None
            self._set_selected_edges_by_obj(cur_sel_map)
            self._refresh_edge_preview(force=True, sel_edges_map=cur_sel_map, context=context)
            self._hover_edge_key = None
            self._hover_path_verts = []
            self._hover_erase_verts = []
            if not self._try_auto_create_from_edges(context, cur_sel_map):
                self._clear_last_auto_flip()
                self._record_current_state_step()
                self._update_header(context)
                _redraw_all(context)
            return True

        # 2. Clicking an already-selected yellow edge WITHOUT Ctrl when starting a new chain
        #    -> sets it as the new branch anchor cleanly (NEVER accidentally deletes an edge; use Ctrl+Click to delete!)
        anchor_same = (self._chain_anchor == click_key)
        no_anchor = (self._chain_anchor is None) or (self._chain_anchor[0] != hit_obj.name)
        if hit_eidx in obj_sel and (anchor_same or no_anchor):
            self._chain_anchor = None if anchor_same else click_key
            self._hover_edge_key = None
            self._hover_path_verts = []
            self._hover_erase_verts = []
            self._update_header(context)
            _redraw_all(context)
            return True

        # 3. Normal Click -> Add edge OR trace exact 1-edge-wide quad-flow line from anchor!
        hit_was_selected = (hit_eidx in obj_sel)
        _, full_add = self._compute_hover_edge_path_indices(context, hit_obj, hit_eidx)
        obj_sel.update(full_add)
        cur_sel_map[hit_obj.name] = obj_sel

        self._set_selected_edges_by_obj(cur_sel_map)
        self._refresh_edge_preview(force=True, sel_edges_map=cur_sel_map, context=context)
        self._hover_edge_key = None
        self._hover_path_verts = []
        self._hover_erase_verts = []

        # Auto-create UV island(s) IMMEDIATELY as soon as a closed loop or complete boundary-to-boundary cut completes!
        if self._try_auto_create_from_edges(context, cur_sel_map):
            return True

        self._clear_last_auto_flip()
        if hit_was_selected:
            self._chain_anchor = None
        else:
            self._chain_anchor = click_key

        self._record_current_state_step()
        self._update_header(context)
        _redraw_all(context)
        return True

    def _capture_uv_state(self):
        """Capture immutable snapshot of accepted islands + exact UV coords of touched faces."""
        obj_map = self._get_live_obj_map()
        touched = self._all_touched_faces_by_obj()
        uv_snap = {}

        for obj_name, fidxs in touched.items():
            obj = obj_map.get(obj_name)
            if obj is None:
                continue
            bm = bmesh.from_edit_mesh(obj.data)
            bm.faces.ensure_lookup_table()
            uv_layer = bm.loops.layers.uv.verify()
            n_f = len(bm.faces)
            f_map = {}
            for fi in fidxs:
                if 0 <= fi < n_f:
                    f_map[fi] = tuple(lp[uv_layer].uv.copy() for lp in bm.faces[fi].loops)
            uv_snap[obj_name] = f_map

        return {
            "accepted_islands": tuple(
                {"obj_name": isl["obj_name"], "faces": frozenset(isl["faces"]), "boxes": tuple(isl["boxes"]), "slits": frozenset(isl.get("slits", ()))}
                for isl in self._accepted_islands
            ),
            "uv_snap": uv_snap,
        }

    def _make_full_snapshot(self, uv_state=None):
        """Build a lightweight full snapshot sharing the immutable `uv_state` reference (O(1) for selection steps)."""
        mode = BRUSH_STATE.mode
        sel_faces = self._freeze_sel_map(self._get_selected_faces_by_obj()) if mode == "SELECT" else ()
        sel_edges = self._freeze_sel_map(self._get_selected_edges_by_obj()) if mode == "EDGES" else ()
        return {
            "mode": mode,
            "uv_state": self._current_uv_state if uv_state is None else uv_state,
            "selected_faces": sel_faces,
            "selected_edges": sel_edges,
            "edge_alt_idx": self._edge_alt_idx if mode == "EDGES" else 0,
            "chain_anchor": self._chain_anchor if mode == "EDGES" else None,
        }

    def _record_current_state_step(self, new_uv_state=None):
        """Push the previous snapshot onto `_undo_stack` and advance `_current_snap` to the new live state."""
        if new_uv_state is not None:
            self._current_uv_state = new_uv_state
        new_snap = self._make_full_snapshot()
        if self._current_snap is not None:
            same = (
                new_snap["mode"] == self._current_snap["mode"]
                and new_snap["uv_state"] is self._current_snap["uv_state"]
                and new_snap["selected_faces"] == self._current_snap["selected_faces"]
                and new_snap["selected_edges"] == self._current_snap["selected_edges"]
                and new_snap["edge_alt_idx"] == self._current_snap["edge_alt_idx"]
            )
            if same:
                self._current_snap["chain_anchor"] = new_snap["chain_anchor"]
                return False
            self._undo_stack.append(self._current_snap)
            if len(self._undo_stack) > 150:
                self._undo_stack.pop(0)
            self._redo_stack.clear()
        self._current_snap = new_snap
        return True

    def _get_mirror_map(self, obj, bm, axis, mode, context=None):
        """
        Lazily build and cache `{idx: mirrored_idx}` for `(obj, axis, mode)` — O(1) lookup on every click.
        Shares a single cached vertex-symmetry KDTree result between EDGE and FACE maps!
        """
        if self._sym_cache is None:
            self._sym_cache = {}
        topo = (len(bm.verts), len(bm.edges), len(bm.faces))
        key = (obj.name, axis, mode, *topo)
        mmap = self._sym_cache.get(key)
        if mmap is not None:
            return mmap

        show_prog = (context is not None) and (len(bm.verts) > 4000) and (not uv_utils.PROGRESS_STATE.active)
        if show_prog:
            uv_utils.PROGRESS_STATE.begin(
                context, "Symmetrize", f"Computing symmetry map ({axis})...", 0.20, cancellable=False, set_header=False
            )
        try:
            v_key = ("VERT_INFO", obj.name, axis, *topo)
            v_info = self._sym_cache.get(v_key)
            if v_info is None:
                v_info = uv_utils.build_vertex_symmetry_map(bm, axis=axis, include_hidden=True)
                self._sym_cache[v_key] = v_info
            if show_prog:
                uv_utils.PROGRESS_STATE.update(context, 0.70, f"Indexing {mode.lower()}...", set_header=False)
            mmap = uv_utils.build_symmetry_mirror_map(bm, axis=axis, mode=mode, vert_mirror_info=v_info, include_hidden=True)
            self._sym_cache[key] = mmap
            return mmap
        finally:
            if show_prog:
                uv_utils.PROGRESS_STATE.end(context, clear_header=False)

    def _apply_live_symmetry_diff(self, context, mode, cur_map, prev_frozen, force_additive=False):
        """Bidirectional live symmetry sync for native selections (Select Mode & Box/Circle/Alt+A in Edges Mode)."""
        axis = getattr(context.scene.better_uv, "symmetrize_axis", "X")
        prev_dict = {k: set(v) for k, v in prev_frozen}
        sel_kind = "EDGE" if mode == "EDGES" else "FACE"
        plain_replace = bool(self._last_lmb_plain) or force_additive
        updated_map = {k: set(v) for k, v in cur_map.items()}
        any_changed = False

        for obj in self._get_live_objs():
            name = obj.name
            cur_set = updated_map.get(name, set())
            prev_set = prev_dict.get(name, set())
            if (not force_additive) and cur_set == prev_set:
                continue

            bm = bmesh.from_edit_mesh(obj.data)
            mmap = self._get_mirror_map(obj, bm, axis, sel_kind, context=context)
            if not mmap:
                continue

            added = cur_set - prev_set
            removed = prev_set - cur_set

            if force_additive or plain_replace or added:
                target = set(cur_set)
                for idx in cur_set:
                    m_idx = mmap.get(idx)
                    if m_idx is not None:
                        target.add(m_idx)
            elif removed:
                target = set(cur_set)
                for idx in removed:
                    m_idx = mmap.get(idx)
                    if m_idx is not None:
                        target.discard(m_idx)
            else:
                continue

            if target != cur_set:
                any_changed = True
                if target:
                    updated_map[name] = target
                else:
                    updated_map.pop(name, None)

                if sel_kind == "EDGE":
                    bm.edges.index_update()
                    bm.edges.ensure_lookup_table()
                    n_e = len(bm.edges)
                    for f in bm.faces:
                        f.select = False
                    for ei in (target - cur_set):
                        if 0 <= ei < n_e and not bm.edges[ei].hide:
                            e = bm.edges[ei]
                            e.select = True
                            e.verts[0].select = True
                            e.verts[1].select = True
                    for ei in (cur_set - target):
                        if 0 <= ei < n_e:
                            bm.edges[ei].select = False
                else:
                    bm.faces.index_update()
                    bm.faces.ensure_lookup_table()
                    n_f = len(bm.faces)
                    for fi in (target - cur_set):
                        if 0 <= fi < n_f and not bm.faces[fi].hide:
                            f = bm.faces[fi]
                            f.select = True
                            for lp in f.loops:
                                lp.vert.select = True
                                lp.edge.select = True
                    for fi in (cur_set - target):
                        if 0 <= fi < n_f:
                            bm.faces[fi].select = False
                    bm.select_flush_mode()
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

        self._last_lmb_plain = False
        if any_changed:
            return updated_map
        return cur_map

    def _get_hidden_faces_map(self):
        out = {}
        for obj in self._get_live_objs():
            bm = bmesh.from_edit_mesh(obj.data)
            bm.faces.index_update()
            h = frozenset(f.index for f in bm.faces if f.hide)
            if h:
                out[obj.name] = h
        return out

    def _sync_visibility_change(self, context, force=False):
        """
        Detect ANY Hide (`H` / `Shift+H`) or Reveal (`Alt+H` / Menu) change live:
          - Rebuilds visible-face BVHTrees immediately so clicks pass straight through hidden openings!
          - If faces were just UNHIDDEN (e.g. via Blender menu `reveal(select=True)`), strips the
            automatic selection that Blender puts on newly revealed geometry so it NEVER floods
            `Edges`/`Select` mode or creates an unwanted UV island!
          - Rebuilds green outlines & clears stale hover/anchor without touching any accepted island!
        """
        cur_map = self._get_hidden_faces_map()
        prev_map = self._hidden_faces_map or {}
        if (not force) and cur_map == prev_map:
            return False

        self._hidden_faces_map = cur_map
        all_names = set(prev_map.keys()) | set(cur_map.keys())
        obj_map = self._get_live_obj_map()

        for obj_name in all_names:
            obj = obj_map.get(obj_name)
            if obj is None:
                continue
            prev_h = prev_map.get(obj_name, frozenset())
            cur_h = cur_map.get(obj_name, frozenset())
            if (not force) and prev_h == cur_h:
                continue

            bm = bmesh.from_edit_mesh(obj.data)
            bm.faces.index_update()
            bm.faces.ensure_lookup_table()
            bm.edges.index_update()
            bm.edges.ensure_lookup_table()

            # Rebuild visible-only BVHTree & open-rim edge cache so raycasts match visibility immediately!
            if self._bvhs is not None:
                self._bvhs[obj_name] = _build_visible_face_bvh(bm)
            if self._open_boundary_edges is not None:
                self._open_boundary_edges[obj_name] = [
                    e.index for e in bm.edges if (not e.hide) and sum(1 for lf in e.link_faces if not lf.hide) == 1
                ]

            # If faces were just REVEALED (`prev_h - cur_h`), strip Blender's auto-reveal selection
            # so newly unhidden geometry never pollutes our edge/face selection or creates a bogus island!
            revealed = prev_h - cur_h
            if revealed and self._current_snap is not None:
                mode = BRUSH_STATE.mode
                if mode == "EDGES":
                    keep_e = dict(self._current_snap["selected_edges"]).get(obj_name, frozenset())
                    for f in bm.faces:
                        f.select = False
                    for e in bm.edges:
                        e.select = (e.index in keep_e) and (not e.hide)
                    for v in bm.verts:
                        v.select = False
                    for ei in keep_e:
                        if 0 <= ei < len(bm.edges) and not bm.edges[ei].hide:
                            e = bm.edges[ei]
                            e.verts[0].select = True
                            e.verts[1].select = True
                else:
                    keep_f = dict(self._current_snap["selected_faces"]).get(obj_name, frozenset())
                    for fi in revealed:
                        if 0 <= fi < len(bm.faces) and fi not in keep_f:
                            f = bm.faces[fi]
                            f.select = False
                            for lp in f.loops:
                                lp.edge.select = False
                                lp.vert.select = False
                    for fi in keep_f:
                        if 0 <= fi < len(bm.faces) and not bm.faces[fi].hide:
                            f = bm.faces[fi]
                            f.select = True
                            for lp in f.loops:
                                lp.edge.select = True
                                lp.vert.select = True
                    bm.select_flush_mode()
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

            # If chain anchor edge just got hidden, release it cleanly
            if self._chain_anchor is not None and self._chain_anchor[0] == obj_name:
                aei = self._chain_anchor[1]
                if aei < 0 or aei >= len(bm.edges) or bm.edges[aei].hide:
                    self._chain_anchor = None

        self._hover_edge_key = None
        self._hover_path_verts = []
        self._hover_erase_verts = []
        self._rebuild_gpu_outlines()
        if BRUSH_STATE.mode == "EDGES":
            self._refresh_edge_preview(force=True, context=context)
        self._update_header(context)
        _redraw_all(context)
        return True

    def _sync_external_uv_reset(self, context):
        """
        Lightweight O(num_islands) check on TIMER: if the user runs Blender's native `UV -> Reset`
        or recreates the UV Map while inside `Edges`/`Select` mode, immediately prune any reset
        island markers and clear their green lines!
        """
        if not self._accepted_islands:
            return False
        obj_map = self._get_live_obj_map()
        bm_cache = {}
        kept = []
        removed_any = False

        for isl in self._accepted_islands:
            obj = obj_map.get(isl["obj_name"])
            if obj is None or not isl["faces"]:
                removed_any = True
                continue
            bm_entry = bm_cache.get(obj.name)
            if bm_entry is None:
                bm = bmesh.from_edit_mesh(obj.data)
                bm.faces.ensure_lookup_table()
                uv_layer = bm.loops.layers.uv.active
                bm_entry = (bm, uv_layer)
                bm_cache[obj.name] = bm_entry
            bm, uv_layer = bm_entry
            if uv_layer is None:
                removed_any = True
                continue

            # Fast probe: check 1 representative face first (0.001 ms!) before full-island validation
            n_f = len(bm.faces)
            sample_fi = next((fi for fi in isl["faces"] if 0 <= fi < n_f), None)
            if sample_fi is None:
                removed_any = True
                continue
            if _is_face_uv_reset_or_empty(bm.faces[sample_fi], uv_layer):
                if not _is_persisted_island_uv_valid(bm, uv_layer, isl["faces"], check_boundary_weld=False):
                    removed_any = True
                    continue
            kept.append(isl)

        if not removed_any:
            return False

        self._clear_last_auto_flip()
        self._accepted_islands = kept
        self._persist_accepted_islands()
        self._rebuild_gpu_outlines()
        if BRUSH_STATE.mode == "EDGES":
            self._refresh_edge_preview(force=True, context=context)
        new_uv = self._capture_uv_state()
        self._record_current_state_step(new_uv_state=new_uv)
        self._update_header(context)
        _redraw_all(context)
        return True

    def _sync_selection_history(self, context=None):
        """
        Detect ANY native Blender selection change (e.g. Select mode clicks, Box/Circle select, A/Alt+A),
        apply LIVE bidirectional symmetry when ON, update enclosed preview, and record a 1-step Undo entry!
        """
        if self._current_snap is None:
            self._current_snap = self._make_full_snapshot()
            return False

        mode = BRUSH_STATE.mode
        live_sym = bool(BRUSH_STATE.symmetrize_live) and (context is not None)
        axis_changed = False
        if live_sym:
            cur_axis = getattr(context.scene.better_uv, "symmetrize_axis", "X")
            if cur_axis != self._last_sym_axis:
                self._last_sym_axis = cur_axis
                axis_changed = True

        if mode == "SELECT":
            sel_map = self._get_selected_faces_by_obj()
            frozen = self._freeze_sel_map(sel_map)
            prev_f = self._current_snap["selected_faces"]
            if frozen != prev_f or axis_changed:
                if live_sym:
                    sel_map = self._apply_live_symmetry_diff(
                        context, "SELECT", sel_map, prev_f, force_additive=axis_changed
                    )
                    frozen = self._freeze_sel_map(sel_map)
                BRUSH_STATE.selected_face_count = sum(len(v) for _, v in frozen)
                return self._record_current_state_step()
            BRUSH_STATE.selected_face_count = sum(len(v) for _, v in frozen)
            return False

        # EDGES mode
        edge_map = self._get_selected_edges_by_obj()
        frozen_e = self._freeze_sel_map(edge_map)
        prev_e = self._current_snap["selected_edges"]
        if frozen_e != prev_e or axis_changed:
            # Anti-freeze bulk-selection guard: reject accidental Select All / Invert / Linked
            # triggered from Blender's top Select menu so massive edge selections NEVER freeze Blender!
            if not axis_changed and frozen_e != prev_e:
                prev_dict = {k: set(v) for k, v in prev_e}
                bulk_blocked = False
                for obj in self._get_live_objs():
                    cur_s = edge_map.get(obj.name)
                    if not cur_s:
                        continue
                    prev_s = prev_dict.get(obj.name, set())
                    added_n = len(cur_s - prev_s)
                    if added_n <= 0:
                        continue
                    bm_chk = bmesh.from_edit_mesh(obj.data)
                    vis_e_cnt = sum(1 for e in bm_chk.edges if not e.hide)
                    if (
                        (vis_e_cnt > 0 and len(cur_s) >= vis_e_cnt)
                        or (vis_e_cnt > 24 and len(cur_s) >= int(vis_e_cnt * 0.40))
                        or added_n > 800
                    ):
                        bulk_blocked = True
                        break
                if bulk_blocked:
                    self._set_selected_edges_by_obj(prev_dict)
                    BRUSH_STATE.selected_edge_count = sum(len(v) for v in prev_dict.values())
                    self.report({"WARNING"}, "Select All / bulk selection is disabled in Edges Mode.")
                    return False

            if live_sym:
                edge_map = self._apply_live_symmetry_diff(
                    context, "EDGES", edge_map, prev_e, force_additive=axis_changed
                )
                frozen_e = self._freeze_sel_map(edge_map)
            if not frozen_e:
                self._chain_anchor = None
            BRUSH_STATE.selected_edge_count = sum(len(v) for _, v in frozen_e)
            self._refresh_edge_preview(force=True, sel_edges_map=edge_map, context=context)
            return self._record_current_state_step()
        BRUSH_STATE.selected_edge_count = sum(len(v) for _, v in frozen_e)
        return False

    def _restore_uv_state_only(self, target_uv):
        """Restore accepted islands & UV coordinates from an immutable `uv_state` snapshot."""
        old_touched = self._all_touched_faces_by_obj()
        self._accepted_islands = [
            {"obj_name": isl["obj_name"], "faces": set(isl["faces"]), "boxes": list(isl["boxes"]), "slits": set(isl.get("slits", ()))}
            for isl in target_uv["accepted_islands"]
        ]

        new_uv_snap = target_uv["uv_snap"]
        obj_map = self._get_live_obj_map()
        all_obj_names = set(old_touched.keys()) | set(new_uv_snap.keys())

        for obj_name in all_obj_names:
            obj = obj_map.get(obj_name)
            if obj is None:
                continue
            bm = bmesh.from_edit_mesh(obj.data)
            bm.faces.ensure_lookup_table()
            uv_layer = bm.loops.layers.uv.verify()
            n_f = len(bm.faces)

            restored_map = new_uv_snap.get(obj_name, {})
            init_map = self._initial_uvs.get(obj_name, {})

            for fi in old_touched.get(obj_name, set()):
                if fi not in restored_map and 0 <= fi < n_f and fi in init_map:
                    f = bm.faces[fi]
                    orig = init_map[fi]
                    if len(f.loops) == len(orig):
                        for lp, ouv in zip(f.loops, orig):
                            lp[uv_layer].uv = ouv.copy()

            for fi, uvs in restored_map.items():
                if 0 <= fi < n_f:
                    f = bm.faces[fi]
                    if len(f.loops) == len(uvs):
                        for lp, ouv in zip(f.loops, uvs):
                            lp[uv_layer].uv = ouv.copy()

            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

        self._current_uv_state = target_uv
        self._persist_accepted_islands()
        self._rebuild_gpu_outlines()

    def _apply_full_snapshot(self, context, snap):
        """Restore exact mode, accepted islands, UVs (only if changed), selection, and chain anchor from `snap`."""
        self._clear_last_auto_flip()
        uv_changed = (snap["uv_state"] is not self._current_uv_state)
        if uv_changed:
            self._restore_uv_state_only(snap["uv_state"])

        target_mode = snap["mode"]
        BRUSH_STATE.mode = target_mode
        ts = getattr(getattr(context, "scene", None), "tool_settings", None)
        if ts is not None:
            try:
                ts.mesh_select_mode = (False, True, False) if target_mode == "EDGES" else (False, False, True)
            except Exception:
                pass

        if target_mode == "SELECT":
            self._clear_edge_preview()
            self._set_selected_faces_by_obj(dict(snap["selected_faces"]))
        else:
            edge_map = {k: set(v) for k, v in snap["selected_edges"]}
            self._chain_anchor = snap.get("chain_anchor")
            self._hover_edge_key = None
            self._hover_path_verts = []
            self._set_selected_edges_by_obj(edge_map)
            self._refresh_edge_preview(force=True, sel_edges_map=edge_map, context=context)
            saved_alt = snap.get("edge_alt_idx", 0)
            if saved_alt != self._edge_alt_idx:
                self._edge_alt_idx = saved_alt
                self._rebuild_edge_preview_gpu()

        self._current_snap = snap
        self._update_header(context)
        _redraw_all(context)

    def _perform_undo(self, context):
        self._sync_selection_history(context)
        if not self._undo_stack:
            return False
        self._redo_stack.append(self._current_snap)
        snap = self._undo_stack.pop()
        self._apply_full_snapshot(context, snap)
        return True

    def _perform_redo(self, context):
        self._sync_selection_history(context)
        if not self._redo_stack:
            return False
        self._undo_stack.append(self._current_snap)
        snap = self._redo_stack.pop()
        self._apply_full_snapshot(context, snap)
        return True

    def _clear_edge_preview(self):
        self._chain_anchor = None
        self._hover_edge_key = None
        self._hover_path_verts = []
        self._hover_erase_verts = []
        self._edge_sel_sig = None
        self._edge_candidates = {}
        self._edge_slit_maps = {}
        self._edge_alt_idx = 0
        self._edge_preview_map = {}
        self._edge_fill_tris = []
        self._edge_outline_verts = []
        BRUSH_STATE.selected_edge_count = 0
        BRUSH_STATE.enclosed_face_count = 0
        BRUSH_STATE.enclosed_alt_count = 0

    def _rebuild_edge_preview_gpu(self):
        fill_tris = []
        outlines = []
        preview_map = {}
        obj_map = self._get_live_obj_map()
        max_alts = 0

        for obj_name, cands in (self._edge_candidates or {}).items():
            if not cands or obj_name not in obj_map:
                continue
            max_alts = max(max_alts, len(cands))
            chosen = cands[self._edge_alt_idx % len(cands)]
            if not chosen:
                continue
            preview_map[obj_name] = chosen
            obj = obj_map[obj_name]
            bm = bmesh.from_edit_mesh(obj.data)
            fill_tris.extend(_extract_face_triangles_world(bm, obj.matrix_world, chosen))
            outlines.extend(_extract_boundary_segments_world(bm, obj.matrix_world, chosen))

        self._edge_preview_map = preview_map
        self._edge_fill_tris = fill_tris
        self._edge_outline_verts = outlines
        BRUSH_STATE.enclosed_face_count = sum(len(s) for s in preview_map.values())
        BRUSH_STATE.enclosed_alt_count = max_alts

    def _refresh_edge_preview(self, force=False, sel_edges_map=None, context=None):
        """Recompute enclosed faces inside currently selected edges whenever edge selection changes."""
        if sel_edges_map is None:
            sel_edges_map = self._get_selected_edges_by_obj()
        sig = self._freeze_sel_map(sel_edges_map)
        if (not force) and sig == self._edge_sel_sig:
            return False

        self._edge_sel_sig = sig
        self._edge_alt_idx = 0
        BRUSH_STATE.selected_edge_count = sum(len(v) for _, v in sig)

        axis_obj = getattr(getattr(context, "scene", None), "better_uv", None)
        sym_axis = getattr(axis_obj, "symmetrize_axis", self._last_sym_axis) if axis_obj else self._last_sym_axis
        use_sym = bool(BRUSH_STATE.symmetrize_live)

        obj_map = self._get_live_obj_map()
        cands_by_obj = {}
        slits_by_obj = {}
        for obj_name, eidxs in sel_edges_map.items():
            obj = obj_map.get(obj_name)
            if obj is None or not eidxs:
                continue
            bm = bmesh.from_edit_mesh(obj.data)
            acc = self._accepted_faces_for_obj(obj_name)
            acc_b_edges = self._accepted_boundary_edges_for_obj(obj_name, bm)
            f_mmap = self._get_mirror_map(obj, bm, sym_axis, "FACE", context=context) if use_sym else None
            cands, s_map = _detect_enclosed_regions_with_slits(
                bm,
                obj.matrix_world,
                eidxs,
                accepted_faces_set=acc,
                accepted_boundary_edge_indices=acc_b_edges,
                face_mirror_map=f_mmap,
            )
            if cands:
                cands_by_obj[obj_name] = cands
            if s_map:
                slits_by_obj[obj_name] = s_map

        self._edge_candidates = cands_by_obj
        self._edge_slit_maps = slits_by_obj
        self._rebuild_edge_preview_gpu()
        return True

    def _clear_last_auto_flip(self):
        self._last_auto_flip = None
        BRUSH_STATE.can_flip_last = False

    def _has_new_non_green_edges(self, sel_edges_map):
        """Return True if `sel_edges_map` includes at least 1 newly drawn edge NOT already on a green island border."""
        obj_map = self._get_live_obj_map()
        for obj_name, eidxs in (sel_edges_map or {}).items():
            obj = obj_map.get(obj_name)
            if obj is None or not eidxs:
                continue
            bm = bmesh.from_edit_mesh(obj.data)
            acc_b = self._accepted_boundary_edges_for_obj(obj_name, bm)
            if set(eidxs) - acc_b:
                return True
        return False

    def _try_auto_create_from_edges(self, context, sel_edges_map):
        """
        If `self._edge_preview_map` holds a freshly closed shape / complete cut (with at least 1 new
        non-green edge so clicking a green border to start a new cut never fires prematurely!),
        immediately create the UV island(s) WITHOUT requiring the user to press `Create Island`!
        Preserves alternate candidates in `_last_auto_flip` so `[I] Flip Side` still works right after!
        """
        if not self._edge_preview_map:
            return False
        if not self._has_new_non_green_edges(sel_edges_map):
            return False

        # Verify this preview creates a genuinely NEW island/sub-island OR slices an existing island
        # with new slit seam(s) — so carving a closed loop INSIDE an already-created UV island auto-creates
        # immediately, while never endlessly re-creating an identical unchanged island!
        is_meaningful_change = False
        for obj_name, fidxs in self._edge_preview_map.items():
            fset_cand = set(fidxs)
            has_slit = bool((self._edge_slit_maps or {}).get(obj_name, {}).get(frozenset(fidxs)))
            if has_slit:
                is_meaningful_change = True
                break
            already_exact = any(
                isl["obj_name"] == obj_name and isl["faces"] == fset_cand
                for isl in self._accepted_islands
            )
            if not already_exact:
                is_meaningful_change = True
                break
        if not is_meaningful_change:
            return False

        # Save alternate candidates so pressing [I] Flip Side right after auto-create swaps cleanly!
        cands_copy = {k: [set(c) for c in v] for k, v in (self._edge_candidates or {}).items() if v}
        slits_copy = {k: {fk: set(ev) for fk, ev in v.items()} for k, v in (self._edge_slit_maps or {}).items()}
        max_alts = max((len(v) for v in cands_copy.values()), default=0)

        slits_for_commit = {}
        for obj_name, fidxs in self._edge_preview_map.items():
            s = slits_copy.get(obj_name, {}).get(frozenset(fidxs))
            if s:
                slits_for_commit[obj_name] = set(s)

        prev_uv_before = self._current_uv_state
        ok = self._commit_face_map_as_islands(
            context,
            self._edge_preview_map,
            slit_edges_map=slits_for_commit,
            sync_before=False,
        )
        if ok and max_alts >= 2:
            self._last_auto_flip = {
                "prev_uv_state": prev_uv_before,
                "cands": cands_copy,
                "slits": slits_copy,
                "alt_idx": self._edge_alt_idx,
            }
            BRUSH_STATE.can_flip_last = True
        else:
            self._clear_last_auto_flip()
        return ok

    def _flip_edge_enclosed_side(self, context):
        """Cycle between alternative enclosed regions — works BOTH on live cyan preview AND right after Auto-Create!"""
        self._sync_selection_history(context)

        # Case 1: Live cyan preview has 2+ candidates
        if self._edge_candidates:
            max_alts = max((len(c) for c in self._edge_candidates.values()), default=0)
            if max_alts >= 2:
                self._edge_alt_idx = (self._edge_alt_idx + 1) % max_alts
                self._rebuild_edge_preview_gpu()
                self._record_current_state_step()
                self._update_header(context)
                _redraw_all(context)
                return True

        # Case 2: Immediately after Auto-Create -> swap that just-created island to the alternate side!
        if self._last_auto_flip is not None:
            info = self._last_auto_flip
            cands_by_obj = info["cands"]
            slits_by_obj = info["slits"]
            max_alts = max((len(c) for c in cands_by_obj.values()), default=0)
            if max_alts >= 2:
                next_alt = (info["alt_idx"] + 1) % max_alts
                # Restore exact UV & accepted-island state from right before the auto-create
                self._restore_uv_state_only(info["prev_uv_state"])
                face_map = {}
                slit_map = {}
                for obj_name, cands in cands_by_obj.items():
                    chosen = set(cands[next_alt % len(cands)])
                    if chosen:
                        face_map[obj_name] = chosen
                        s = slits_by_obj.get(obj_name, {}).get(frozenset(chosen))
                        if s:
                            slit_map[obj_name] = set(s)
                if face_map and self._commit_face_map_as_islands(
                    context, face_map, slit_edges_map=slit_map, sync_before=False
                ):
                    info["alt_idx"] = next_alt
                    self._last_auto_flip = info
                    BRUSH_STATE.can_flip_last = True
                    self._update_header(context)
                    _redraw_all(context)
                    return True
        return False

    def _toggle_symmetry(self, context):
        """Toggle Live Symmetry Selection ON / OFF."""
        self._sync_selection_history(context)
        BRUSH_STATE.symmetrize_live = not BRUSH_STATE.symmetrize_live
        axis = getattr(context.scene.better_uv, "symmetrize_axis", "X")
        self._last_sym_axis = axis
        self._hover_edge_key = None
        self._hover_path_verts = []
        self._hover_erase_verts = []

        if BRUSH_STATE.symmetrize_live:
            mode = BRUSH_STATE.mode
            live_objs = self._get_live_objs()
            if self._total_faces > 4000 and live_objs:
                uv_utils.PROGRESS_STATE.begin(
                    context, "Symmetrize", f"Preparing symmetry ({axis})...", 0.15, cancellable=False, set_header=False
                )
                try:
                    n_lo = max(1, len(live_objs))
                    for oi, o in enumerate(live_objs):
                        bm = bmesh.from_edit_mesh(o.data)
                        self._get_mirror_map(o, bm, axis, "EDGE" if mode == "EDGES" else "FACE")
                        if mode == "EDGES":
                            self._get_mirror_map(o, bm, axis, "FACE")
                        uv_utils.PROGRESS_STATE.update(
                            context, 0.15 + 0.80 * ((oi + 1) / n_lo), f"Symmetry ready ({o.name})", set_header=False
                        )
                finally:
                    uv_utils.PROGRESS_STATE.end(context, clear_header=False)
            if mode == "EDGES":
                edge_map = self._get_selected_edges_by_obj()
                if edge_map:
                    edge_map = self._apply_live_symmetry_diff(
                        context, "EDGES", edge_map, self._current_snap["selected_edges"], force_additive=True
                    )
                    BRUSH_STATE.selected_edge_count = sum(len(v) for v in edge_map.values())
                    self._refresh_edge_preview(force=True, sel_edges_map=edge_map, context=context)
                    if not self._try_auto_create_from_edges(context, edge_map):
                        self._record_current_state_step()
            else:
                sel_map = self._get_selected_faces_by_obj()
                if sel_map:
                    sel_map = self._apply_live_symmetry_diff(
                        context, "SELECT", sel_map, self._current_snap["selected_faces"], force_additive=True
                    )
                    BRUSH_STATE.selected_face_count = sum(len(v) for v in sel_map.values())
                    self._record_current_state_step()
            self.report({"INFO"}, f"Live Symmetry ON ({axis} axis).")
        else:
            if BRUSH_STATE.mode == "EDGES":
                self._refresh_edge_preview(force=True, context=context)
            self.report({"INFO"}, "Live Symmetry OFF.")

        self._update_header(context)
        _redraw_all(context)
        return BRUSH_STATE.symmetrize_live

    def _switch_mode(self, context, new_mode, initial=False):
        """Switch seamlessly between SELECT (faces) and EDGES (click-only line-following edges)."""
        new_mode = "EDGES" if new_mode == "EDGES" else "SELECT"
        if (not initial) and BRUSH_STATE.mode == new_mode:
            return

        if not initial:
            self._sync_selection_history(context)

        if new_mode != "EDGES":
            self._clear_edge_preview()

        ts = getattr(getattr(context, "scene", None), "tool_settings", None)
        if ts is not None:
            try:
                ts.use_uv_select_sync = True
            except Exception:
                pass

        if new_mode == "SELECT":
            BRUSH_STATE.mode = "SELECT"
            if ts is not None:
                try:
                    ts.mesh_select_mode = (False, False, True)
                except Exception:
                    pass
            # Always clear ANY pre-existing vertex/edge/face selection upon entering or switching to Select Mode!
            self._deselect_all_mesh()
            self._clear_edge_preview()
        else:
            BRUSH_STATE.mode = "EDGES"
            if ts is not None:
                try:
                    ts.mesh_select_mode = (False, True, False)
                except Exception:
                    pass
            # Always clear ANY pre-existing vertex/edge/face selection upon entering or switching to Edges Mode!
            self._deselect_all_mesh()
            self._clear_edge_preview()
            self._refresh_edge_preview(force=True, context=context)

        if not initial:
            self._current_snap = self._make_full_snapshot()

        self._update_header(context)
        _redraw_all(context)

    def _rebuild_gpu_outlines(self):
        acc_v = []
        obj_map = self._get_live_obj_map()

        for isl in self._accepted_islands:
            fidxs = isl["faces"]
            obj_name = isl["obj_name"]
            if not fidxs or obj_name not in obj_map:
                continue
            obj = obj_map[obj_name]
            bm = bmesh.from_edit_mesh(obj.data)
            acc_v.extend(_extract_boundary_segments_world(bm, obj.matrix_world, fidxs, include_uv_splits=True, explicit_slits=isl.get("slits")))

        self._accepted_edge_verts = acc_v
        BRUSH_STATE.accepted_count = len(self._accepted_islands)

    @staticmethod
    def _make_view_depth_bias_matrix(proj, persp_bias, ortho_ndc_bias):
        """
        Build a view-space depth-bias matrix that nudges vertices strictly toward the camera
        with EXACTLY 0.000000 pixels of screen X/Y shift (works in Perspective & Orthographic,
        at any object scale or zoom level, on OpenGL, Vulkan, and Metal):
          - Perspective: uniform scale `(1 - persp_bias)` toward camera origin `(0, 0, 0)`
            keeps `(x/-z, y/-z)` mathematically identical while moving `persp_bias` closer in Z.
          - Orthographic: pure `+Z` translation in camera space keeps `(x, y)` mathematically identical.
        """
        if abs(proj[3][2]) > 0.5:
            s = 1.0 - persp_bias
            return Matrix.Diagonal((s, s, s, 1.0))
        p22 = max(abs(proj[2][2]), 1e-6)
        p11 = max(abs(proj[1][1]), 1e-6)
        view_h = 2.0 / p11
        min_z_clear = ortho_ndc_bias / p22
        dz = max(min_z_clear, min(0.004 * view_h, min_z_clear * 4.0))
        return Matrix.Translation((0.0, 0.0, dz))

    def _draw_3d_callback(self):
        if not _HAS_GPU or not BRUSH_STATE.running:
            return
        pushed = False
        try:
            shader = gpu.shader.from_builtin("UNIFORM_COLOR")
            mv = gpu.matrix.get_model_view_matrix()
            proj = gpu.matrix.get_projection_matrix()
            gpu.matrix.push()
            pushed = True

            gpu.state.blend_set("ALPHA")
            gpu.state.depth_test_set("LESS_EQUAL")

            prefs = properties.get_addon_prefs()
            lw_s = float(getattr(prefs, "line_width_scale", 1.0)) if prefs is not None else 1.0
            c_acc = tuple(getattr(prefs, "color_accepted", (0.20, 0.92, 0.45, 0.85))) if prefs is not None else (0.20, 0.92, 0.45, 0.85)
            c_pre = tuple(getattr(prefs, "color_preview", (0.10, 0.92, 1.00, 0.95))) if prefs is not None else (0.10, 0.92, 1.00, 0.95)
            c_hov = tuple(getattr(prefs, "color_hover", (1.00, 0.86, 0.20, 0.98))) if prefs is not None else (1.00, 0.86, 0.20, 0.98)
            c_era = tuple(getattr(prefs, "color_erase", (1.00, 0.20, 0.20, 0.98))) if prefs is not None else (1.00, 0.20, 0.20, 0.98)

            if BRUSH_STATE.mode == "EDGES" and self._edge_fill_tris:
                gpu.matrix.load_matrix(self._make_view_depth_bias_matrix(proj, 0.0005, 4e-6) @ mv)
                batch_fill = batch_for_shader(shader, "TRIS", {"pos": self._edge_fill_tris})
                shader.bind()
                shader.uniform_float("color", (c_pre[0], c_pre[1], c_pre[2], 0.24))
                batch_fill.draw(shader)

            if self._accepted_edge_verts:
                gpu.matrix.load_matrix(self._make_view_depth_bias_matrix(proj, 0.0010, 8e-6) @ mv)
                gpu.state.line_width_set(max(1.0, 2.0 * lw_s))
                batch = batch_for_shader(shader, "LINES", {"pos": self._accepted_edge_verts})
                shader.bind()
                shader.uniform_float("color", c_acc)
                batch.draw(shader)

            if BRUSH_STATE.mode == "EDGES" and self._edge_outline_verts:
                gpu.matrix.load_matrix(self._make_view_depth_bias_matrix(proj, 0.0014, 1.2e-5) @ mv)
                gpu.state.line_width_set(max(1.0, 3.0 * lw_s))
                batch = batch_for_shader(shader, "LINES", {"pos": self._edge_outline_verts})
                shader.bind()
                shader.uniform_float("color", c_pre)
                batch.draw(shader)

            if BRUSH_STATE.mode == "EDGES" and self._hover_path_verts:
                gpu.matrix.load_matrix(self._make_view_depth_bias_matrix(proj, 0.0018, 1.6e-5) @ mv)
                gpu.state.line_width_set(max(1.0, 3.5 * lw_s))
                batch_h = batch_for_shader(shader, "LINES", {"pos": self._hover_path_verts})
                shader.bind()
                shader.uniform_float("color", c_hov)
                batch_h.draw(shader)

            if BRUSH_STATE.mode == "EDGES" and self._hover_erase_verts:
                gpu.matrix.load_matrix(self._make_view_depth_bias_matrix(proj, 0.0020, 2.0e-5) @ mv)
                gpu.state.line_width_set(max(1.0, 4.0 * lw_s))
                batch_e = batch_for_shader(shader, "LINES", {"pos": self._hover_erase_verts})
                shader.bind()
                shader.uniform_float("color", c_era)
                batch_e.draw(shader)
        except Exception:
            pass
        finally:
            if pushed:
                try:
                    gpu.matrix.pop()
                except Exception:
                    pass
            gpu.state.line_width_set(1.0)
            gpu.state.depth_test_set("NONE")
            gpu.state.blend_set("NONE")

    def _restore_faces_initial_uv(self, obj, face_indices):
        snap = self._initial_uvs.get(obj.name)
        if not snap or not face_indices or obj.mode != "EDIT":
            return
        bm = bmesh.from_edit_mesh(obj.data)
        bm.faces.ensure_lookup_table()
        uv_layer = bm.loops.layers.uv.verify()
        n_f = len(bm.faces)
        for fi in face_indices:
            if 0 <= fi < n_f and fi in snap:
                f = bm.faces[fi]
                orig = snap[fi]
                if len(f.loops) == len(orig):
                    for lp, ouv in zip(f.loops, orig):
                        lp[uv_layer].uv = ouv.copy()
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

    def _reunwrap_accepted_idx(self, context, isl_idx):
        if isl_idx < 0 or isl_idx >= len(self._accepted_islands):
            return
        isl = self._accepted_islands[isl_idx]
        live_objs = self._get_live_objs()
        obj = next((o for o in live_objs if o.name == isl["obj_name"]), None)
        if obj and isl["faces"]:
            bm = bmesh.from_edit_mesh(obj.data)
            uv_layer = bm.loops.layers.uv.active
            prev_slits = _filter_internal_slit_edges(bm, isl["faces"], set(isl.get("slits", ())))
            occ = self._collect_occupied_boxes(exclude_accepted_idx=isl_idx)
            prefs = [(b[0], b[1]) for b in isl["boxes"]]
            isl["boxes"] = _unwrap_custom_patch(
                context, live_objs, obj, isl["faces"], self._ref_uv_per_m,
                occupied_boxes=occ, preferred_anchors=prefs,
                extra_seam_edge_indices=prev_slits if prev_slits else None,
            )
            bm_post = bmesh.from_edit_mesh(obj.data)
            isl["slits"] = _filter_internal_slit_edges(bm_post, isl["faces"], prev_slits)
        else:
            isl["boxes"] = []
            isl["slits"] = set()

    def _commit_face_map_as_islands(self, context, face_map, slit_edges_map=None, sync_before=True):
        """
        Commit `{obj_name: set[face_idx]}` as new custom UV island(s):
          - Preserves ALL previously created internal green slit lines on overlapping/re-cut islands!
          - Automatically splits `target_fidxs` along accumulated seams the moment they separate an
            island into 2+ parts (e.g. Flank 1 -> Flank 2 -> Shoulders -> Crotch -> Front & Back!).
          - In Edges mode, ONLY consumes the yellow edges that became green borders/slits of the
            committed island(s) — NEVER wipes unrelated in-progress yellow lines drawn elsewhere!
          - Records ONE atomic 1-step Undo entry!
        """
        if sync_before:
            self._sync_selection_history(context)

        live_objs = self._get_live_objs()
        obj_map = {o.name: o for o in live_objs}
        valid_items = [(name, set(fidxs)) for name, fidxs in face_map.items() if fidxs and name in obj_map]
        if not valid_items:
            return False
        slit_edges_map = slit_edges_map or {}
        prev_sel_edges = self._get_selected_edges_by_obj() if BRUSH_STATE.mode == "EDGES" else {}

        total_commit_faces = sum(len(fidxs) for _, fidxs in valid_items)
        show_commit_prog = (total_commit_faces > 2500) and (not uv_utils.PROGRESS_STATE.active)
        if show_commit_prog:
            uv_utils.PROGRESS_STATE.begin(
                context, "Create UV Island", f"Unwrapping {total_commit_faces} faces...", 0.15, cancellable=False, set_header=False
            )
        try:
            n_vi = max(1, len(valid_items))
            for vi_idx, (obj_name, target_fidxs) in enumerate(valid_items):
                obj = obj_map[obj_name]
                bm = bmesh.from_edit_mesh(obj.data)
                bm.edges.index_update()
                bm.edges.ensure_lookup_table()
                bm.faces.index_update()
                bm.faces.ensure_lookup_table()
                uv_layer = bm.loops.layers.uv.active

                # Harvest ALL existing green seams/slits touching `target_fidxs` BEFORE modifying any island!
                inherited_slits = set()
                overlapping_face_to_isl = {}
                for idx_isl, isl in enumerate(self._accepted_islands):
                    if isl["obj_name"] != obj_name or not isl["faces"]:
                        continue
                    taken = target_fidxs & isl["faces"]
                    if taken:
                        for fi in taken:
                            overlapping_face_to_isl[fi] = idx_isl
                        old_slits = set(isl.get("slits", ()))
                        inherited_slits.update(old_slits)

                # Also preserve any existing green boundary between TWO DIFFERENT old islands inside `target_fidxs`
                if len(set(overlapping_face_to_isl.values())) >= 2:
                    n_f = len(bm.faces)
                    seen_ov = set()
                    for fi in overlapping_face_to_isl:
                        if 0 <= fi < n_f:
                            for e in bm.faces[fi].edges:
                                if e.index in seen_ov:
                                    continue
                                seen_ov.add(e.index)
                                lfs = e.link_faces
                                if len(lfs) == 2:
                                    ia = overlapping_face_to_isl.get(lfs[0].index, -1)
                                    ib = overlapping_face_to_isl.get(lfs[1].index, -1)
                                    if ia >= 0 and ib >= 0 and ia != ib:
                                        inherited_slits.add(e.index)

                # Subtract `target_fidxs` from overlapping accepted islands & split any fragmented remainders cleanly!
                modified_indices = []
                extra_split_islands = []
                for idx_isl, isl in enumerate(self._accepted_islands):
                    if isl["obj_name"] == obj_name:
                        taken = target_fidxs & isl["faces"]
                        if taken:
                            old_slits = set(isl.get("slits", ()))
                            isl["faces"].difference_update(taken)
                            if isl["faces"]:
                                rem_comps = _split_face_indices_connected(
                                    bm, isl["faces"], include_hidden=True, barrier_edge_indices=old_slits
                                )
                                isl["faces"] = set(rem_comps[0])
                                isl["slits"] = _filter_internal_slit_edges(bm, isl["faces"], old_slits)
                                modified_indices.append(idx_isl)
                                for rc in rem_comps[1:]:
                                    rc_set = set(rc)
                                    extra_split_islands.append({
                                        "obj_name": obj_name,
                                        "faces": rc_set,
                                        "boxes": [],
                                        "slits": _filter_internal_slit_edges(bm, rc_set, old_slits),
                                    })
                            else:
                                isl["slits"] = set()
                                modified_indices.append(idx_isl)

                for extra_isl in extra_split_islands:
                    self._accepted_islands.append(extra_isl)
                    modified_indices.append(len(self._accepted_islands) - 1)

                for idx_isl in modified_indices:
                    self._reunwrap_accepted_idx(context, idx_isl)
                if modified_indices:
                    self._accepted_islands = [isl for isl in self._accepted_islands if isl["faces"]]

                bm = bmesh.from_edit_mesh(obj.data)
                new_slits = set(slit_edges_map.get(obj_name) or ())
                combined_slits = _filter_internal_slit_edges(bm, target_fidxs, inherited_slits | new_slits)

                # Split `target_fidxs` along `combined_slits` -> automatically separates islands when cuts close!
                comp_lists = _split_face_indices_connected(
                    bm, target_fidxs, include_hidden=False, barrier_edge_indices=combined_slits
                )

                for ci, comp_idxs in enumerate(comp_lists):
                    if show_commit_prog:
                        frac = 0.20 + 0.70 * ((vi_idx + (ci / max(1, len(comp_lists)))) / n_vi)
                        uv_utils.PROGRESS_STATE.update(
                            context, frac, f"Unwrapping island {ci + 1}/{len(comp_lists)}...", set_header=False
                        )
                    comp_set = set(comp_idxs)
                    comp_slits = _filter_internal_slit_edges(bm, comp_set, combined_slits)
                    occ = self._collect_occupied_boxes()
                    final_boxes = _unwrap_custom_patch(
                        context,
                        live_objs,
                        obj,
                        comp_set,
                        self._ref_uv_per_m,
                        occupied_boxes=occ,
                        extra_seam_edge_indices=comp_slits if comp_slits else None,
                    )
                    bm_post = bmesh.from_edit_mesh(obj.data)
                    stored_slits = _filter_internal_slit_edges(bm_post, comp_set, comp_slits)
                    self._accepted_islands.append({
                        "obj_name": obj_name,
                        "faces": comp_set,
                        "boxes": final_boxes,
                        "slits": stored_slits,
                    })
        finally:
            if show_commit_prog:
                uv_utils.PROGRESS_STATE.end(context, clear_header=False)

        if BRUSH_STATE.mode == "EDGES":
            # Only clear edges that were actually consumed into green island borders/slits —
            # NEVER delete other unfinished yellow lines drawn elsewhere on the mesh!
            remaining_sel = {}
            for obj_name, eidxs in prev_sel_edges.items():
                obj = obj_map.get(obj_name)
                if obj is None or not eidxs:
                    continue
                bm_r = bmesh.from_edit_mesh(obj.data)
                green_now = self._accepted_boundary_edges_for_obj(obj_name, bm_r)
                consumed = green_now | set(slit_edges_map.get(obj_name) or ())
                rem = set(eidxs) - consumed
                if rem:
                    remaining_sel[obj_name] = rem

            if remaining_sel:
                self._set_selected_edges_by_obj(remaining_sel)
                if self._chain_anchor is not None:
                    a_obj, a_ei = self._chain_anchor
                    if a_ei not in remaining_sel.get(a_obj, ()):
                        self._chain_anchor = None
                self._hover_edge_key = None
                self._hover_path_verts = []
                self._hover_erase_verts = []
                self._refresh_edge_preview(force=True, sel_edges_map=remaining_sel, context=context)
            else:
                self._deselect_all_mesh()
                self._clear_edge_preview()
        else:
            self._deselect_all_mesh()

        self._persist_accepted_islands()
        new_uv = self._capture_uv_state()
        self._record_current_state_step(new_uv_state=new_uv)
        self._rebuild_gpu_outlines()
        ops_check.refresh_active_overlays(context)
        self._update_header(context)
        _redraw_all(context)
        return True

    def _remove_face_map_from_islands(self, context, face_map):
        """Remove `{obj_name: set[face_idx]}` from accepted islands, restore their initial UVs, and record undo."""
        self._sync_selection_history(context)
        if not face_map:
            return False

        obj_map = self._get_live_obj_map()
        any_match = False
        for obj_name, target_fidxs in face_map.items():
            for isl in self._accepted_islands:
                if isl["obj_name"] == obj_name and (target_fidxs & isl["faces"]):
                    any_match = True
                    break
        if not any_match:
            return False

        for obj_name, target_fidxs in face_map.items():
            obj = obj_map.get(obj_name)
            if obj is None:
                continue
            modified = []
            removed = set()
            for idx_isl, isl in enumerate(self._accepted_islands):
                if isl["obj_name"] == obj_name:
                    rem = target_fidxs & isl["faces"]
                    if rem:
                        isl["faces"].difference_update(rem)
                        removed.update(rem)
                        modified.append(idx_isl)
            for idx_isl in modified:
                self._reunwrap_accepted_idx(context, idx_isl)
            if removed:
                self._restore_faces_initial_uv(obj, removed)

        self._accepted_islands = [isl for isl in self._accepted_islands if isl["faces"]]
        self._deselect_all_mesh()
        if BRUSH_STATE.mode == "EDGES":
            self._clear_edge_preview()

        self._persist_accepted_islands()
        new_uv = self._capture_uv_state()
        self._record_current_state_step(new_uv_state=new_uv)
        self._rebuild_gpu_outlines()
        ops_check.refresh_active_overlays(context)
        self._update_header(context)
        _redraw_all(context)
        return True

    def _create_island_from_selection(self, context):
        sel_map = self._get_selected_faces_by_obj()
        if not sel_map:
            self.report({"WARNING"}, "Select one or more faces first.")
            return False
        return self._commit_face_map_as_islands(context, sel_map)

    def _import_blender_seams(self, context):
        """Load standard Blender red UV seams (`e.seam == True`) into Edges Mode for interactive editing or unwrapping."""
        self._sync_selection_history(context)
        cur_sel_map = self._get_selected_edges_by_obj()
        added_total = 0

        axis = getattr(context.scene.better_uv, "symmetrize_axis", "X")
        for obj in self._get_live_objs():
            bm = bmesh.from_edit_mesh(obj.data)
            bm.edges.index_update()
            seam_idxs = {e.index for e in bm.edges if e.seam and not e.hide}
            if not seam_idxs:
                continue
            if BRUSH_STATE.symmetrize_live:
                mmap = self._get_mirror_map(obj, bm, axis, "EDGE", context=context)
                n_e = len(bm.edges)
                for ei in list(seam_idxs):
                    mi = mmap.get(ei)
                    if mi is not None and 0 <= mi < n_e and not bm.edges[mi].hide:
                        seam_idxs.add(mi)
            obj_sel = set(cur_sel_map.get(obj.name, set()))
            before = len(obj_sel)
            obj_sel.update(seam_idxs)
            added_total += len(obj_sel) - before
            if obj_sel:
                cur_sel_map[obj.name] = obj_sel

        if added_total == 0:
            self.report({"WARNING"}, "No new Blender UV seams found to import.")
            return False

        self._chain_anchor = None
        self._hover_edge_key = None
        self._hover_path_verts = []
        self._hover_erase_verts = []
        self._set_selected_edges_by_obj(cur_sel_map)
        self._refresh_edge_preview(force=True, sel_edges_map=cur_sel_map, context=context)
        self._record_current_state_step()
        self._update_header(context)
        _redraw_all(context)
        self.report({"INFO"}, f"Imported {added_total} Blender seam edge(s) into Edges Mode.")
        return True

    def _unwrap_open_edges(self, context):
        """
        Unwrap the touched UV island(s) or unaccepted mesh region(s) using the currently selected
        yellow edges as temporary unwrap cuts/slits EVEN WHEN the edges do NOT close a loop!
          - On an already-created green island: adds the open yellow cut(s) as internal slit seams
            (preserving all existing slits!) and re-unwraps that island cleanly in place.
          - On unaccepted faces: floods the connected unaccepted region bounded by existing green
            borders and unwraps it along the selected open yellow cut(s).
          - Records ONE atomic Undo step so Ctrl+Z restores immediately!
        """
        self._sync_selection_history(context)
        sel_edges_map = self._get_selected_edges_by_obj()
        if not sel_edges_map:
            self.report({"WARNING"}, "Select one or more edges first.")
            return False

        live_objs = self._get_live_objs()
        obj_map = {o.name: o for o in live_objs}
        total_sel_edges = sum(len(v) for v in sel_edges_map.values())

        any_done = False
        self._clear_last_auto_flip()

        for obj_name, eidxs in sel_edges_map.items():
            obj = obj_map.get(obj_name)
            if obj is None or not eidxs:
                continue

            bm = bmesh.from_edit_mesh(obj.data)
            bm.edges.index_update()
            bm.edges.ensure_lookup_table()
            bm.faces.index_update()
            bm.faces.ensure_lookup_table()
            n_e = len(bm.edges)

            sel_edges = {bm.edges[i] for i in eidxs if 0 <= i < n_e and not bm.edges[i].hide}
            if not sel_edges:
                continue

            seed_faces = {f for e in sel_edges for f in e.link_faces if not f.hide}
            if not seed_faces:
                continue

            seed_fidxs = {f.index for f in seed_faces}

            touched_isl_idxs = []
            accepted_fidxs_all = set()
            for idx_isl, isl in enumerate(self._accepted_islands):
                if isl["obj_name"] != obj_name or not isl["faces"]:
                    continue
                accepted_fidxs_all.update(isl["faces"])
                if isl["faces"] & seed_fidxs:
                    touched_isl_idxs.append(idx_isl)

            new_split_islands = []
            for idx_isl in touched_isl_idxs:
                isl = self._accepted_islands[idx_isl]
                isl_faces = set(isl["faces"])
                combined_slits = _filter_internal_slit_edges(
                    bm, isl_faces, set(isl.get("slits", ())) | set(eidxs)
                )
                comps = _split_face_indices_connected(
                    bm, isl_faces, include_hidden=True, barrier_edge_indices=combined_slits
                )
                if not comps:
                    continue
                occ = self._collect_occupied_boxes(exclude_accepted_idx=idx_isl)
                prefs = [(b[0], b[1]) for b in isl["boxes"]]
                comp0_set = set(comps[0])
                comp0_slits = _filter_internal_slit_edges(bm, comp0_set, combined_slits)
                isl["faces"] = comp0_set
                isl["boxes"] = _unwrap_custom_patch(
                    context,
                    live_objs,
                    obj,
                    comp0_set,
                    self._ref_uv_per_m,
                    occupied_boxes=occ,
                    preferred_anchors=prefs,
                    extra_seam_edge_indices=comp0_slits if comp0_slits else None,
                )
                bm_p = bmesh.from_edit_mesh(obj.data)
                isl["slits"] = _filter_internal_slit_edges(bm_p, comp0_set, comp0_slits)
                any_done = True

                for rc in comps[1:]:
                    rc_set = set(rc)
                    rc_slits = _filter_internal_slit_edges(bm_p, rc_set, combined_slits)
                    occ_r = self._collect_occupied_boxes()
                    rc_boxes = _unwrap_custom_patch(
                        context,
                        live_objs,
                        obj,
                        rc_set,
                        self._ref_uv_per_m,
                        occupied_boxes=occ_r,
                        extra_seam_edge_indices=rc_slits if rc_slits else None,
                    )
                    bm_p2 = bmesh.from_edit_mesh(obj.data)
                    new_split_islands.append({
                        "obj_name": obj_name,
                        "faces": rc_set,
                        "boxes": rc_boxes,
                        "slits": _filter_internal_slit_edges(bm_p2, rc_set, rc_slits),
                    })

            self._accepted_islands.extend(new_split_islands)

            bm = bmesh.from_edit_mesh(obj.data)
            bm.edges.index_update()
            bm.faces.index_update()
            bm.faces.ensure_lookup_table()
            unacc_seeds = [
                bm.faces[fi]
                for fi in seed_fidxs
                if fi not in accepted_fidxs_all and 0 <= fi < len(bm.faces) and not bm.faces[fi].hide
            ]
            if unacc_seeds:
                acc_b_edges = self._accepted_boundary_edges_for_obj(obj_name, bm)
                vis_unacc = set()
                q = deque()
                for sf in unacc_seeds:
                    if sf.index not in vis_unacc:
                        vis_unacc.add(sf.index)
                        q.append(sf)
                while q:
                    cur = q.popleft()
                    for e in cur.edges:
                        if e.index in acc_b_edges:
                            continue
                        for nb in e.link_faces:
                            if (not nb.hide) and (nb.index not in accepted_fidxs_all) and (nb.index not in vis_unacc):
                                vis_unacc.add(nb.index)
                                q.append(nb)

                if vis_unacc:
                    unacc_slits = _filter_internal_slit_edges(bm, vis_unacc, set(eidxs))
                    comps_u = _split_face_indices_connected(
                        bm, vis_unacc, include_hidden=False, barrier_edge_indices=unacc_slits
                    )
                    for comp_idxs in comps_u:
                        cset = set(comp_idxs)
                        cslits = _filter_internal_slit_edges(bm, cset, unacc_slits)
                        occ_u = self._collect_occupied_boxes()
                        boxes_u = _unwrap_custom_patch(
                            context,
                            live_objs,
                            obj,
                            cset,
                            self._ref_uv_per_m,
                            occupied_boxes=occ_u,
                            extra_seam_edge_indices=cslits if cslits else None,
                        )
                        bm_post = bmesh.from_edit_mesh(obj.data)
                        self._accepted_islands.append({
                            "obj_name": obj_name,
                            "faces": cset,
                            "boxes": boxes_u,
                            "slits": _filter_internal_slit_edges(bm_post, cset, cslits),
                        })
                        any_done = True

        if not any_done:
            self.report({"WARNING"}, "No visible faces found along the selected edges.")
            return False

        self._deselect_all_mesh()
        self._clear_edge_preview()
        self._persist_accepted_islands()
        new_uv = self._capture_uv_state()
        self._record_current_state_step(new_uv_state=new_uv)
        self._rebuild_gpu_outlines()
        ops_check.refresh_active_overlays(context)
        self._update_header(context)
        _redraw_all(context)
        self.report({"INFO"}, f"Unwrapped along {total_sel_edges} open cut edge(s).")
        return True

    def _create_island_from_edges(self, context):
        self._sync_selection_history(context)
        self._refresh_edge_preview(force=False, context=context)
        if not self._edge_preview_map:
            self._refresh_edge_preview(force=True, context=context)
        if not self._edge_preview_map:
            # Convenience: if NO edges are selected and there is a remaining unaccepted region surrounded
            # by accepted green islands, unwrap those remaining unaccepted faces cleanly!
            if not self._get_selected_edges_by_obj() and self._accepted_islands:
                rem_map = {}
                for obj in self._get_live_objs():
                    bm = bmesh.from_edit_mesh(obj.data)
                    bm.faces.index_update()
                    acc = self._accepted_faces_for_obj(obj.name)
                    # Only include unaccepted components that do NOT leak into hidden faces!
                    vis_unacc = {f.index for f in bm.faces if not f.hide and f.index not in acc}
                    safe_rem = set()
                    bm.edges.index_update()
                    acc_b = self._accepted_boundary_edges_for_obj(obj.name, bm)
                    for comp in _split_face_indices_connected(bm, vis_unacc, include_hidden=False):
                        comp_f = [bm.faces[i] for i in comp]
                        leaks_hide = any(
                            (e.index not in acc_b) and lf.hide
                            for f in comp_f for e in f.edges for lf in e.link_faces
                        )
                        if not leaks_hide:
                            safe_rem.update(comp)
                    if safe_rem:
                        rem_map[obj.name] = safe_rem
                if rem_map:
                    self._clear_last_auto_flip()
                    return self._commit_face_map_as_islands(context, rem_map, sync_before=False)
            self.report({"WARNING"}, "Selected edges do not enclose a closed region — complete the loop first.")
            return False
        slit_map = {}
        for obj_name, fidxs in self._edge_preview_map.items():
            s = (self._edge_slit_maps or {}).get(obj_name, {}).get(frozenset(fidxs))
            if s:
                slit_map[obj_name] = set(s)
        self._clear_last_auto_flip()
        return self._commit_face_map_as_islands(context, self._edge_preview_map, slit_edges_map=slit_map)

    def _update_header(self, context):
        ax = getattr(getattr(context, "scene", None), "better_uv", None)
        sym_ax = getattr(ax, "symmetrize_axis", "X") if ax else "X"
        sym_lbl = f"Sym: ON ({sym_ax})" if BRUSH_STATE.symmetrize_live else "Sym: OFF"
        if BRUSH_STATE.mode == "EDGES":
            msg = (
                f"Better UV Edges  |  Edges: {BRUSH_STATE.selected_edge_count}  |  "
                f"Inside: {BRUSH_STATE.enclosed_face_count} face(s)  |  "
                f"Islands: {BRUSH_STATE.accepted_count}  |  {sym_lbl}  |  "
                f"[LMB] Trace Line   [Dbl-Click] Full Loop   [RMB] New Chain   [Ctrl+LMB] Delete Line   "
                f"[Enter/U] Create Island   [Ctrl+Z] Undo"
            )
        else:
            msg = (
                f"Better UV Select  |  Selected: {BRUSH_STATE.selected_face_count} face(s)  |  "
                f"Islands: {BRUSH_STATE.accepted_count}  |  {sym_lbl}  |  "
                f"[Enter / U] Create Island   [Alt+X] Symmetrize   "
                f"[Ctrl+Z] Undo   [Esc] Exit"
            )
        wm = getattr(context, "window_manager", None)
        if wm:
            for window in wm.windows:
                for area in window.screen.areas:
                    if area.type in {"VIEW_3D", "IMAGE_EDITOR"}:
                        area.header_text_set(msg)

    def _cleanup(self, context):
        try:
            self._persist_accepted_islands()
        except Exception:
            pass
        if self._timer is not None:
            try:
                context.window_manager.event_timer_remove(self._timer)
            except Exception:
                pass
            self._timer = None

        if self._draw_handle_3d is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(self._draw_handle_3d, "WINDOW")
            except Exception:
                pass
            self._draw_handle_3d = None
        BRUSH_STATE.handle_3d = None

        wm = getattr(context, "window_manager", None)
        if wm:
            for window in wm.windows:
                for area in window.screen.areas:
                    if area.type in {"VIEW_3D", "IMAGE_EDITOR"}:
                        area.header_text_set(None)

        if (self._orig_uv_sync is False) and self._accepted_islands:
            touched = self._all_touched_faces_by_obj()
            if touched:
                self._set_selected_faces_by_obj(touched)

        ts = getattr(getattr(context, "scene", None), "tool_settings", None)
        if ts is not None:
            if self._orig_uv_sync is not None:
                try:
                    ts.use_uv_select_sync = self._orig_uv_sync
                except Exception:
                    pass
                self._orig_uv_sync = None
            if self._orig_mesh_select_mode is not None:
                try:
                    ts.mesh_select_mode = self._orig_mesh_select_mode
                except Exception:
                    pass
                self._orig_mesh_select_mode = None

        self._bvhs = None
        self._open_boundary_edges = None
        self._total_faces = 0
        self._hidden_faces_map = None
        self._accepted_edge_verts = None
        self._clear_last_auto_flip()
        self._clear_edge_preview()
        self._current_uv_state = None
        self._current_snap = None
        self._undo_stack = None
        self._redo_stack = None
        self._sym_cache = None

        if self._saved_shading:
            for sp, orig_ct in self._saved_shading:
                try:
                    sp.shading.color_type = orig_ct
                except Exception:
                    pass
            self._saved_shading = None

        BRUSH_STATE.reset()

        if self._enabled_checker:
            try:
                if ops_check.is_checker_active(context):
                    bpy.ops.better_uv.toggle_checker()
            except Exception:
                pass
            self._enabled_checker = False

        ops_check.refresh_active_overlays(context)
        _redraw_all(context)

    def invoke(self, context, event):
        objs = uv_utils.get_edit_mesh_objects(context)
        if not objs:
            self.report({"WARNING"}, "No mesh in Edit Mode.")
            return {"CANCELLED"}

        ts = getattr(getattr(context, "scene", None), "tool_settings", None)
        self._orig_uv_sync = bool(ts.use_uv_select_sync) if ts is not None else None
        self._orig_mesh_select_mode = tuple(ts.mesh_select_mode) if (ts is not None and hasattr(ts, "mesh_select_mode")) else None

        # 1. Enable non-destructive UV Grid preview directly in Edit Mode (ZERO Object-Mode switches!)
        self._enabled_checker = False
        if not ops_check.is_checker_active(context):
            try:
                bpy.ops.better_uv.toggle_checker()
                self._enabled_checker = True
            except Exception:
                self._enabled_checker = False
        else:
            ops_check.update_active_checker_material(context)

        self._saved_shading = []
        wm = getattr(context, "window_manager", None)
        if wm:
            for window in wm.windows:
                for area in window.screen.areas:
                    if area.type == "VIEW_3D" and area.spaces.active:
                        sp = area.spaces.active
                        if sp.shading.type == "SOLID" and sp.shading.color_type != "TEXTURE":
                            self._saved_shading.append((sp, sp.shading.color_type))
                            sp.shading.color_type = "TEXTURE"

        # 2. Store ONLY object names, build visible-face BVHTrees + cached open rim edges, snapshot UVs
        live_objs = uv_utils.get_edit_mesh_objects(context)
        self._obj_names = [o.name for o in live_objs]
        self._bvhs = {}
        self._open_boundary_edges = {}
        self._initial_uvs = {}
        total_3d_area = 0.0
        total_f_cnt = sum(len(bmesh.from_edit_mesh(o.data).faces) for o in live_objs)
        self._total_faces = total_f_cnt
        self._last_hover_time = 0.0
        self._last_slow_sync_time = 0.0

        show_init_prog = total_f_cnt > 5000
        if show_init_prog:
            uv_utils.PROGRESS_STATE.begin(
                context, "Better UV", f"Preparing mesh ({total_f_cnt} faces)...", 0.10, cancellable=False, set_header=False
            )
        try:
            n_lo = max(1, len(live_objs))
            for oi, obj in enumerate(live_objs):
                bm = bmesh.from_edit_mesh(obj.data)
                bm.normal_update()
                bm.faces.index_update()
                bm.faces.ensure_lookup_table()
                bm.edges.index_update()
                bm.edges.ensure_lookup_table()
                uv_layer = bm.loops.layers.uv.verify()
                if show_init_prog:
                    uv_utils.PROGRESS_STATE.update(
                        context, 0.15 + 0.55 * (oi / n_lo), f"Indexing 3D mesh ({obj.name})...", set_header=False
                    )
                self._bvhs[obj.name] = _build_visible_face_bvh(bm)
                self._open_boundary_edges[obj.name] = [
                    e.index for e in bm.edges if (not e.hide) and sum(1 for lf in e.link_faces if not lf.hide) == 1
                ]
                snap = {}
                for f in bm.faces:
                    if not f.hide:
                        total_3d_area += uv_utils.face_world_area(f, obj.matrix_world)
                    snap[f.index] = tuple(lp[uv_layer].uv.copy() for lp in f.loops)
                self._initial_uvs[obj.name] = snap
        finally:
            if show_init_prog:
                uv_utils.PROGRESS_STATE.end(context, clear_header=False)

        self._ref_uv_per_m = math.sqrt(0.75 / max(total_3d_area, 1e-6))
        self._accepted_islands = self._load_persisted_islands(live_objs)
        self._accepted_edge_verts = []

        # Match existing islands' current texel density if re-entering an in-progress unwrap!
        if self._accepted_islands:
            obj_map_init = {o.name: o for o in live_objs}
            acc_uv_a = 0.0
            acc_3d_a = 0.0
            for isl in self._accepted_islands:
                o = obj_map_init.get(isl["obj_name"])
                if o is None:
                    continue
                bm = bmesh.from_edit_mesh(o.data)
                bm.faces.ensure_lookup_table()
                uv_layer = bm.loops.layers.uv.verify()
                fs = [bm.faces[fi] for fi in isl["faces"] if 0 <= fi < len(bm.faces) and not bm.faces[fi].hide]
                if fs:
                    acc_uv_a += uv_utils.island_uv_area(fs, uv_layer)
                    acc_3d_a += uv_utils.island_world_area(fs, o.matrix_world)
            if acc_uv_a > 1e-6 and acc_3d_a > 1e-6:
                self._ref_uv_per_m = math.sqrt(acc_uv_a / acc_3d_a)

        self._undo_stack = []
        self._redo_stack = []
        self._sym_cache = {}
        self._last_sym_axis = getattr(context.scene.better_uv, "symmetrize_axis", "X")
        self._last_lmb_plain = False
        self._last_click_key = None
        self._last_click_time = 0.0
        self._clear_last_auto_flip()
        self._clear_edge_preview()

        BRUSH_STATE.reset()
        BRUSH_STATE.running = True
        self._rebuild_gpu_outlines()
        self._switch_mode(context, self.start_mode, initial=True)

        self._hidden_faces_map = self._get_hidden_faces_map()
        self._current_uv_state = self._capture_uv_state()
        self._current_snap = self._make_full_snapshot()

        if _HAS_GPU:
            self._draw_handle_3d = bpy.types.SpaceView3D.draw_handler_add(
                self._draw_3d_callback, (), "WINDOW", "POST_VIEW"
            )
            BRUSH_STATE.handle_3d = self._draw_handle_3d

        timer_dt = 0.04 if self._total_faces <= 8000 else (0.10 if self._total_faces <= 30000 else 0.18)
        self._timer = context.window_manager.event_timer_add(timer_dt, window=context.window)
        context.window_manager.modal_handler_add(self)
        self._update_header(context)
        _redraw_all(context)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if context.mode != "EDIT_MESH" or not BRUSH_STATE.running:
            self._cleanup(context)
            return {"FINISHED"}

        # Sidebar buttons
        if BRUSH_STATE.action == "MODE_SELECT":
            BRUSH_STATE.action = None
            self._switch_mode(context, "SELECT")
            return {"RUNNING_MODAL"}

        if BRUSH_STATE.action == "MODE_EDGES":
            BRUSH_STATE.action = None
            self._switch_mode(context, "EDGES")
            return {"RUNNING_MODAL"}

        if BRUSH_STATE.action == "CREATE_ISLAND":
            BRUSH_STATE.action = None
            if BRUSH_STATE.mode == "EDGES":
                self._create_island_from_edges(context)
            else:
                self._create_island_from_selection(context)
            return {"RUNNING_MODAL"}

        if BRUSH_STATE.action == "UNWRAP_OPEN_CUT":
            BRUSH_STATE.action = None
            if BRUSH_STATE.mode == "EDGES":
                self._unwrap_open_edges(context)
            return {"RUNNING_MODAL"}

        if BRUSH_STATE.action == "IMPORT_SEAMS":
            BRUSH_STATE.action = None
            if BRUSH_STATE.mode == "EDGES":
                self._import_blender_seams(context)
            return {"RUNNING_MODAL"}

        if BRUSH_STATE.action == "FLIP_SIDE":
            BRUSH_STATE.action = None
            if BRUSH_STATE.mode == "EDGES":
                self._flip_edge_enclosed_side(context)
            return {"RUNNING_MODAL"}

        if BRUSH_STATE.action == "TOGGLE_SYMMETRY":
            BRUSH_STATE.action = None
            self._toggle_symmetry(context)
            return {"RUNNING_MODAL"}

        if BRUSH_STATE.action == "CLEAR_ISLANDS":
            BRUSH_STATE.action = None
            self._clear_all_accepted_islands(context)
            return {"RUNNING_MODAL"}

        if BRUSH_STATE.action == "ACCEPT_ALL":
            BRUSH_STATE.action = None
            n_parts = len(self._accepted_islands)
            self._cleanup(context)
            self.report({"INFO"}, f"Custom Unwrap finished ({n_parts} UV island(s) created).")
            return {"FINISHED"}

        if event.type == "TIMER":
            now = time.monotonic()
            if self._total_faces <= 5000 or (now - self._last_slow_sync_time) >= 0.25:
                self._last_slow_sync_time = now
                self._sync_visibility_change(context)
                self._sync_external_uv_reset(context)
            if self._sync_selection_history(context):
                self._update_header(context)
                _redraw_all(context)
            return {"PASS_THROUGH"}

        # Unhide (Alt+H): reveal hidden faces WITHOUT auto-selecting them (prevents accidental UV island creation!)
        if event.type == "H" and event.value == "PRESS" and event.alt and not event.ctrl and not event.shift:
            try:
                ov = _find_any_view3d_override(context)
                if ov is not None and hasattr(context, "temp_override"):
                    with context.temp_override(**ov):
                        bpy.ops.mesh.reveal(select=False)
                else:
                    bpy.ops.mesh.reveal(select=False)
            except Exception:
                pass
            self._sync_visibility_change(context, force=True)
            return {"RUNNING_MODAL"}

        # Exact 1-step-at-a-time Undo (Ctrl+Z) & Redo (Ctrl+Shift+Z / Ctrl+Y)
        if event.type in {"Z", "Y"} and (event.ctrl or event.oskey):
            if event.value == "PRESS" and not getattr(event, "is_repeat", False):
                if event.type == "Z" and not event.shift:
                    self._perform_undo(context)
                else:
                    self._perform_redo(context)
            return {"RUNNING_MODAL"}

        # Exit shortcut (Esc)
        if event.type == "ESC" and event.value == "PRESS":
            n_parts = len(self._accepted_islands)
            self._cleanup(context)
            self.report({"INFO"}, f"Custom Unwrap finished ({n_parts} UV island(s) created).")
            return {"FINISHED"}

        # Create Island shortcut (Enter or U)
        if event.value == "PRESS" and (
            event.type in {"RET", "NUMPAD_ENTER"}
            or (event.type == "U" and not event.ctrl and not event.alt and not event.shift)
        ):
            if BRUSH_STATE.mode == "EDGES":
                self._create_island_from_edges(context)
            else:
                self._create_island_from_selection(context)
            return {"RUNNING_MODAL"}

        # Edges Mode: Flip enclosed side (I)
        if BRUSH_STATE.mode == "EDGES" and event.type == "I" and event.value == "PRESS" and not event.ctrl and not event.alt:
            self._flip_edge_enclosed_side(context)
            return {"RUNNING_MODAL"}

        # Toggle Live Symmetry ON/OFF (Alt+X)
        if event.type == "X" and event.value == "PRESS" and event.alt and not event.ctrl:
            self._toggle_symmetry(context)
            return {"RUNNING_MODAL"}

        # Backspace: remove selected/enclosed faces from accepted islands & restore initial UVs
        if event.type == "BACK_SPACE" and event.value == "PRESS":
            if BRUSH_STATE.mode == "EDGES":
                self._sync_selection_history(context)
                self._refresh_edge_preview(force=False, context=context)
                self._remove_face_map_from_islands(context, self._edge_preview_map)
            else:
                self._remove_face_map_from_islands(context, self._get_selected_faces_by_obj())
            return {"RUNNING_MODAL"}

        # === EDGES MODE: CLICK-ONLY LINE-FOLLOWING INTERACTION (NO SHIFT / CTRL+SHIFT NEEDED!) ===
        if BRUSH_STATE.mode == "EDGES":
            mx = float(event.mouse_x)
            my = float(event.mouse_y)

            # Native viewport navigation always passes through cleanly
            if event.type in {
                "MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE",
                "TRACKPADPAN", "TRACKPADZOOM", "MOUSEROTATE",
                "NUMPAD_1", "NUMPAD_2", "NUMPAD_3", "NUMPAD_4",
                "NUMPAD_5", "NUMPAD_6", "NUMPAD_7", "NUMPAD_8",
                "NUMPAD_9", "NUMPAD_0", "NUMPAD_PERIOD",
            }:
                return {"PASS_THROUGH"}

            # Block Select All (A / Ctrl+A) in Edges Mode to prevent freezing on dense meshes!
            # Handle Alt+A safely to clear only the currently drawn yellow lines (with 1 Undo step).
            if event.type == "A" and not event.shift:
                if event.alt and not event.ctrl and not event.oskey:
                    if event.value == "PRESS" and not getattr(event, "is_repeat", False):
                        if self._get_selected_edges_by_obj() or self._chain_anchor is not None:
                            self._deselect_all_mesh()
                            self._clear_edge_preview()
                            self._record_current_state_step()
                            self._update_header(context)
                            _redraw_all(context)
                    return {"RUNNING_MODAL"}
                if event.value == "PRESS" and not getattr(event, "is_repeat", False):
                    self.report({"INFO"}, "Select All (A) is disabled in Edges Mode (use Alt+A to clear drawn lines).")
                return {"RUNNING_MODAL"}

            # Block other mass-selection shortcuts in Edges Mode (Invert Ctrl+I, Linked L/Ctrl+L,
            # Box B, Circle C, Similar Shift+G, Grow Ctrl+Numpad+) that can freeze dense meshes!
            if (
                (event.type == "I" and (event.ctrl or event.oskey))
                or (event.type == "L" and not event.alt)
                or (event.type in {"B", "C"} and not event.ctrl and not event.alt and not event.shift and not event.oskey)
                or (event.type == "G" and event.shift and not event.ctrl and not event.alt and not event.oskey)
                or (event.type in {"NUMPAD_PLUS", "EQUAL"} and (event.ctrl or event.oskey))
            ):
                if event.value == "PRESS" and not getattr(event, "is_repeat", False):
                    self.report({"INFO"}, "Bulk mesh selection is disabled in Edges Mode.")
                return {"RUNNING_MODAL"}

            # Plain right-click releases active line chain anchor (Alt+RMB passes through to Pie Menu!)
            if event.type == "RIGHTMOUSE" and event.value == "PRESS" and not (event.alt or event.ctrl or event.shift or event.oskey):
                if self._chain_anchor is not None:
                    _, _, region, _ = _find_view3d_region_under_mouse(context, mx, my)
                    if region is not None:
                        self._chain_anchor = None
                        self._hover_edge_key = None
                        self._hover_path_verts = []
                        self._update_edge_hover(context, mx, my)
                        _redraw_all(context)
                        return {"RUNNING_MODAL"}
                return {"PASS_THROUGH"}

            if event.type == "LEFTMOUSE" and event.value == "PRESS":
                # Respect Blender "Emulate 3 Button Mouse" (Alt+LMB orbit)
                emulate_3btn = bool(
                    getattr(getattr(getattr(context, "preferences", None), "inputs", None), "use_mouse_emulate_3_button", False)
                )
                if event.alt and emulate_3btn:
                    return {"PASS_THROUGH"}

                _, _, region, _ = _find_view3d_region_under_mouse(context, mx, my)
                if region is None:
                    return {"PASS_THROUGH"}

                self._handle_edge_click(
                    context,
                    mx,
                    my,
                    erase=bool(event.ctrl),
                    full_loop=bool(event.alt and not emulate_3btn),
                )
                return {"RUNNING_MODAL"}

            if event.type in {"LEFT_CTRL", "RIGHT_CTRL"} and event.value in {"PRESS", "RELEASE"}:
                self._update_edge_hover(context, mx, my, erase_mode=(event.value == "PRESS"))
                return {"PASS_THROUGH"}

            if event.type == "MOUSEMOVE":
                self._update_edge_hover(context, mx, my, erase_mode=bool(event.ctrl))
                return {"PASS_THROUGH"}

            return {"PASS_THROUGH"}

        # === SELECT MODE (FACES): NATIVE BLENDER FACE SELECTION + LIVE SYMMETRY ===
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            self._last_lmb_plain = not (event.shift or event.ctrl or event.alt)
        elif event.type in {"B", "C", "A"} and event.value == "PRESS":
            self._last_lmb_plain = False

        return {"PASS_THROUGH"}


class BETTERUV_OT_brush_unwrap_action(bpy.types.Operator):
    """Switch Select/Edges mode, create custom UV island, flip enclosed side, or exit"""
    bl_idname = "better_uv.brush_unwrap_action"
    bl_label = "Custom Unwrap Action"
    bl_options = {"INTERNAL"}

    action: bpy.props.EnumProperty(
        name="Action",
        items=[
            ("CREATE_ISLAND", "Create Island", "Create a UV island from the selected faces or enclosed edge region"),
            ("UNWRAP_OPEN_CUT", "Unwrap Open Cut", "Unwrap the touched island or region along selected edges even if the loop is not closed"),
            ("IMPORT_SEAMS", "Import Seams", "Import existing Blender UV seams into Edges Mode for editing or unwrapping"),
            ("FLIP_SIDE", "Flip Side", "Switch to the other side of the selected edge loop"),
            ("TOGGLE_SYMMETRY", "Symmetrize", "Toggle live symmetric selection ON/OFF across the chosen axis"),
            ("CLEAR_ISLANDS", "Clear Saved Islands", "Clear all remembered green island borders to start fresh (Ctrl+Z to undo)"),
            ("ACCEPT_ALL", "Accept All & Exit", "Keep all created islands and exit interactive unwrap mode"),
            ("MODE_SELECT", "Select Mode", "Switch to Face Selection Mode (single-click or multi-select)"),
            ("MODE_EDGES", "Edges Mode", "Switch to click-only line-following Edges Mode"),
        ],
        default="CREATE_ISLAND",
    )

    @classmethod
    def description(cls, context, properties):
        _desc = {
            "CREATE_ISLAND": "Create a custom UV island from the selected faces or enclosed edge loop.",
            "UNWRAP_OPEN_CUT": "Unwrap the touched region along selected edges even when the loop is open.",
            "IMPORT_SEAMS": "Import existing UV seams into Edges Mode for editing or unwrapping.",
            "FLIP_SIDE": "Switch selection to the opposite side of the enclosed edge loop.",
            "TOGGLE_SYMMETRY": "Toggle live mirrored selection across the chosen symmetry axis.",
            "CLEAR_ISLANDS": "Clear remembered custom island borders to start fresh.",
            "ACCEPT_ALL": "Keep all created custom UV islands and exit interactive unwrap mode.",
            "MODE_SELECT": "Switch to Face Selection mode.",
            "MODE_EDGES": "Switch to Edge Loop tracing mode.",
        }
        return _desc.get(getattr(properties, "action", ""), "Run custom unwrap action.")

    @classmethod
    def poll(cls, context):
        return BRUSH_STATE.running

    def execute(self, context):
        BRUSH_STATE.action = self.action
        _redraw_all(context)
        return {"FINISHED"}


CLASSES = (
    BETTERUV_OT_brush_unwrap,
    BETTERUV_OT_brush_unwrap_action,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    if BRUSH_STATE.handle_3d is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(BRUSH_STATE.handle_3d, "WINDOW")
        except Exception:
            pass
    BRUSH_STATE.reset()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

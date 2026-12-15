# Better UV - Blender 5.0+ Add-on
# Copyright (c) 2026 Naho Studio. All rights reserved.

import heapq
import math
from collections import defaultdict, deque

import bmesh
from mathutils import Matrix, Vector


UV_EPS = 1e-5


class _ProgressState:
    """Shared live progress bar state for Better UV panel, header text, and Blender cursor progress."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.active = False
        self.title = ""
        self.stage = ""
        self.factor = 0.0
        self.cancellable = False
        self.cancel_requested = False
        self._wm_started = False
        self._last_pct = -1

    def _set_headers(self, context, text):
        wm = getattr(context, "window_manager", None) if context is not None else None
        if not wm:
            return
        for window in getattr(wm, "windows", ()):
            for area in getattr(getattr(window, "screen", None), "areas", ()):
                if area.type in {"VIEW_3D", "IMAGE_EDITOR"}:
                    try:
                        area.header_text_set(text)
                        area.tag_redraw()
                    except Exception:
                        pass

    def begin(self, context, title, stage="", factor=0.0, cancellable=False, set_header=True):
        self.active = True
        self.title = str(title)
        self.stage = str(stage)
        self.factor = max(0.0, min(1.0, float(factor)))
        self.cancellable = bool(cancellable)
        self.cancel_requested = False
        self._last_pct = int(self.factor * 100.0)
        wm = getattr(context, "window_manager", None) if context is not None else None
        if wm is not None and hasattr(wm, "progress_begin"):
            try:
                wm.progress_begin(0, 100)
                wm.progress_update(self._last_pct)
                self._wm_started = True
            except Exception:
                self._wm_started = False
        if set_header:
            cancel_hint = "   [Esc] Cancel" if self.cancellable else ""
            msg = f"Better UV  |  {self.title}: {self.stage} ({self._last_pct}%){cancel_hint}"
            self._set_headers(context, msg)

    def update(self, context, factor, stage=None, set_header=True):
        self.factor = max(0.0, min(1.0, float(factor)))
        if stage is not None:
            self.stage = str(stage)
        pct = int(self.factor * 100.0)
        wm = getattr(context, "window_manager", None) if context is not None else None
        if self._wm_started and wm is not None and hasattr(wm, "progress_update") and pct != self._last_pct:
            try:
                wm.progress_update(pct)
            except Exception:
                pass
        self._last_pct = pct
        if set_header:
            cancel_hint = "   [Esc] Cancel" if self.cancellable else ""
            msg = f"Better UV  |  {self.title}: {self.stage} ({pct}%){cancel_hint}"
            self._set_headers(context, msg)

    def end(self, context, clear_header=True):
        wm = getattr(context, "window_manager", None) if context is not None else None
        if self._wm_started and wm is not None and hasattr(wm, "progress_end"):
            try:
                wm.progress_end()
            except Exception:
                pass
        self.reset()
        if clear_header:
            self._set_headers(context, None)


PROGRESS_STATE = _ProgressState()


def is_modal_busy(ignore_pack=False, ignore_brush=False, ignore_progress=False):
    """Return True if a modal Better UV session (Smart Pack, Custom Unwrap, or Progress) is active."""
    if (not ignore_progress) and PROGRESS_STATE.active:
        return True
    if not ignore_pack:
        from . import ops_pack
        if ops_pack.PACK_STATE.running:
            return True
    if not ignore_brush:
        from . import ops_brush_unwrap
        if ops_brush_unwrap.BRUSH_STATE.running:
            return True
    return False


def get_edit_mesh_objects(context):
    """Return all unique mesh objects currently in Edit Mode."""
    objs = []
    seen = set()
    in_mode = getattr(context, "objects_in_mode_unique_data", None) or ()
    for obj in in_mode:
        if obj.type == "MESH" and obj.data.name not in seen:
            seen.add(obj.data.name)
            objs.append(obj)
    active = getattr(context, "active_object", None)
    if not objs and active and active.type == "MESH" and active.mode == "EDIT":
        objs.append(active)
    return objs


def is_uv_sync(context):
    return bool(context.scene.tool_settings.use_uv_select_sync)


def is_loop_uv_selected(loop, uv_layer, sync):
    """Blender 5.0+ native UV vertex selection check with safe fallback."""
    if sync:
        return bool(loop.vert.select)
    if hasattr(loop, "uv_select_vert"):
        return bool(loop.uv_select_vert)
    return bool(loop[uv_layer].select)


def set_loop_uv_selected(loop, uv_layer, sync, state):
    """Blender 5.0+ native UV vertex selection setter with safe fallback."""
    if sync:
        loop.vert.select = state
        return
    if hasattr(loop, "uv_select_vert"):
        loop.uv_select_vert = state
    else:
        loop[uv_layer].select = state


def is_edge_uv_selected(loop, uv_layer, sync):
    """Blender 5.0+ native UV edge selection check with safe fallback."""
    if sync:
        return bool(loop.edge.select)
    if hasattr(loop, "uv_select_edge"):
        return bool(loop.uv_select_edge)
    luv = loop[uv_layer]
    if hasattr(luv, "select_edge"):
        return bool(luv.select_edge)
    return bool(luv.select and loop.link_loop_next[uv_layer].select)


def set_edge_uv_selected(loop, uv_layer, sync, state):
    """Blender 5.0+ native UV edge selection setter with safe fallback."""
    if sync:
        loop.edge.select = state
        return
    if hasattr(loop, "uv_select_edge"):
        loop.uv_select_edge = state
    else:
        luv = loop[uv_layer]
        if hasattr(luv, "select_edge"):
            luv.select_edge = state


def bmesh_has_face_selection(bm):
    """Return True if at least one visible face is explicitly selected in 3D/Edit Mode."""
    return any(f.select and not f.hide for f in bm.faces)


def is_face_uv_partially_selected(face, uv_layer, sync, has_face_sel=None):
    """
    Return True if `face` is selected in UV space without bleeding across shared 3D seam vertices:
      - `sync=True` with active face selection (`has_face_sel=True`): strictly requires `face.select`
        so selecting one island NEVER pulls in neighboring islands sharing a 3D seam vertex!
      - `sync=True` with NO face selected (pure Vertex/Edge mode): checks selected edges/verts.
      - `sync=False`: checks `face.uv_select`, UV vertex selection, AND UV edge selection (Blender 5.0+).
    """
    if face.hide:
        return False
    if sync:
        if face.select:
            return True
        if has_face_sel:
            return False
        return bool(any(e.select for e in face.edges) or any(v.select for v in face.verts))
    if not face.select:
        return False
    if hasattr(face, "uv_select") and face.uv_select:
        return True
    return any(
        is_loop_uv_selected(lp, uv_layer, False) or is_edge_uv_selected(lp, uv_layer, False)
        for lp in face.loops
    )


def set_face_uv_selected(face, uv_layer, sync, state):
    """Select or deselect an entire face in UV space (Blender 5.0+ safe)."""
    if sync:
        face.select = state
        for lp in face.loops:
            lp.vert.select = state
            lp.edge.select = state
        return
    if hasattr(face, "uv_select"):
        face.uv_select = state
    for lp in face.loops:
        set_loop_uv_selected(lp, uv_layer, False, state)
        set_edge_uv_selected(lp, uv_layer, False, state)


def flush_uv_selection(bm, sync):
    if sync:
        bm.select_flush_mode()
    elif hasattr(bm, "uv_select_flush_mode"):
        bm.uv_select_flush_mode()


def deselect_all_uv(bm, uv_layer, sync):
    if sync:
        for f in bm.faces:
            f.select = False
        for e in bm.edges:
            e.select = False
        for v in bm.verts:
            v.select = False
        bm.select_flush(False)
        return
    for f in bm.faces:
        if hasattr(f, "uv_select"):
            f.uv_select = False
        for lp in f.loops:
            set_loop_uv_selected(lp, uv_layer, False, False)
            set_edge_uv_selected(lp, uv_layer, False, False)


def extract_uv_islands(bm, uv_layer, sync, selected_only=True, include_all_visible=False):
    """
    Group mesh faces into UV islands based on shared mesh edges whose endpoints
    share identical UV coordinates (within UV_EPS).
    Returns a list of islands, where each island is a list of BMFace.
    """
    if include_all_visible:
        visible_faces = [f for f in bm.faces if not f.hide]
    else:
        visible_faces = [f for f in bm.faces if not f.hide and (sync or f.select)]
        if not visible_faces and not selected_only:
            visible_faces = [f for f in bm.faces if not f.hide]
    if not visible_faces:
        return []

    visible_set = set(visible_faces)
    face_adj = defaultdict(list)
    edge_loops = defaultdict(list)
    for f in visible_faces:
        for lp in f.loops:
            edge_loops[lp.edge].append(lp)

    eps2 = UV_EPS * UV_EPS
    for edge, loops in edge_loops.items():
        n = len(loops)
        if n < 2:
            continue
        for i in range(n):
            lp_a = loops[i]
            f_a = lp_a.face
            uv_a0 = lp_a[uv_layer].uv
            uv_a1 = lp_a.link_loop_next[uv_layer].uv
            va0 = lp_a.vert
            va1 = lp_a.link_loop_next.vert
            for j in range(i + 1, n):
                lp_b = loops[j]
                f_b = lp_b.face
                if f_a == f_b:
                    continue
                uv_b0 = lp_b[uv_layer].uv
                uv_b1 = lp_b.link_loop_next[uv_layer].uv
                vb0 = lp_b.vert
                vb1 = lp_b.link_loop_next.vert
                connected = False
                if va0 == vb0 and va1 == vb1:
                    if (uv_a0 - uv_b0).length_squared < eps2 and (uv_a1 - uv_b1).length_squared < eps2:
                        connected = True
                elif va0 == vb1 and va1 == vb0:
                    if (uv_a0 - uv_b1).length_squared < eps2 and (uv_a1 - uv_b0).length_squared < eps2:
                        connected = True
                if connected:
                    face_adj[f_a].append(f_b)
                    face_adj[f_b].append(f_a)

    has_face_sel = bmesh_has_face_selection(bm) if (selected_only and sync) else False
    visited = set()
    islands = []
    for f in visible_faces:
        if f in visited:
            continue
        comp = []
        q = deque([f])
        visited.add(f)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nb in face_adj.get(cur, ()):
                if nb not in visited and nb in visible_set:
                    visited.add(nb)
                    q.append(nb)
        if not selected_only:
            islands.append(comp)
        else:
            if any(is_face_uv_partially_selected(cf, uv_layer, sync, has_face_sel=has_face_sel) for cf in comp):
                islands.append(comp)
    return islands


def resolve_target_faces_multi(objs, sync):
    """
    Universal selection scope resolver across all Edit Mode mesh objects:
      - If NOTHING is selected OR the ENTIRE visible mesh is selected -> returns ALL visible faces (`is_partial=False`).
      - If ONLY A PART of the mesh is selected (UV selection when sync=False, or 3D selection) ->
        returns ONLY that selected part (`is_partial=True`).
    Returns `(bm_refs, target_faces_by_obj, is_partial)` where `target_faces_by_obj[obj.name] = list[BMFace]`.
    """
    bm_refs = {}
    vis_by_obj = {}
    sel3d_by_obj = {}
    sel_uv_by_obj = {}
    total_vis = 0
    total_sel3d = 0
    total_sel_uv = 0

    for obj in objs:
        bm = bmesh.from_edit_mesh(obj.data)
        bm_refs[obj.name] = bm
        uv_layer = bm.loops.layers.uv.verify()
        vis = [f for f in bm.faces if not f.hide]
        vis_by_obj[obj.name] = vis
        total_vis += len(vis)

        f3d = [f for f in vis if f.select]
        if not f3d:
            # Handle Vertex / Edge select modes where faces aren't directly flagged
            f3d = [f for f in vis if any(v.select for v in f.verts)]
        sel3d_by_obj[obj.name] = f3d
        total_sel3d += len(f3d)

        if not sync:
            fuv = [f for f in vis if f.select and is_face_uv_partially_selected(f, uv_layer, False)]
            sel_uv_by_obj[obj.name] = fuv
            total_sel_uv += len(fuv)

    if total_vis == 0:
        return bm_refs, {o.name: [] for o in objs}, False

    if not sync:
        if 0 < total_sel_uv < total_vis:
            return bm_refs, sel_uv_by_obj, True
        if total_sel_uv == total_vis:
            return bm_refs, vis_by_obj, False

    if 0 < total_sel3d < total_vis:
        return bm_refs, sel3d_by_obj, True

    return bm_refs, vis_by_obj, False


def collect_target_islands_multi(objs, sync, fallback_to_all=True):
    """
    Safely gather target UV islands across ALL Edit Mode objects while keeping every BMesh
    wrapper alive in `bm_refs`!
      - If specific UV islands are selected -> returns ONLY those selected islands.
      - If UV Sync is OFF and a partial 3D face selection exists (with no UV selection) ->
        returns ONLY UV islands belonging to those 3D-selected faces.
      - If NOTHING is selected (or the entire mesh is selected) -> returns ALL visible islands.
    Returns (bm_refs, list_of_(obj, uv_layer, island_faces)).
    """
    bm_refs = {}
    selected_entries = []
    for obj in objs:
        bm = bmesh.from_edit_mesh(obj.data)
        bm_refs[obj.name] = bm
        uv_layer = bm.loops.layers.uv.verify()
        for isl in extract_uv_islands(bm, uv_layer, sync, selected_only=True, include_all_visible=False):
            selected_entries.append((obj, uv_layer, isl))

    if selected_entries:
        return bm_refs, selected_entries

    if not sync:
        total_vis = 0
        total_3d_sel = 0
        for obj in objs:
            bm = bm_refs[obj.name]
            for f in bm.faces:
                if not f.hide:
                    total_vis += 1
                    if f.select:
                        total_3d_sel += 1
        if 0 < total_3d_sel < total_vis:
            partial_entries = []
            for obj in objs:
                bm = bm_refs[obj.name]
                uv_layer = bm.loops.layers.uv.verify()
                if any(f.select and not f.hide for f in bm.faces):
                    for isl in extract_uv_islands(bm, uv_layer, False, selected_only=False, include_all_visible=False):
                        partial_entries.append((obj, uv_layer, isl))
            if partial_entries:
                return bm_refs, partial_entries

    if not fallback_to_all:
        return bm_refs, []

    all_entries = []
    for obj in objs:
        bm = bm_refs[obj.name]
        uv_layer = bm.loops.layers.uv.verify()
        for isl in extract_uv_islands(bm, uv_layer, sync, selected_only=False, include_all_visible=True):
            all_entries.append((obj, uv_layer, isl))
    return bm_refs, all_entries


def face_uv_signed_area(face, uv_layer):
    """Signed 2D area of a face in UV space using shoelace formula (exact for concave ngons)."""
    coords = [lp[uv_layer].uv for lp in face.loops]
    n = len(coords)
    if n < 3:
        return 0.0
    area2 = 0.0
    for i in range(n):
        p0 = coords[i]
        p1 = coords[(i + 1) % n]
        area2 += p0.x * p1.y - p1.x * p0.y
    return 0.5 * area2


def face_world_area(face, matrix_world):
    """
    Exact 3D surface area of a face in world space (accounts for unapplied/non-uniform/negative
    object scale AND concave ngons via signed vector cross-sum!).
    """
    verts = [matrix_world @ v.co for v in face.verts]
    n = len(verts)
    if n < 3:
        return 0.0
    origin = verts[0]
    cross_sum = Vector((0.0, 0.0, 0.0))
    for i in range(1, n - 1):
        cross_sum += (verts[i] - origin).cross(verts[i + 1] - origin)
    return 0.5 * cross_sum.length


def island_uv_area(faces, uv_layer):
    return sum(abs(face_uv_signed_area(f, uv_layer)) for f in faces)


def island_world_area(faces, matrix_world):
    return sum(face_world_area(f, matrix_world) for f in faces)


def island_uv_bounds(faces, uv_layer):
    """Return (min_u, min_v, max_u, max_v)."""
    min_u = float("inf")
    min_v = float("inf")
    max_u = float("-inf")
    max_v = float("-inf")
    for f in faces:
        for lp in f.loops:
            uv = lp[uv_layer].uv
            if uv.x < min_u:
                min_u = uv.x
            if uv.x > max_u:
                max_u = uv.x
            if uv.y < min_v:
                min_v = uv.y
            if uv.y > max_v:
                max_v = uv.y
    if min_u == float("inf"):
        return (0.0, 0.0, 0.0, 0.0)
    return (min_u, min_v, max_u, max_v)


def island_uv_center(faces, uv_layer):
    min_u, min_v, max_u, max_v = island_uv_bounds(faces, uv_layer)
    return Vector(((min_u + max_u) * 0.5, (min_v + max_v) * 0.5))


def transform_island_uv(faces, uv_layer, pivot, scale_x=1.0, scale_y=1.0, angle=0.0, translate=(0.0, 0.0)):
    """Scale, rotate (radians), and translate an island around pivot."""
    ca = math.cos(angle)
    sa = math.sin(angle)
    px, py = pivot.x, pivot.y
    tx, ty = translate[0], translate[1]
    for f in faces:
        for lp in f.loops:
            uv = lp[uv_layer].uv
            dx = (uv.x - px) * scale_x
            dy = (uv.y - py) * scale_y
            rx = dx * ca - dy * sa
            ry = dx * sa + dy * ca
            uv.x = px + rx + tx
            uv.y = py + ry + ty


def triangulate_face_uv(face, uv_layer):
    """Fan-triangulate a face's UV polygon into list of ((x0,y0),(x1,y1),(x2,y2))."""
    pts = [(lp[uv_layer].uv.x, lp[uv_layer].uv.y) for lp in face.loops]
    n = len(pts)
    if n < 3:
        return []
    tris = []
    p0 = pts[0]
    for i in range(1, n - 1):
        tris.append((p0, pts[i], pts[i + 1]))
    return tris


def compute_selection_uv_coverage(context, selected_only=False):
    """Compute percentage of the [0, 1] x [0, 1] UV tile covered by visible faces."""
    objs = get_edit_mesh_objects(context)
    if not objs:
        return 0.0
    sync = is_uv_sync(context)
    total_area = 0.0
    for obj in objs:
        bm = bmesh.from_edit_mesh(obj.data)
        uv_layer = bm.loops.layers.uv.active
        if uv_layer is None:
            continue
        for f in bm.faces:
            if f.hide:
                continue
            if selected_only and not is_face_uv_partially_selected(f, uv_layer, sync):
                continue
            total_area += abs(face_uv_signed_area(f, uv_layer))
    return min(100.0, total_area * 100.0)


def dominant_hv_angle_from_loops(face_uv_loops):
    """
    Compute rotation angle (radians) that aligns an island's actual UV edges
    strictly to Horizontal/Vertical (0 deg / 90 deg).
    NEVER rotates L-shapes, U-shapes, or right-angled strips to 45 deg diagonals!
    """
    edges = []
    half_pi = math.pi * 0.5
    for pts in face_uv_loops:
        n = len(pts)
        for i in range(n):
            p0 = pts[i]
            p1 = pts[(i + 1) % n]
            dx = p1[0] - p0[0]
            dy = p1[1] - p0[1]
            length = math.hypot(dx, dy)
            if length > 1e-6:
                ang = math.atan2(dy, dx) % half_pi
                edges.append((ang, length))
    if not edges:
        return 0.0

    num_bins = 180
    bins = [0.0] * num_bins
    for ang, length in edges:
        b = int((ang / half_pi) * num_bins) % num_bins
        bins[b] += length
        bins[(b - 1) % num_bins] += length * 0.45
        bins[(b + 1) % num_bins] += length * 0.45

    best_bin = max(range(num_bins), key=lambda i: bins[i])
    peak_ang = (best_bin + 0.5) / num_bins * half_pi

    tol = math.radians(5.0)
    sx = 0.0
    sy = 0.0
    for ang, length in edges:
        diff = (ang - peak_ang + half_pi * 0.5) % half_pi - half_pi * 0.5
        if abs(diff) <= tol:
            a4 = ang * 4.0
            sx += length * math.cos(a4)
            sy += length * math.sin(a4)

    if math.hypot(sx, sy) > 1e-9:
        refined = (math.atan2(sy, sx) / 4.0) % half_pi
    else:
        refined = peak_ang

    rot = -refined
    if rot < -math.pi * 0.25:
        rot += half_pi
    if abs(rot) < math.radians(0.15):
        return 0.0
    return rot


def dominant_hv_angle_for_island(island_faces, uv_layer):
    face_loops = [[(lp[uv_layer].uv.x, lp[uv_layer].uv.y) for lp in f.loops] for f in island_faces]
    return dominant_hv_angle_from_loops(face_loops)


def _is_outer_loop_circular(loop_pts):
    """
    Classify whether an outer UV boundary polygon `loop_pts` is circular
    (filled disk, cylinder cap, wheel hub, hollow circular ring/annulus, 6+ gon circle)
    while strictly rejecting squares, subdivided squares, rounded-corner rectangles,
    long strips, and L-shapes.
    """
    n = len(loop_pts)
    if n < 6:
        return False

    area2 = 0.0
    perim = 0.0
    cx_w = 0.0
    cy_w = 0.0
    seg_lens = []
    mids = []
    for i in range(n):
        x0, y0 = loop_pts[i]
        x1, y1 = loop_pts[(i + 1) % n]
        area2 += x0 * y1 - x1 * y0
        dl = math.hypot(x1 - x0, y1 - y0)
        if dl > 1e-9:
            perim += dl
            mx = 0.5 * (x0 + x1)
            my = 0.5 * (y0 + y1)
            cx_w += mx * dl
            cy_w += my * dl
            seg_lens.append(dl)
            mids.append((mx, my))

    area = 0.5 * abs(area2)
    if area < 1e-10 or perim < 1e-8 or not seg_lens:
        return False

    # Isoperimetric circularity: square=0.7854, 15% rounded square=0.845, 8-gon=0.948, circle=1.0
    circ = (4.0 * math.pi * area) / (perim * perim)
    if circ < 0.86:
        return False

    # Rotation-invariant PCA aspect ratio (allows slight oval wheels up to 1.30:1)
    cx = cx_w / perim
    cy = cy_w / perim
    sxx = 0.0
    syy = 0.0
    sxy = 0.0
    for (mx, my), dl in zip(mids, seg_lens):
        dx = mx - cx
        dy = my - cy
        sxx += dl * dx * dx
        syy += dl * dy * dy
        sxy += dl * dx * dy
    tr = sxx + syy
    disc = math.sqrt(max(0.0, (sxx - syy) * (sxx - syy) + 4.0 * sxy * sxy))
    lam_max = max(0.5 * (tr + disc), 1e-12)
    lam_min = max(0.5 * (tr - disc), 1e-12)
    if math.sqrt(lam_max / lam_min) > 1.35:
        return False

    # Perimeter-weighted radial uniformity
    radii = [math.hypot(mx - cx, my - cy) for mx, my in mids]
    mean_r = sum(r * dl for r, dl in zip(radii, seg_lens)) / perim
    if mean_r < 1e-8:
        return False
    var_r = sum(((r - mean_r) ** 2) * dl for r, dl in zip(radii, seg_lens)) / perim
    if (math.sqrt(var_r) / mean_r) > 0.10:
        return False

    # Merge collinear points and reject sharp >= 75-deg corners
    corners = []
    for i in range(n):
        p_prev = loop_pts[(i - 1) % n]
        p_cur = loop_pts[i]
        p_next = loop_pts[(i + 1) % n]
        v1x = p_cur[0] - p_prev[0]
        v1y = p_cur[1] - p_prev[1]
        v2x = p_next[0] - p_cur[0]
        v2y = p_next[1] - p_cur[1]
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        if l1 < 1e-8 or l2 < 1e-8:
            continue
        dot = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
        turn = math.degrees(math.acos(dot))
        if turn > 2.0:
            corners.append(turn)

    if len(corners) < 6 or max(corners) > 75.0:
        return False
    return True


def is_island_circular_uv(island_faces, uv_layer):
    """
    Return True if a UV island has a circular outer silhouette (including solid circular
    disks, cylinder end-caps, wheel hubs, and hollow circular rings/annuli).
    """
    if not island_faces:
        return False

    # Quick single-ngon fast path (e.g. a single 16-gon cylinder cap)
    if len(island_faces) == 1:
        pts = [(lp[uv_layer].uv.x, lp[uv_layer].uv.y) for lp in island_faces[0].loops]
        return _is_outer_loop_circular(pts)

    # Build UV-space node graph and extract outer boundary edges
    node_pos = {}
    edge_counts = defaultdict(int)
    directed_edges = []

    for f in island_faces:
        lps = list(f.loops)
        m = len(lps)
        if m < 3:
            continue
        keys = []
        for lp in lps:
            uv = lp[uv_layer].uv
            k = (round(uv.x / 1e-4), round(uv.y / 1e-4))
            if k not in node_pos:
                node_pos[k] = (uv.x, uv.y)
            keys.append(k)
        for i in range(m):
            k0 = keys[i]
            k1 = keys[(i + 1) % m]
            if k0 == k1:
                continue
            ek = (k0, k1) if k0 < k1 else (k1, k0)
            edge_counts[ek] += 1
            directed_edges.append((k0, k1, ek))

    out_adj = defaultdict(list)
    b_edges = []
    for k0, k1, ek in directed_edges:
        if edge_counts[ek] == 1:
            out_adj[k0].append(k1)
            b_edges.append((k0, k1))

    if not b_edges:
        return False

    # Trace closed boundary loops and select the outermost loop (largest enclosed area)
    used = set()
    best_loop = None
    best_area = -1.0

    for u0, v0 in b_edges:
        if (u0, v0) in used:
            continue
        loop = [u0]
        used.add((u0, v0))
        cur = v0
        guard = 0
        limit = len(b_edges) + 2
        while cur != u0 and guard < limit:
            loop.append(cur)
            nxts = [nb for nb in out_adj.get(cur, ()) if (cur, nb) not in used]
            if not nxts:
                break
            nb = nxts[0]
            used.add((cur, nb))
            cur = nb
            guard += 1
        if cur != u0 or len(loop) < 6:
            continue
        pts = [node_pos[k] for k in loop]
        a2 = 0.0
        for i in range(len(pts)):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % len(pts)]
            a2 += x0 * y1 - x1 * y0
        a = 0.5 * abs(a2)
        if a > best_area:
            best_area = a
            best_loop = pts

    if best_loop is None:
        return False
    if _is_outer_loop_circular(best_loop):
        return True
    return _is_split_circular_ring(best_loop)


def _is_split_circular_ring(loop_pts):
    """
    Detect an almost-closed split circular ring (e.g. a 240°-359° wheel rim or washer
    cut open along one radial seam so it has a single boundary loop).
    Strictly rejects straight strips, 90° elbows, and 180° U-bends!
    """
    if len(loop_pts) < 10:
        return False
    pts = sorted(set((round(x, 6), round(y, 6)) for x, y in loop_pts))
    if len(pts) < 6:
        return False

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    if not _is_outer_loop_circular(hull):
        return False

    cx = sum(p[0] for p in hull) / len(hull)
    cy = sum(p[1] for p in hull) / len(hull)
    angs = sorted(math.atan2(p[1] - cy, p[0] - cx) for p in hull)
    max_gap = 0.0
    for i in range(len(angs)):
        gap = (angs[(i + 1) % len(angs)] - angs[i]) % (2.0 * math.pi)
        if gap > max_gap:
            max_gap = gap
    return math.degrees(2.0 * math.pi - max_gap) >= 240.0


def world_up_snap_angle_for_island(island_faces, uv_layer, matrix_world):
    """
    Compute the exact 90-degree multiple rotation (0, +pi/2, pi, -pi/2) that makes
    an already H/V-straightened UV island consistently upright in 3D World Space:
      - Vertical / angled surfaces (|avg_n.z| < 0.85): aligns +V with World +Z (Up)
      - Horizontal surfaces (|avg_n.z| >= 0.85): aligns +V with World +Y (consistent North)
    Ensures wood grain, bricks, text, and checker letters are never rotated 90° sideways
    or 180° upside down across islands!
    """
    if not island_faces:
        return 0.0

    # Determine dominant 3D face normal to pick World +Z (vertical/angled) vs World +Y (horizontal)
    norm_mat = matrix_world.inverted_safe().transposed().to_3x3()
    avg_n = Vector((0.0, 0.0, 0.0))
    for f in island_faces:
        a = face_world_area(f, matrix_world)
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
        return 0.0

    ux, uy = up_uv.x, up_uv.y
    # Snap strictly by 90-deg multiple so up_uv points to +V (0, +1):
    if uy >= abs(ux):
        return 0.0
    if -uy >= abs(ux):
        return math.pi
    if ux > 0.0:
        return math.pi * 0.5
    return -math.pi * 0.5


def _mirror_vec_on_axis(v, axis_idx, plane_coord):
    if axis_idx == 0:
        return Vector((2.0 * plane_coord - v.x, v.y, v.z))
    if axis_idx == 1:
        return Vector((v.x, 2.0 * plane_coord - v.y, v.z))
    return Vector((v.x, v.y, 2.0 * plane_coord - v.z))


def _kd_find_k(kd, co, k=8):
    """Query up to `k` nearest neighbors in O(log N) using KDTree.find_n (safe fallback to find)."""
    if hasattr(kd, "find_n"):
        return kd.find_n(co, k)
    hit = kd.find(co)
    return [hit] if hit is not None and hit[1] is not None and hit[1] >= 0 else []


def _ordered_face_verts_from_edge(face, u, v):
    """
    Return face vertices ordered starting at `u` going toward adjacent vertex `v`
    (works automatically for both reversed & identical face winding across a mirror plane!).
    """
    vs = list(face.verts)
    n = len(vs)
    try:
        idx = vs.index(u)
    except ValueError:
        return None
    if vs[(idx + 1) % n] == v:
        return [vs[(idx + k) % n] for k in range(n)]
    if vs[(idx - 1) % n] == v:
        return [vs[(idx - k) % n] for k in range(n)]
    return None


def _other_manifold_face(edge, face):
    """Return the unique neighboring face across `edge` (different from `face`), or None if boundary/non-manifold."""
    lfs = edge.link_faces
    if len(lfs) != 2:
        return None
    return lfs[1] if lfs[0] == face else lfs[0]


def detect_symmetry_plane_coord(bm, axis_idx, sample_points=None, kd_verts=None):
    """
    Determine the exact local symmetry plane coordinate along `axis_idx` (0=X, 1=Y, 2=Z)
    across ALL mesh vertices (ignoring temporary hide state so hiding half a mesh NEVER shifts the plane!):
      1. Evaluates `0.0`, `bbox_mid`, and `median_coord` on up to 256 sample points.
      2. Refines the winning candidate to sub-millimeter precision via median midpoint of matched pairs
         (snaps back to exact `0.0` if within `1e-4`).
    Returns `(plane_coord, adaptive_eps, diag)`.
    """
    all_cos = [v.co for v in bm.verts]
    if not all_cos:
        return 0.0, 1e-3, 1.0

    min_x = max_x = all_cos[0].x
    min_y = max_y = all_cos[0].y
    min_z = max_z = all_cos[0].z
    for p in all_cos:
        px, py, pz = p.x, p.y, p.z
        if px < min_x:
            min_x = px
        elif px > max_x:
            max_x = px
        if py < min_y:
            min_y = py
        elif py > max_y:
            max_y = py
        if pz < min_z:
            min_z = pz
        elif pz > max_z:
            max_z = pz

    mins = (min_x, min_y, min_z)
    maxs = (max_x, max_y, max_z)
    diag = math.sqrt(
        (max_x - min_x) ** 2
        + (max_y - min_y) ** 2
        + (max_z - min_z) ** 2
    )
    eps = max(1e-4, diag * 2.5e-3)
    bbox_mid = 0.5 * (mins[axis_idx] + maxs[axis_idx])

    axis_vals = sorted(p[axis_idx] for p in all_cos)
    median_a = axis_vals[len(axis_vals) // 2]

    if sample_points:
        step = max(1, len(sample_points) // 256)
        pts = sample_points[::step]
    else:
        step = max(1, len(all_cos) // 256)
        pts = all_cos[::step]
    if not pts:
        return (0.0 if abs(bbox_mid) <= 1e-4 else bbox_mid), eps, diag

    if kd_verts is None:
        from mathutils import kdtree as _kd
        kd_verts = _kd.KDTree(len(all_cos))
        for i, co in enumerate(all_cos):
            kd_verts.insert(co, i)
        kd_verts.balance()

    tight_tol = max(1e-4, diag * 0.0012)
    tol_score = max(eps * 3.0, diag * 0.012)

    def eval_plane(plane_c):
        tight_hits = 0
        hits = 0
        dists = []
        mids_tight = []
        mids_loose = []
        for p in pts:
            mp = _mirror_vec_on_axis(p, axis_idx, plane_c)
            hit_co, _, dist = kd_verts.find(mp)
            dists.append(dist)
            if dist <= tight_tol:
                tight_hits += 1
                mids_tight.append(0.5 * (p[axis_idx] + hit_co[axis_idx]))
            if dist <= tol_score:
                hits += 1
                mids_loose.append(0.5 * (p[axis_idx] + hit_co[axis_idx]))
        dists.sort()
        med_d = dists[len(dists) // 2] if dists else float("inf")
        return tight_hits, hits, med_d, (mids_tight if len(mids_tight) >= 8 else mids_loose)

    cands = [0.0]
    if abs(bbox_mid) > 1e-4:
        cands.append(bbox_mid)
    if all(abs(median_a - c) > 1e-4 for c in cands):
        cands.append(median_a)

    best_p = 0.0
    best_th = -1
    best_hits = -1
    best_med = float("inf")
    best_mids = []
    for c in cands:
        th, h, md, ms = eval_plane(c)
        # Prioritize exact/tight mirror hits first so sculpted asymmetry on one side NEVER pulls the plane off centerline!
        if (th > best_th) or (th == best_th and (h > best_hits or (h == best_hits and md < best_med - 1e-6))):
            best_p, best_th, best_hits, best_med, best_mids = c, th, h, md, ms

    # Sub-millimeter plane refinement ONLY when it genuinely increases exact tight hits!
    if len(best_mids) >= 8:
        best_mids.sort()
        refined_p = best_mids[len(best_mids) // 2]
        if abs(refined_p) <= 1e-4:
            refined_p = 0.0
        if abs(refined_p - best_p) > 1e-4:
            rth, rh, rmd, _ = eval_plane(refined_p)
            if (rth > best_th + 2) or (rth >= best_th and rh > best_hits and rmd < best_med * 0.85):
                best_p = refined_p

    return best_p, eps, diag


def build_vertex_symmetry_map(bm, axis="X", include_hidden=True, sample_points=None):
    """
    Hybrid Topological Wavefront + Sub-Millimeter Spatial vertex symmetry solver:
      1. Computes exact symmetry plane across ALL vertices (immune to hidden faces & slight offsets!).
      2. Locks high-confidence mutual-nearest-neighbor seeds (capped at 35% of local edge length so
         dense armpit/finger/eye vertices NEVER snap to the wrong neighbor!).
      3. Propagates exact vertex & face correspondence outward via priority-queue Topological Wavefront
         BFS across shared quad/tri faces — achieves 100% match even on sculpted, posed, or slightly
         asymmetric characters where pure KDTree fails!
      4. Multi-candidate `kd.find_n(6)` spatial fallback for any remaining disconnected/asymmetric vertices.
    Returns `(plane_coord, eps, vert_mirror_dict)` mapping `{vert_index: mirrored_vert_index}`.
    """
    axis_idx = {"X": 0, "Y": 1, "Z": 2}.get(axis, 0)
    bm.verts.index_update()
    bm.verts.ensure_lookup_table()
    bm.edges.index_update()
    bm.edges.ensure_lookup_table()
    bm.faces.index_update()
    bm.faces.ensure_lookup_table()

    all_verts = list(bm.verts)
    if not all_verts:
        return 0.0, 1e-3, {}

    from mathutils import kdtree as _kd
    kd = _kd.KDTree(len(all_verts))
    for i, v in enumerate(all_verts):
        kd.insert(v.co, i)
    kd.balance()

    plane_c, eps, diag = detect_symmetry_plane_coord(bm, axis_idx, sample_points=sample_points, kd_verts=kd)
    two_p = 2.0 * plane_c

    # Per-vertex shortest incident edge length -> prevents dense-area wrong-neighbor snapping!
    n_v = len(all_verts)
    min_edge_len = [float("inf")] * n_v
    for e in bm.edges:
        v0, v1 = e.verts[0], e.verts[1]
        el = (v1.co - v0.co).length
        if el > 1e-8:
            i0, i1 = v0.index, v1.index
            if el < min_edge_len[i0]:
                min_edge_len[i0] = el
            if el < min_edge_len[i1]:
                min_edge_len[i1] = el
    default_el = max(eps, diag * 0.005)
    for i in range(n_v):
        if min_edge_len[i] == float("inf"):
            min_edge_len[i] = default_el

    # Single nearest neighbor per vertex (O(V log V) in C)
    nn_idx = [-1] * n_v
    nn_dist = [float("inf")] * n_v
    if axis_idx == 0:
        for v in all_verts:
            co = v.co
            _, hi, d = kd.find(Vector((two_p - co.x, co.y, co.z)))
            nn_idx[v.index] = hi
            nn_dist[v.index] = d
    elif axis_idx == 1:
        for v in all_verts:
            co = v.co
            _, hi, d = kd.find(Vector((co.x, two_p - co.y, co.z)))
            nn_idx[v.index] = hi
            nn_dist[v.index] = d
    else:
        for v in all_verts:
            co = v.co
            _, hi, d = kd.find(Vector((co.x, co.y, two_p - co.z)))
            nn_idx[v.index] = hi
            nn_dist[v.index] = d

    # Phase 1: Ultra-tight MUTUAL nearest-neighbor anchor seeds (immune to 1-column drift in dense/sculpted areas!)
    vert_mirror = {}
    seed_cap = max(1e-4, diag * 0.0025)
    for vi in range(n_v):
        ui = nn_idx[vi]
        if ui < 0 or nn_idx[ui] != vi:
            continue
        local_cap = min(seed_cap, min(min_edge_len[vi], min_edge_len[ui]) * 0.28)
        if nn_dist[vi] <= local_cap and nn_dist[ui] <= local_cap:
            vert_mirror[vi] = ui
            vert_mirror[ui] = vi

    # If heavily sculpted/shifted mesh had very few ultra-tight seeds, relax once while STILL requiring mutual best match
    if len(vert_mirror) < max(4, int(n_v * 0.04)):
        relaxed_cap = max(eps * 5.0, diag * 0.020)
        for vi in range(n_v):
            if vi in vert_mirror:
                continue
            ui = nn_idx[vi]
            if ui >= 0 and ui not in vert_mirror and nn_idx[ui] == vi:
                local_cap = min(relaxed_cap, min(min_edge_len[vi], min_edge_len[ui]) * 0.42)
                if nn_dist[vi] <= local_cap and nn_dist[ui] <= local_cap:
                    vert_mirror[vi] = ui
                    vert_mirror[ui] = vi

    locked_seeds = set(vert_mirror.keys())

    # Phase 2: Priority-Queue Topological Wavefront Propagation (propagates exact symmetry across sculpted/dense regions!)
    edge_lookup = {}
    for e in bm.edges:
        a, b = e.verts[0].index, e.verts[1].index
        edge_lookup[(a, b) if a < b else (b, a)] = e

    max_topo_drift = max(eps * 20.0, diag * 0.14)
    pq = []
    tie = 0

    def _enqueue_face_pair(f, fm, u, v, um, vm, priority):
        nonlocal tie
        if len(f.verts) != len(fm.verts):
            return
        tie += 1
        heapq.heappush(pq, (priority, tie, f, fm, u, v, um, vm))

    # Seed wavefront from:
    #   (A) Every centerline edge (u == u' and v == v') -> pairs its left & right adjacent faces directly!
    #   (B) Every mutual-seed edge (u -> u', v -> v') whose mirrored edge e' exists!
    seen_seed_edges = set()
    for e in bm.edges:
        a, b = e.verts[0].index, e.verts[1].index
        ma = vert_mirror.get(a)
        mb = vert_mirror.get(b)
        if ma is None or mb is None:
            continue
        em = edge_lookup.get((ma, mb) if ma < mb else (mb, ma))
        if em is None:
            continue
        ek = (e.index, em.index) if e.index <= em.index else (em.index, e.index)
        if ek in seen_seed_edges:
            continue
        seen_seed_edges.add(ek)

        va, vb = e.verts[0], e.verts[1]
        vma, vmb = all_verts[ma], all_verts[mb]
        err_e = 0.5 * (nn_dist[a] + nn_dist[b])

        if e == em and len(e.link_faces) == 2:
            f0, f1 = e.link_faces[0], e.link_faces[1]
            if len(f0.verts) == len(f1.verts):
                fc_err = (_mirror_vec_on_axis(f0.calc_center_median(), axis_idx, plane_c) - f1.calc_center_median()).length
                if fc_err <= max_topo_drift:
                    _enqueue_face_pair(f0, f1, va, vb, vma, vmb, err_e + fc_err * 0.25)
        elif e != em:
            lfs_a = e.link_faces
            lfs_b = em.link_faces
            if len(lfs_a) == 1 and len(lfs_b) == 1:
                f0, fm0 = lfs_a[0], lfs_b[0]
                fc_err = (_mirror_vec_on_axis(f0.calc_center_median(), axis_idx, plane_c) - fm0.calc_center_median()).length
                if fc_err <= max_topo_drift:
                    _enqueue_face_pair(f0, fm0, va, vb, vma, vmb, err_e + fc_err * 0.25)
            elif len(lfs_a) == 2 and len(lfs_b) == 2:
                f0, f1 = lfs_a[0], lfs_a[1]
                g0, g1 = lfs_b[0], lfs_b[1]
                mc0 = _mirror_vec_on_axis(f0.calc_center_median(), axis_idx, plane_c)
                mc1 = _mirror_vec_on_axis(f1.calc_center_median(), axis_idx, plane_c)
                c_g0, c_g1 = g0.calc_center_median(), g1.calc_center_median()
                d_direct = (mc0 - c_g0).length + (mc1 - c_g1).length
                d_swap = (mc0 - c_g1).length + (mc1 - c_g0).length
                if d_direct <= d_swap:
                    if (mc0 - c_g0).length <= max_topo_drift:
                        _enqueue_face_pair(f0, g0, va, vb, vma, vmb, err_e + (mc0 - c_g0).length * 0.25)
                    if (mc1 - c_g1).length <= max_topo_drift:
                        _enqueue_face_pair(f1, g1, va, vb, vma, vmb, err_e + (mc1 - c_g1).length * 0.25)
                else:
                    if (mc0 - c_g1).length <= max_topo_drift:
                        _enqueue_face_pair(f0, g1, va, vb, vma, vmb, err_e + (mc0 - c_g1).length * 0.25)
                    if (mc1 - c_g0).length <= max_topo_drift:
                        _enqueue_face_pair(f1, g0, va, vb, vma, vmb, err_e + (mc1 - c_g0).length * 0.25)

    matched_faces = {}
    while pq:
        _, _, f, fm, u, v, um, vm = heapq.heappop(pq)
        fi, fmi = f.index, fm.index
        if fi in matched_faces or fmi in matched_faces:
            continue

        seq_f = _ordered_face_verts_from_edge(f, u, v)
        seq_m = _ordered_face_verts_from_edge(fm, um, vm)
        if seq_f is None or seq_m is None or len(seq_f) != len(seq_m):
            continue

        # Verify consistency against already-mapped vertices & spatial sanity drift guard
        ok = True
        new_pairs = []
        for a, am in zip(seq_f, seq_m):
            ai, ami = a.index, am.index
            prev_a = vert_mirror.get(ai)
            prev_am = vert_mirror.get(ami)
            if prev_a is not None and prev_a != ami:
                ok = False
                break
            if prev_am is not None and prev_am != ai:
                ok = False
                break
            if prev_a is None:
                drift = (_mirror_vec_on_axis(a.co, axis_idx, plane_c) - am.co).length
                if drift > max_topo_drift:
                    ok = False
                    break
                new_pairs.append((ai, ami))

        if not ok:
            continue

        matched_faces[fi] = fmi
        matched_faces[fmi] = fi
        for ai, ami in new_pairs:
            vert_mirror[ai] = ami
            vert_mirror[ami] = ai

        # Propagate across every shared manifold edge of `(f, fm)`!
        n_fv = len(seq_f)
        for k in range(n_fv):
            a0, a1 = seq_f[k], seq_f[(k + 1) % n_fv]
            b0, b1 = seq_m[k], seq_m[(k + 1) % n_fv]
            ea = edge_lookup.get((a0.index, a1.index) if a0.index < a1.index else (a1.index, a0.index))
            eb = edge_lookup.get((b0.index, b1.index) if b0.index < b1.index else (b1.index, b0.index))
            if ea is None or eb is None:
                continue
            nb_f = _other_manifold_face(ea, f)
            nb_m = _other_manifold_face(eb, fm)
            if nb_f is None or nb_m is None:
                continue
            if nb_f.index in matched_faces or nb_m.index in matched_faces:
                continue
            if len(nb_f.verts) != len(nb_m.verts):
                continue
            fc_err = (_mirror_vec_on_axis(nb_f.calc_center_median(), axis_idx, plane_c) - nb_m.calc_center_median()).length
            if fc_err <= max_topo_drift:
                _enqueue_face_pair(nb_f, nb_m, a0, a1, b0, b1, fc_err)

    # Phase 3: Multi-candidate spatial fallback (`find_n(6)`) for any remaining unmatched vertices
    fb_tol = max(eps * 4.0, diag * 0.015)
    for v in all_verts:
        vi = v.index
        if vi in vert_mirror:
            continue
        mv = _mirror_vec_on_axis(v.co, axis_idx, plane_c)
        cands = _kd_find_k(kd, mv, k=6)
        best_ui = None
        best_score = float("inf")
        v_val = len(v.link_edges)
        for _, hit_i, dist in cands:
            if dist > fb_tol:
                continue
            ui = all_verts[hit_i].index
            if ui in locked_seeds and vert_mirror.get(ui) != vi:
                continue
            # Prefer unclaimed vertices with matching topological valence
            val_pen = 0.0 if len(all_verts[hit_i].link_edges) == v_val else (eps * 0.5)
            used_pen = (eps * 1.5) if (ui in vert_mirror and vert_mirror[ui] != vi) else 0.0
            sc = dist + val_pen + used_pen
            if sc < best_score:
                best_score = sc
                best_ui = ui
        if best_ui is not None:
            vert_mirror[vi] = best_ui
            if best_ui not in vert_mirror:
                vert_mirror[best_ui] = vi

    if not include_hidden:
        vert_mirror = {
            k: v for k, v in vert_mirror.items()
            if (not all_verts[k].hide) and (not all_verts[v].hide)
        }

    return plane_c, eps, vert_mirror


def symmetrize_bmesh_selection(bm, axis="X", mode="FACE"):
    """
    Hybrid Topological + Spatial Edit Mode selection mirroring across local `axis` ("X", "Y", or "Z").
    Works accurately even on sculpted, dense, or slightly asymmetric characters!
    Returns `(added_count, matched_indices_set, plane_coord)`.
    """
    plane_c, eps, vert_mirror = build_vertex_symmetry_map(bm, axis=axis, include_hidden=True)
    if not vert_mirror:
        return 0, set(), plane_c

    if mode == "FACE":
        bm.faces.index_update()
        bm.faces.ensure_lookup_table()
        sel_faces = [f for f in bm.faces if f.select and not f.hide]
        if not sel_faces:
            return 0, set(), plane_c
        mmap = build_symmetry_mirror_map(bm, axis=axis, mode="FACE", vert_mirror_info=(plane_c, eps, vert_mirror), include_hidden=True)
        added = 0
        matched_idxs = set()
        n_f = len(bm.faces)
        for f in sel_faces:
            mi = mmap.get(f.index)
            if mi is not None and 0 <= mi < n_f and not bm.faces[mi].hide:
                mf = bm.faces[mi]
                matched_idxs.add(mi)
                if not mf.select:
                    mf.select = True
                    for lp in mf.loops:
                        lp.vert.select = True
                        lp.edge.select = True
                    added += 1
        bm.select_flush_mode()
        return added, matched_idxs, plane_c

    if mode == "EDGE":
        bm.edges.index_update()
        bm.edges.ensure_lookup_table()
        sel_edges = [e for e in bm.edges if e.select and not e.hide]
        if not sel_edges:
            return 0, set(), plane_c
        mmap = build_symmetry_mirror_map(bm, axis=axis, mode="EDGE", vert_mirror_info=(plane_c, eps, vert_mirror), include_hidden=True)
        added = 0
        matched_idxs = set()
        n_e = len(bm.edges)
        for e in sel_edges:
            mi = mmap.get(e.index)
            if mi is not None and 0 <= mi < n_e and not bm.edges[mi].hide:
                me = bm.edges[mi]
                matched_idxs.add(mi)
                if not me.select:
                    me.select = True
                    me.verts[0].select = True
                    me.verts[1].select = True
                    added += 1
        bm.select_flush_mode()
        return added, matched_idxs, plane_c

    # VERT mode
    bm.verts.index_update()
    bm.verts.ensure_lookup_table()
    sel_verts = [v for v in bm.verts if v.select and not v.hide]
    if not sel_verts:
        return 0, set(), plane_c
    added = 0
    matched_idxs = set()
    n_v = len(bm.verts)
    for v in sel_verts:
        mi = vert_mirror.get(v.index)
        if mi is not None and 0 <= mi < n_v and not bm.verts[mi].hide:
            mv = bm.verts[mi]
            matched_idxs.add(mi)
            if not mv.select:
                mv.select = True
                added += 1
    bm.select_flush_mode()
    return added, matched_idxs, plane_c


def build_symmetry_mirror_map(bm, axis="X", mode="EDGE", vert_mirror_info=None, include_hidden=True):
    """
    Hybrid Topological + Multi-Candidate Spatial lookup `{index: mirrored_index}` for edges
    (`mode == "EDGE"`) or faces (`mode == "FACE"`) across local `axis` ("X", "Y", "Z").
      - Primary pass: O(1) topological vertex-tuple lookup using the wavefront-propagated `vert_mirror`.
      - Fallback pass: O(log N) `kd.find_n(8)` multi-candidate spatial lookup with adaptive per-edge
        tolerance (NEVER uses O(N^2) `find_range`, NEVER silently drops meshes > 8k unmatched!).
      - Enforces clean symmetric involution (`mirror_map[a] = b` <=> `mirror_map[b] = a`) where consistent.
    """
    axis_idx = {"X": 0, "Y": 1, "Z": 2}.get(axis, 0)
    if vert_mirror_info is None:
        plane_c, eps, vert_mirror = build_vertex_symmetry_map(bm, axis=axis, include_hidden=True)
    else:
        plane_c, eps, vert_mirror = vert_mirror_info

    if not vert_mirror:
        return {}

    base_tol = eps * 3.5

    if mode == "EDGE":
        bm.edges.index_update()
        edges = list(bm.edges) if include_hidden else [e for e in bm.edges if not e.hide]
        if not edges:
            return {}

        edge_by_verts = {}
        for e in edges:
            a = e.verts[0].index
            b = e.verts[1].index
            edge_by_verts[(a, b) if a < b else (b, a)] = e.index

        mirror_map = {}
        unmatched = []
        for e in edges:
            ma = vert_mirror.get(e.verts[0].index)
            mb = vert_mirror.get(e.verts[1].index)
            if ma is not None and mb is not None:
                hit = edge_by_verts.get((ma, mb) if ma < mb else (mb, ma))
                if hit is not None:
                    mirror_map[e.index] = hit
                    continue
            unmatched.append(e)

        # Multi-candidate O(log E) `find_n(8)` fallback for any remaining non-topologically-identical edges
        if unmatched:
            from mathutils import kdtree as _kd
            kd = _kd.KDTree(len(edges))
            for i, ce in enumerate(edges):
                kd.insert((ce.verts[0].co + ce.verts[1].co) * 0.5, i)
            kd.balance()
            for e in unmatched:
                v0, v1 = e.verts[0].co, e.verts[1].co
                elen = (v1 - v0).length
                tol = max(base_tol, min(elen * 0.45, base_tol * 4.0))
                m0 = _mirror_vec_on_axis(v0, axis_idx, plane_c)
                m1 = _mirror_vec_on_axis(v1, axis_idx, plane_c)
                mm = (m0 + m1) * 0.5
                best_idx = None
                best_err = float("inf")
                for _, idx_c, dist_c in _kd_find_k(kd, mm, k=8):
                    if dist_c > tol * 2.5:
                        continue
                    ce = edges[idx_c]
                    c0, c1 = ce.verts[0].co, ce.verts[1].co
                    err_a = max((c0 - m0).length, (c1 - m1).length)
                    err_b = max((c0 - m1).length, (c1 - m0).length)
                    err = err_a if err_a < err_b else err_b
                    if err <= tol and err < best_err:
                        best_err = err
                        best_idx = ce.index
                if best_idx is not None:
                    mirror_map[e.index] = best_idx
                    if best_idx not in mirror_map:
                        mirror_map[best_idx] = e.index
        return mirror_map

    # FACE mode
    bm.faces.index_update()
    faces = list(bm.faces) if include_hidden else [f for f in bm.faces if not f.hide]
    if not faces:
        return {}

    face_by_verts = {}
    for f in faces:
        key = tuple(sorted(v.index for v in f.verts))
        face_by_verts[key] = f.index

    mirror_map = {}
    unmatched = []
    for f in faces:
        mvs = [vert_mirror.get(v.index) for v in f.verts]
        if None not in mvs:
            mvs.sort()
            hit = face_by_verts.get(tuple(mvs))
            if hit is not None:
                mirror_map[f.index] = hit
                continue
        unmatched.append(f)

    if unmatched:
        from mathutils import kdtree as _kd
        kd = _kd.KDTree(len(faces))
        for i, cf in enumerate(faces):
            kd.insert(cf.calc_center_median(), i)
        kd.balance()
        for f in unmatched:
            mc = _mirror_vec_on_axis(f.calc_center_median(), axis_idx, plane_c)
            f_v_mir = [_mirror_vec_on_axis(v.co, axis_idx, plane_c) for v in f.verts]
            best_idx = None
            best_err = float("inf")
            for _, idx_c, dist_c in _kd_find_k(kd, mc, k=8):
                if dist_c > base_tol * 3.0:
                    continue
                cf = faces[idx_c]
                if len(cf.verts) != len(f.verts):
                    continue
                v_err = max(min((cv.co - mv).length for cv in cf.verts) for mv in f_v_mir)
                if v_err <= base_tol * 2.0 and (v_err + dist_c) < best_err:
                    best_err = v_err + dist_c
                    best_idx = cf.index
            if best_idx is not None:
                mirror_map[f.index] = best_idx
                if best_idx not in mirror_map:
                    mirror_map[best_idx] = f.index
    return mirror_map


def get_texture_dimensions(props):
    """Return `(tex_w, tex_h)` in pixels from `props.texture_size` and `props.texture_aspect`."""
    try:
        base = max(64, int(getattr(props, "texture_size", "2048")))
    except (TypeError, ValueError):
        base = 2048
    aspect = getattr(props, "texture_aspect", "1_1")
    if aspect == "2_1":
        return base, max(64, base // 2)
    if aspect == "1_2":
        return max(64, base // 2), base
    if aspect == "4_1":
        return base, max(64, base // 4)
    if aspect == "1_4":
        return max(64, base // 4), base
    return base, base


def get_effective_pack_margin(props):
    """
    Compute the effective 0-1 UV packing margin:
      - `pack_margin_unit == "PX"` -> `pack_margin_px / min(tex_w, tex_h)` (real pixel padding!)
      - `pack_margin_unit == "UV"` -> raw `pack_margin`
    Clamped safely to `[0.0, 0.25]`.
    """
    unit = getattr(props, "pack_margin_unit", "UV")
    if unit == "PX":
        px = max(0, int(getattr(props, "pack_margin_px", 8)))
        tex_w, tex_h = get_texture_dimensions(props)
        ref = float(max(64, min(tex_w, tex_h)))
        return min(0.25, float(px) / ref)
    return max(0.0, min(0.25, float(getattr(props, "pack_margin", 0.002))))


def make_view_depth_bias_matrix(proj, persp_bias, ortho_ndc_bias):
    """
    Build a view-space depth-bias matrix that nudges vertices strictly toward the camera
    with EXACTLY 0.000000 pixels of screen X/Y shift (works in Perspective & Orthographic,
    at any object scale or zoom level, on OpenGL, Vulkan, and Metal).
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

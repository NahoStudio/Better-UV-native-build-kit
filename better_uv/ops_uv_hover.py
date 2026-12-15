# Better UV - Blender 5.0+ Extension
# Copyright (c) 2026 Naho Studio. All rights reserved.

import math
import time

import bpy
import bmesh

try:
    import gpu
    from gpu_extras.batch import batch_for_shader
    _HAS_GPU = True
except ImportError:
    _HAS_GPU = False

from . import ops_check, ops_rectify, uv_utils


class _UVHoverState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.running = False
        self.stop_requested = False
        self.handle_uv = None


UV_HOVER_STATE = _UVHoverState()


def is_uv_hover_active():
    return bool(UV_HOVER_STATE.running)


def _find_uv_region_under_mouse(context, mouse_x, mouse_y):
    """Return `(area, window_region)` when `(mouse_x, mouse_y)` is directly over an uncovered UV Editor canvas."""
    wm = getattr(context, "window_manager", None)
    if not wm:
        return None, None
    win = getattr(context, "window", None)
    windows = [win] if win else list(wm.windows)
    for w in windows:
        for area in w.screen.areas:
            if area.type != "IMAGE_EDITOR":
                continue
            if not (area.x <= mouse_x <= area.x + area.width and area.y <= mouse_y <= area.y + area.height):
                continue
            win_reg = None
            for reg in area.regions:
                if reg.type == "WINDOW":
                    if reg.x <= mouse_x <= reg.x + reg.width and reg.y <= mouse_y <= reg.y + reg.height:
                        win_reg = reg
                elif reg.width > 1 and reg.height > 1:
                    if reg.x <= mouse_x <= reg.x + reg.width and reg.y <= mouse_y <= reg.y + reg.height:
                        return None, None
            if win_reg is not None:
                return area, win_reg
    return None, None


def _point_in_tri_2d(px, py, a, b, c):
    d1 = (px - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (py - b[1])
    d2 = (px - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (py - c[1])
    d3 = (px - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (py - a[1])
    has_neg = (d1 < 0.0) or (d2 < 0.0) or (d3 < 0.0)
    has_pos = (d1 > 0.0) or (d2 > 0.0) or (d3 > 0.0)
    return not (has_neg and has_pos)


def _point_to_seg_dist_2d(px, py, ax, ay, bx, by):
    dx = bx - ax
    dy = by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _redraw_uv_and_3d(context):
    wm = getattr(context, "window_manager", None)
    if not wm:
        return
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type in {"IMAGE_EDITOR", "VIEW_3D"}:
                area.tag_redraw()


def _build_uv_hover_cache(context):
    """
    Build fast read-only lookup structures for all visible UV islands & split seam edge pairs:
      - `islands`: list of dicts `{obj_name, face_indices, bbox, tris, outline_lines}`
      - `seam_edges`: list of dicts `{obj_name, edge_idx, p0, p1, q0, q1, isl_a, isl_b}`
    """
    objs = uv_utils.get_edit_mesh_objects(context)
    sync = uv_utils.is_uv_sync(context)
    eps2 = (uv_utils.UV_EPS * 2.0) ** 2

    islands_out = []
    seam_edges_out = []

    for obj in objs:
        bm = bmesh.from_edit_mesh(obj.data)
        uv_layer = bm.loops.layers.uv.active
        if uv_layer is None:
            continue
        bm.faces.index_update()
        bm.edges.index_update()

        isls = uv_utils.extract_uv_islands(bm, uv_layer, sync, selected_only=False, include_all_visible=True)
        face_to_global_isl = {}
        base_idx = len(islands_out)

        for local_i, isl in enumerate(isls):
            g_idx = base_idx + local_i
            bbox = uv_utils.island_uv_bounds(isl, uv_layer)
            tris = []
            for f in isl:
                face_to_global_isl[f] = g_idx
                tris.extend(uv_utils.triangulate_face_uv(f, uv_layer))
            # Outer boundary lines for subtle hovered-island highlight
            e_cnt = {}
            d_edges = []
            for f in isl:
                lps = list(f.loops)
                m = len(lps)
                pts = [(lp[uv_layer].uv.x, lp[uv_layer].uv.y) for lp in lps]
                ks = [(round(x / 1e-4), round(y / 1e-4)) for x, y in pts]
                for i in range(m):
                    k0, k1 = ks[i], ks[(i + 1) % m]
                    if k0 == k1:
                        continue
                    ek = (k0, k1) if k0 < k1 else (k1, k0)
                    e_cnt[ek] = e_cnt.get(ek, 0) + 1
                    d_edges.append((pts[i], pts[(i + 1) % m], ek))
            outline = []
            for p0, p1, ek in d_edges:
                if e_cnt[ek] == 1:
                    outline.append(p0)
                    outline.append(p1)

            islands_out.append({
                "obj_name": obj.name,
                "face_indices": [f.index for f in isl],
                "bbox": bbox,
                "tris": tris,
                "outline": outline,
            })

        # Extract every split manifold UV seam edge pair (links both sides in UV space!)
        for e in bm.edges:
            if e.hide or len(e.link_faces) != 2:
                continue
            f0, f1 = e.link_faces[0], e.link_faces[1]
            if f0.hide or f1.hide:
                continue
            ia = face_to_global_isl.get(f0)
            ib = face_to_global_isl.get(f1)
            if ia is None or ib is None:
                continue
            lp0 = next((lp for lp in f0.loops if lp.edge == e), None)
            lp1 = next((lp for lp in f1.loops if lp.edge == e), None)
            if lp0 is None or lp1 is None:
                continue
            au0, au1 = lp0[uv_layer].uv, lp0.link_loop_next[uv_layer].uv
            va0, va1 = lp0.vert, lp0.link_loop_next.vert
            bu0, bu1 = lp1[uv_layer].uv, lp1.link_loop_next[uv_layer].uv
            vb0, vb1 = lp1.vert, lp1.link_loop_next.vert
            welded = (
                (va0 == vb0 and va1 == vb1 and (au0 - bu0).length_squared < eps2 and (au1 - bu1).length_squared < eps2)
                or (va0 == vb1 and va1 == vb0 and (au0 - bu1).length_squared < eps2 and (au1 - bu0).length_squared < eps2)
            )
            if welded:
                continue
            p0 = (au0.x, au0.y)
            p1 = (au1.x, au1.y)
            q0 = (bu0.x, bu0.y)
            q1 = (bu1.x, bu1.y)
            seam_edges_out.append({
                "obj_name": obj.name,
                "edge_idx": e.index,
                "p0": p0, "p1": p1,
                "q0": q0, "q1": q1,
                "isl_a": ia, "isl_b": ib,
            })
            seam_edges_out.append({
                "obj_name": obj.name,
                "edge_idx": e.index,
                "p0": q0, "p1": q1,
                "q0": p0, "q1": p1,
                "isl_a": ib, "isl_b": ia,
            })

    return islands_out, seam_edges_out


class BETTERUV_OT_uv_hover(bpy.types.Operator):
    """Preview UV seam pairs on hover and run quick actions under the cursor"""
    bl_idname = "better_uv.uv_hover"
    bl_label = "UV Hover"
    bl_options = {"REGISTER", "UNDO"}

    _timer = None
    _draw_handle_uv = None
    _islands = None
    _seam_edges = None
    _hovered_seam = None      # dict from `_seam_edges`
    _hovered_isl_idx = None   # int index into `_islands`
    _last_cache_time = 0.0
    _last_hover_time = 0.0

    @classmethod
    def poll(cls, context):
        return UV_HOVER_STATE.running or (
            getattr(context, "mode", None) == "EDIT_MESH" and not uv_utils.is_modal_busy()
        )

    def _rebuild_cache(self, context):
        self._islands, self._seam_edges = _build_uv_hover_cache(context)
        self._last_cache_time = time.monotonic()

    def _update_hover(self, context, mouse_x, mouse_y):
        area, region = _find_uv_region_under_mouse(context, mouse_x, mouse_y)
        if region is None:
            if self._hovered_seam is not None or self._hovered_isl_idx is not None:
                self._hovered_seam = None
                self._hovered_isl_idx = None
                _redraw_uv_and_3d(context)
            return

        v2d = getattr(region, "view2d", None)
        if v2d is None:
            return
        rx = mouse_x - region.x
        ry = mouse_y - region.y
        u, v = v2d.region_to_view(rx, ry)
        u_ref, v_ref = v2d.region_to_view(rx + 16.0, ry + 16.0)
        tol_uv = max(abs(u_ref - u), abs(v_ref - v), 1e-4)

        # 1. Pick closest seam edge within ~16 screen pixels
        best_d = tol_uv
        best_seam = None
        for se in (self._seam_edges or ()):
            p0, p1 = se["p0"], se["p1"]
            if (
                u < min(p0[0], p1[0]) - best_d
                or u > max(p0[0], p1[0]) + best_d
                or v < min(p0[1], p1[1]) - best_d
                or v > max(p0[1], p1[1]) + best_d
            ):
                continue
            d = _point_to_seg_dist_2d(u, v, p0[0], p0[1], p1[0], p1[1])
            if d < best_d:
                best_d = d
                best_seam = se

        # 2. Pick island directly under cursor (falls back to hovered seam's island)
        hit_isl = None
        for idx_i, isl in enumerate(self._islands or ()):
            b = isl["bbox"]
            if b[0] <= u <= b[2] and b[1] <= v <= b[3]:
                for tri in isl["tris"]:
                    if _point_in_tri_2d(u, v, tri[0], tri[1], tri[2]):
                        hit_isl = idx_i
                        break
            if hit_isl is not None:
                break
        if hit_isl is None and best_seam is not None:
            hit_isl = best_seam["isl_a"]

        if best_seam is not self._hovered_seam or hit_isl != self._hovered_isl_idx:
            self._hovered_seam = best_seam
            self._hovered_isl_idx = hit_isl
            area.tag_redraw()

    def _draw_uv_callback(self):
        if not _HAS_GPU or not UV_HOVER_STATE.running:
            return
        try:
            shader = gpu.shader.from_builtin("UNIFORM_COLOR")
            gpu.state.blend_set("ALPHA")

            # Subtle highlight on hovered island perimeter
            if self._hovered_isl_idx is not None and self._islands and 0 <= self._hovered_isl_idx < len(self._islands):
                outline = self._islands[self._hovered_isl_idx]["outline"]
                if outline:
                    gpu.state.line_width_set(2.0)
                    b_o = batch_for_shader(shader, "LINES", {"pos": outline})
                    shader.bind()
                    shader.uniform_float("color", (0.35, 0.90, 1.0, 0.55))
                    b_o.draw(shader)

            # Seam-Pair Preview: Yellow hovered edge + Cyan twin partner + subtle connector line!
            if self._hovered_seam is not None:
                se = self._hovered_seam
                p0, p1 = se["p0"], se["p1"]
                q0, q1 = se["q0"], se["q1"]
                mp = ((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5)
                mq = ((q0[0] + q1[0]) * 0.5, (q0[1] + q1[1]) * 0.5)

                gpu.state.line_width_set(1.5)
                b_c = batch_for_shader(shader, "LINES", {"pos": [mp, mq]})
                shader.bind()
                shader.uniform_float("color", (0.85, 0.95, 1.0, 0.45))
                b_c.draw(shader)

                gpu.state.line_width_set(4.0)
                b_p = batch_for_shader(shader, "LINES", {"pos": [p0, p1]})
                shader.bind()
                shader.uniform_float("color", (1.0, 0.86, 0.15, 0.98))
                b_p.draw(shader)

                b_q = batch_for_shader(shader, "LINES", {"pos": [q0, q1]})
                shader.bind()
                shader.uniform_float("color", (0.10, 0.92, 1.0, 0.98))
                b_q.draw(shader)
        except Exception:
            pass
        finally:
            gpu.state.line_width_set(1.0)
            gpu.state.blend_set("NONE")

    def _run_island_quick_action(self, context, action_key, shift=False):
        """Execute an instant under-cursor action on the hovered island or seam edge pair!"""
        if action_key == "W":
            if self._hovered_seam is None:
                self.report({"WARNING"}, "Hover a UV seam edge to stitch/weld.")
                return False
            se = self._hovered_seam
            obj = bpy.data.objects.get(se["obj_name"])
            if obj is None or obj.mode != "EDIT":
                return False
            bm = bmesh.from_edit_mesh(obj.data)
            uv_layer = bm.loops.layers.uv.active
            if uv_layer is None:
                return False
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            eidx = se["edge_idx"]
            if eidx < 0 or eidx >= len(bm.edges):
                return False
            e = bm.edges[eidx]
            if len(e.link_faces) != 2:
                return False
            # Stitch the single hovered seam edge pair directly using our Procrustes similarity transform!
            sync = uv_utils.is_uv_sync(context)
            isls = uv_utils.extract_uv_islands(bm, uv_layer, sync, selected_only=False, include_all_visible=True)
            f2i = {f: idx for idx, isl in enumerate(isls) for f in isl}
            i0 = f2i.get(e.link_faces[0])
            i1 = f2i.get(e.link_faces[1])
            if i0 is None or i1 is None:
                return False
            # Anchor = hovered side (`isl_a`), Mover = twin side (`isl_b`) when distinct!
            f0, f1 = e.link_faces[0], e.link_faces[1]
            lp_fn = ops_rectify.BETTERUV_OT_stitch_weld._loop_for_edge_vert
            if i0 != i1:
                anchor_i, mover_i = (i0, i1) if len(isls[i0]) >= len(isls[i1]) else (i1, i0)
                f_anc = f0 if i0 == anchor_i else f1
                f_mov = f1 if i0 == anchor_i else f0
                v_pairs = {}
                for v in e.verts:
                    lpa = lp_fn(f_anc, e, v)
                    lpm = lp_fn(f_mov, e, v)
                    if lpa is not None and lpm is not None:
                        v_pairs[v] = (lpm[uv_layer].uv.copy(), lpa[uv_layer].uv.copy())
                if not v_pairs:
                    return False
                eps2 = (uv_utils.UV_EPS * 4.0) ** 2
                mover_clusters = {
                    v: [lp for f in isls[mover_i] for lp in f.loops if lp.vert == v and (lp[uv_layer].uv - uvm).length_squared <= eps2]
                    for v, (uvm, _) in v_pairs.items()
                }
                src_pts = [(uvm.x, uvm.y) for uvm, _ in v_pairs.values()]
                dst_pts = [(uva.x, uva.y) for _, uva in v_pairs.values()]
                sc, ct, st, cs, cd = ops_rectify._fit_2d_similarity_transform(src_pts, dst_pts, match_scale=True)
                ops_rectify._apply_2d_similarity_to_island(isls[mover_i], uv_layer, sc, ct, st, cs, cd)
                for v, (_, uva) in v_pairs.items():
                    for lpm in mover_clusters.get(v, ()):
                        lpm[uv_layer].uv.x = uva.x
                        lpm[uv_layer].uv.y = uva.y
            else:
                eps2 = (uv_utils.UV_EPS * 4.0) ** 2
                for v in e.verts:
                    lp0 = lp_fn(f0, e, v)
                    lp1 = lp_fn(f1, e, v)
                    if lp0 is None or lp1 is None:
                        continue
                    uv0, uv1 = lp0[uv_layer].uv.copy(), lp1[uv_layer].uv.copy()
                    mid = (uv0 + uv1) * 0.5
                    for lp in (lp for f in isls[i0] for lp in f.loops if lp.vert == v and ((lp[uv_layer].uv - uv0).length_squared <= eps2 or (lp[uv_layer].uv - uv1).length_squared <= eps2)):
                        lp[uv_layer].uv.x = mid.x
                        lp[uv_layer].uv.y = mid.y

            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
            try:
                bpy.ops.ed.undo_push(message="Better UV Hover: Stitch Seam")
            except Exception:
                pass
            self._hovered_seam = None
            self._rebuild_cache(context)
            ops_check.refresh_active_overlays(context)
            _redraw_uv_and_3d(context)
            self.report({"INFO"}, "Stitched hovered UV seam edge.")
            return True

        # Island-level under-cursor quick actions
        if self._hovered_isl_idx is None or not self._islands or self._hovered_isl_idx >= len(self._islands):
            return False
        info = self._islands[self._hovered_isl_idx]
        obj = bpy.data.objects.get(info["obj_name"])
        if obj is None or obj.mode != "EDIT":
            return False
        bm = bmesh.from_edit_mesh(obj.data)
        uv_layer = bm.loops.layers.uv.active
        if uv_layer is None:
            return False
        bm.faces.ensure_lookup_table()
        n_f = len(bm.faces)
        isl = [bm.faces[fi] for fi in info["face_indices"] if 0 <= fi < n_f and not bm.faces[fi].hide]
        if not isl:
            return False

        msg = ""
        if action_key == "R":
            c = uv_utils.island_uv_center(isl, uv_layer)
            ang = (math.pi * 0.5) if shift else (-math.pi * 0.5)
            uv_utils.transform_island_uv(isl, uv_layer, c, angle=ang)
            msg = "Rotated hovered island 90°."
        elif action_key == "O":
            ang = uv_utils.dominant_hv_angle_for_island(isl, uv_layer)
            if abs(ang) > 1e-4:
                c = uv_utils.island_uv_center(isl, uv_layer)
                uv_utils.transform_island_uv(isl, uv_layer, c, angle=ang)
            msg = "Oriented hovered island H/V."
        elif action_key == "M":
            ops_rectify._slim_optimize_island(
                isl, uv_layer, obj.matrix_world,
                selected_node_keys=None, keep_borders=False,
                outer_iters=12, cg_iters=20, area_weight=1.25, preserve_area_center=True,
            )
            msg = "Minimized stretch on hovered island."
        elif action_key == "L":
            ops_rectify._slim_optimize_island(
                isl, uv_layer, obj.matrix_world,
                selected_node_keys=None, keep_borders=True,
                outer_iters=10, cg_iters=18, area_weight=1.0, preserve_area_center=False,
            )
            msg = "Relaxed hovered island."
        elif action_key == "F":
            if ops_rectify._rectify_quad_island(isl, uv_layer, obj.matrix_world):
                msg = "Rectified hovered quad island."
            else:
                msg = "Hovered island has no quad faces to rectify."

        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        if msg:
            try:
                bpy.ops.ed.undo_push(message=f"Better UV Hover: {msg}")
            except Exception:
                pass
        self._rebuild_cache(context)
        ops_check.refresh_active_overlays(context)
        _redraw_uv_and_3d(context)
        if msg:
            self.report({"INFO"}, msg)
        return True

    def _set_header(self, context, text):
        wm = getattr(context, "window_manager", None)
        if not wm:
            return
        for window in wm.windows:
            for area in window.screen.areas:
                if area.type == "IMAGE_EDITOR":
                    area.header_text_set(text)

    def _cleanup(self, context):
        if self._timer is not None:
            try:
                context.window_manager.event_timer_remove(self._timer)
            except Exception:
                pass
            self._timer = None
        if self._draw_handle_uv is not None:
            try:
                bpy.types.SpaceImageEditor.draw_handler_remove(self._draw_handle_uv, "WINDOW")
            except Exception:
                pass
            self._draw_handle_uv = None
        UV_HOVER_STATE.handle_uv = None
        self._set_header(context, None)
        self._islands = None
        self._seam_edges = None
        self._hovered_seam = None
        self._hovered_isl_idx = None
        UV_HOVER_STATE.reset()
        _redraw_uv_and_3d(context)

    def invoke(self, context, event):
        if UV_HOVER_STATE.running:
            UV_HOVER_STATE.stop_requested = True
            return {"FINISHED"}
        if context.mode != "EDIT_MESH":
            self.report({"WARNING"}, "Enter Edit Mode to use UV Hover.")
            return {"CANCELLED"}

        UV_HOVER_STATE.reset()
        UV_HOVER_STATE.running = True
        self._rebuild_cache(context)
        if _HAS_GPU and hasattr(bpy.types, "SpaceImageEditor"):
            self._draw_handle_uv = bpy.types.SpaceImageEditor.draw_handler_add(
                self._draw_uv_callback, (), "WINDOW", "POST_VIEW"
            )
            UV_HOVER_STATE.handle_uv = self._draw_handle_uv
        self._timer = context.window_manager.event_timer_add(0.35, window=context.window)
        context.window_manager.modal_handler_add(self)
        self._set_header(
            context,
            "Better UV Hover  |  [W] Stitch Seam   [R] Rotate 90°   [O] Orient   [M] Min Stretch   [L] Relax   [F] Follow Quads   [Esc] Exit",
        )
        _redraw_uv_and_3d(context)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if (
            context.mode != "EDIT_MESH"
            or not UV_HOVER_STATE.running
            or UV_HOVER_STATE.stop_requested
            or uv_utils.is_modal_busy()
        ):
            self._cleanup(context)
            return {"FINISHED"}

        if event.type == "ESC" and event.value == "PRESS":
            self._cleanup(context)
            self.report({"INFO"}, "UV Hover exited.")
            return {"FINISHED"}

        if event.type == "TIMER":
            if (time.monotonic() - self._last_cache_time) >= 1.2:
                self._rebuild_cache(context)
            return {"PASS_THROUGH"}

        if event.type == "MOUSEMOVE":
            now = time.monotonic()
            if (now - self._last_hover_time) >= 0.016:
                self._last_hover_time = now
                self._update_hover(context, float(event.mouse_x), float(event.mouse_y))
            return {"PASS_THROUGH"}

        # Quick under-cursor shortcuts ONLY when cursor is inside the UV Editor canvas (zero modifiers except Shift+R)
        if event.value == "PRESS" and not event.ctrl and not event.alt and not event.oskey:
            if event.type in {"W", "R", "O", "M", "L", "F"}:
                _, reg = _find_uv_region_under_mouse(context, float(event.mouse_x), float(event.mouse_y))
                if reg is not None:
                    self._update_hover(context, float(event.mouse_x), float(event.mouse_y))
                    if self._run_island_quick_action(context, event.type, shift=bool(event.shift)):
                        return {"RUNNING_MODAL"}

        return {"PASS_THROUGH"}


CLASSES = (
    BETTERUV_OT_uv_hover,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    if UV_HOVER_STATE.handle_uv is not None:
        try:
            bpy.types.SpaceImageEditor.draw_handler_remove(UV_HOVER_STATE.handle_uv, "WINDOW")
        except Exception:
            pass
    UV_HOVER_STATE.reset()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

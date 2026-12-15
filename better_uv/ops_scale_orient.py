# Better UV - Blender 5.0+ Add-on
# Copyright (c) 2026 Naho Studio. All rights reserved.

import math
from collections import defaultdict

import bpy
import bmesh
from mathutils import Vector, kdtree

from . import ops_check, uv_utils


def _fix_island_xy_stretch(island, uv_layer, matrix_world, aspect=1.0):
    """
    Exact world-space Jacobian stretch correction:
    Computes area-weighted ||dp/du|| and ||dp/dv|| across all triangles of the island.
    100% invariant to triangulation and diagonals (never distorts circles into ovals),
    while accurately fixing real non-uniform X/Y stretch (e.g. from unapplied object scale).
    """
    w_du = 0.0
    w_dv = 0.0
    w_tot = 0.0

    for f in island:
        lps = list(f.loops)
        n = len(lps)
        if n < 3:
            continue
        p0 = matrix_world @ lps[0].vert.co
        uv0 = lps[0][uv_layer].uv
        for i in range(1, n - 1):
            p1 = matrix_world @ lps[i].vert.co
            p2 = matrix_world @ lps[i + 1].vert.co
            uv1 = lps[i][uv_layer].uv
            uv2 = lps[i + 1][uv_layer].uv

            e1 = p1 - p0
            e2 = p2 - p0
            area_3d = 0.5 * e1.cross(e2).length
            if area_3d < 1e-10:
                continue

            du1 = uv1.x - uv0.x
            dv1 = uv1.y - uv0.y
            du2 = uv2.x - uv0.x
            dv2 = uv2.y - uv0.y
            det = du1 * dv2 - du2 * dv1
            if abs(det) < 1e-10:
                continue

            inv_det = 1.0 / det
            dp_du = (e1 * dv2 - e2 * dv1) * inv_det
            dp_dv = (e2 * du1 - e1 * du2) * inv_det
            len_u = dp_du.length
            len_v = dp_dv.length
            if len_u > 1e-7 and len_v > 1e-7:
                w_du += len_u * area_3d
                w_dv += len_v * area_3d
                w_tot += area_3d

    if w_tot < 1e-10 or w_du < 1e-10 or w_dv < 1e-10:
        return

    avg_m_per_u = w_du / w_tot
    avg_m_per_v = w_dv / w_tot
    # To make meters-per-U == meters-per-V while preserving total UV area:
    # If avg_m_per_u > avg_m_per_v, U is compressed -> scale U UP by sqrt(avg_m_per_u / avg_m_per_v)
    ratio = (avg_m_per_u / avg_m_per_v) / max(float(aspect), 1e-6)
    if 0.985 <= ratio <= 1.015:
        return

    sx = max(0.15, min(6.0, math.sqrt(ratio)))
    sy = 1.0 / sx
    center = uv_utils.island_uv_center(island, uv_layer)
    uv_utils.transform_island_uv(island, uv_layer, center, scale_x=sx, scale_y=sy)


class BETTERUV_OT_average_scale(bpy.types.Operator):
    """Equalize texel density across selected UV islands in world space"""
    bl_idname = "better_uv.average_scale"
    bl_label = "Better Average Scale"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    def execute(self, context):
        props = context.scene.better_uv
        sync = uv_utils.is_uv_sync(context)
        objs = uv_utils.get_edit_mesh_objects(context)
        if not objs:
            self.report({"WARNING"}, "No mesh in Edit Mode.")
            return {"CANCELLED"}

        bm_refs, target_islands = uv_utils.collect_target_islands_multi(objs, sync, fallback_to_all=True)

        entries = []
        total_uv = 0.0
        total_3d = 0.0

        tex_w, tex_h = uv_utils.get_texture_dimensions(props)
        tex_aspect = float(tex_w) / float(max(1, tex_h))
        for obj, uv_layer, isl in target_islands:
            _fix_island_xy_stretch(isl, uv_layer, obj.matrix_world, aspect=tex_aspect)
            a_uv = uv_utils.island_uv_area(isl, uv_layer)
            a_3d = uv_utils.island_world_area(isl, obj.matrix_world)
            if a_uv > 1e-10 and a_3d > 1e-10:
                entries.append((obj, uv_layer, isl, a_uv, a_3d))
                total_uv += a_uv
                total_3d += a_3d

        if not entries or total_3d <= 1e-10:
            bm_refs.clear()
            self.report({"WARNING"}, "No valid UV islands found.")
            return {"CANCELLED"}

        # Check whether only a subset of islands is selected:
        #   - Partial selection -> preserve current average scale (`total_uv`) so selected islands NEVER blow up to 72% of tile!
        #   - Full mesh -> normalize to ~72% tile area only if UVs are severely undersized (<45%) or oversized (>130%).
        total_vis_islands = 0
        for obj in objs:
            bm_cnt = bm_refs[obj.name]
            uv_cnt = bm_cnt.loops.layers.uv.active
            if uv_cnt is not None:
                total_vis_islands += len(
                    uv_utils.extract_uv_islands(bm_cnt, uv_cnt, sync, selected_only=False, include_all_visible=True)
                )
        is_partial_islands = len(target_islands) < total_vis_islands
        effective_uv = total_uv if (is_partial_islands or (0.45 <= total_uv <= 1.30)) else 0.72
        target_ratio = math.sqrt(effective_uv / total_3d)
        updated_objs = set()
        for obj, uv_layer, isl, a_uv, a_3d in entries:
            factor = target_ratio / math.sqrt(a_uv / a_3d)
            center = uv_utils.island_uv_center(isl, uv_layer)
            uv_utils.transform_island_uv(isl, uv_layer, center, scale_x=factor, scale_y=factor)
            updated_objs.add(obj)

        for obj in updated_objs:
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        bm_refs.clear()

        wm = getattr(context, "window_manager", None)
        if wm:
            for window in wm.windows:
                for area in window.screen.areas:
                    if area.type in {"IMAGE_EDITOR", "VIEW_3D"}:
                        area.tag_redraw()

        eff_tex = math.sqrt(float(tex_w) * float(tex_h))
        props.texel_density = target_ratio * eff_tex
        ops_check.refresh_active_overlays(context)
        self.report({"INFO"}, f"Equalized scale on {len(entries)} island(s) ({props.texel_density:.1f} px/m).")
        return {"FINISHED"}


class BETTERUV_OT_get_texel_density(bpy.types.Operator):
    """Sample texel density (px/m) from selected UV island(s)"""
    bl_idname = "better_uv.get_texel_density"
    bl_label = "Get Density"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    def execute(self, context):
        props = context.scene.better_uv
        sync = uv_utils.is_uv_sync(context)
        objs = uv_utils.get_edit_mesh_objects(context)
        tex_w, tex_h = uv_utils.get_texture_dimensions(props)
        eff_tex = math.sqrt(float(tex_w) * float(tex_h))

        bm_refs, target_islands = uv_utils.collect_target_islands_multi(objs, sync, fallback_to_all=True)
        total_uv = 0.0
        total_3d = 0.0
        for obj, uv_layer, isl in target_islands:
            total_uv += uv_utils.island_uv_area(isl, uv_layer)
            total_3d += uv_utils.island_world_area(isl, obj.matrix_world)
        bm_refs.clear()

        if total_3d <= 1e-10 or total_uv <= 1e-10:
            self.report({"WARNING"}, "Select a UV island with non-zero area.")
            return {"CANCELLED"}

        td = math.sqrt(total_uv / total_3d) * eff_tex
        props.texel_density = td
        self.report({"INFO"}, f"Texel Density: {td:.1f} px/m ({tex_w}x{tex_h}).")
        return {"FINISHED"}


class BETTERUV_OT_set_texel_density(bpy.types.Operator):
    """Apply target texel density (px/m) to selected UV islands"""
    bl_idname = "better_uv.set_texel_density"
    bl_label = "Set Density"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    def execute(self, context):
        props = context.scene.better_uv
        sync = uv_utils.is_uv_sync(context)
        objs = uv_utils.get_edit_mesh_objects(context)
        tex_w, tex_h = uv_utils.get_texture_dimensions(props)
        tex_aspect = float(tex_w) / float(max(1, tex_h))
        eff_tex = math.sqrt(float(tex_w) * float(tex_h))
        target_ratio = props.texel_density / eff_tex

        bm_refs, target_islands = uv_utils.collect_target_islands_multi(objs, sync, fallback_to_all=True)
        count = 0
        updated = set()
        for obj, uv_layer, isl in target_islands:
            _fix_island_xy_stretch(isl, uv_layer, obj.matrix_world, aspect=tex_aspect)
            a_uv = uv_utils.island_uv_area(isl, uv_layer)
            a_3d = uv_utils.island_world_area(isl, obj.matrix_world)
            if a_uv <= 1e-10 or a_3d <= 1e-10:
                continue
            factor = target_ratio / math.sqrt(a_uv / a_3d)
            center = uv_utils.island_uv_center(isl, uv_layer)
            uv_utils.transform_island_uv(isl, uv_layer, center, scale_x=factor, scale_y=factor)
            count += 1
            updated.add(obj)

        for obj in updated:
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        bm_refs.clear()

        if count == 0:
            self.report({"WARNING"}, "No valid UV islands found.")
            return {"CANCELLED"}
        ops_check.refresh_active_overlays(context)
        self.report({"INFO"}, f"Applied {props.texel_density:.1f} px/m to {count} island(s).")
        return {"FINISHED"}


class BETTERUV_OT_orient_islands(bpy.types.Operator):
    """Align UV islands horizontally, vertically, or to World +Z Up"""
    bl_idname = "better_uv.orient_islands"
    bl_label = "Orient Islands"
    bl_options = {"REGISTER", "UNDO"}

    mode: bpy.props.EnumProperty(
        name="Mode",
        items=[
            ("AUTO", "Straighten", "Align strictly to horizontal/vertical axis"),
            ("HORIZONTAL", "Horizontal", "Align longest axis horizontally"),
            ("VERTICAL", "Vertical", "Align longest axis vertically"),
            ("WORLD_UP", "World +Z Up", "Rotate so 3D World +Z points upward (+V)"),
        ],
        default="AUTO",
    )

    @classmethod
    def description(cls, context, properties):
        _desc = {
            "AUTO": "Rotate UV islands to align their dominant edges horizontally or vertically.",
            "HORIZONTAL": "Rotate UV islands so their longest axis lies horizontally.",
            "VERTICAL": "Rotate UV islands so their longest axis stands vertically.",
            "WORLD_UP": "Rotate UV islands so 3D World +Z points straight upward (+V) in UV space.",
        }
        return _desc.get(getattr(properties, "mode", "AUTO"), "Align UV islands.")

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    def _world_up_angle(self, island, uv_layer, matrix_world):
        up_uv = Vector((0.0, 0.0))
        world_up = Vector((0.0, 0.0, 1.0))
        for f in island:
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
                if area < 1e-8:
                    continue
                n_hat = n_vec.normalized()
                up_proj = world_up - n_hat * world_up.dot(n_hat)
                if up_proj.length < 1e-5:
                    continue
                d11 = e1.dot(e1)
                d12 = e1.dot(e2)
                d22 = e2.dot(e2)
                denom = d11 * d22 - d12 * d12
                if abs(denom) < 1e-10:
                    continue
                r1 = up_proj.dot(e1)
                r2 = up_proj.dot(e2)
                b1 = (d22 * r1 - d12 * r2) / denom
                b2 = (d11 * r2 - d12 * r1) / denom
                duv1 = lps[i][uv_layer].uv - uv0
                duv2 = lps[i + 1][uv_layer].uv - uv0
                tri_up_uv = duv1 * b1 + duv2 * b2
                if tri_up_uv.length > 1e-7:
                    up_uv += tri_up_uv.normalized() * area
        if up_uv.length < 1e-7:
            return None
        return (math.pi * 0.5) - math.atan2(up_uv.y, up_uv.x)

    def execute(self, context):
        sync = uv_utils.is_uv_sync(context)
        objs = uv_utils.get_edit_mesh_objects(context)
        bm_refs, target_islands = uv_utils.collect_target_islands_multi(objs, sync, fallback_to_all=True)

        oriented = 0
        updated = set()
        for obj, uv_layer, isl in target_islands:
            center = uv_utils.island_uv_center(isl, uv_layer)
            if self.mode == "WORLD_UP":
                ang = self._world_up_angle(isl, uv_layer, obj.matrix_world)
                if ang is None:
                    continue
                uv_utils.transform_island_uv(isl, uv_layer, center, angle=ang)
                oriented += 1
                updated.add(obj)
                continue

            edge_ang = None
            if self.mode == "AUTO":
                sel_edges = []
                for f in isl:
                    for lp in f.loops:
                        if uv_utils.is_edge_uv_selected(lp, uv_layer, sync):
                            d = lp.link_loop_next[uv_layer].uv - lp[uv_layer].uv
                            if d.length > 1e-6:
                                sel_edges.append(d)
                total_loops = sum(len(f.loops) for f in isl)
                if 0 < len(sel_edges) < total_loops // 2:
                    raw = math.atan2(sel_edges[0].y, sel_edges[0].x)
                    edge_ang = round(raw / (math.pi * 0.5)) * (math.pi * 0.5) - raw

            if edge_ang is not None:
                uv_utils.transform_island_uv(isl, uv_layer, center, angle=edge_ang)
            else:
                ang = uv_utils.dominant_hv_angle_for_island(isl, uv_layer)
                if abs(ang) > 1e-4:
                    uv_utils.transform_island_uv(isl, uv_layer, center, angle=ang)
                min_u, min_v, max_u, max_v = uv_utils.island_uv_bounds(isl, uv_layer)
                w = max_u - min_u
                h = max_v - min_v
                if self.mode == "HORIZONTAL" and h > w:
                    uv_utils.transform_island_uv(isl, uv_layer, center, angle=math.pi * 0.5)
                elif self.mode == "VERTICAL" and w > h:
                    uv_utils.transform_island_uv(isl, uv_layer, center, angle=math.pi * 0.5)
            oriented += 1
            updated.add(obj)

        for obj in updated:
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        bm_refs.clear()

        if oriented == 0:
            self.report({"WARNING"}, "No UV islands found.")
            return {"CANCELLED"}
        ops_check.refresh_active_overlays(context)
        self.report({"INFO"}, f"Oriented {oriented} island(s).")
        return {"FINISHED"}


class BETTERUV_OT_stack_similar(bpy.types.Operator):
    """Stack matching or mirrored UV islands"""
    bl_idname = "better_uv.stack_similar"
    bl_label = "Stack Similar"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    def _island_descriptor(self, island, uv_layer):
        ang = uv_utils.dominant_hv_angle_for_island(island, uv_layer)
        ca, sa = math.cos(ang), math.sin(ang)
        pts = [(lp[uv_layer].uv.x, lp[uv_layer].uv.y) for f in island for lp in f.loops]
        rpts = [(p[0] * ca - p[1] * sa, p[0] * sa + p[1] * ca) for p in pts]
        xs = [p[0] for p in rpts]
        ys = [p[1] for p in rpts]
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)
        if h > w:
            ang += math.pi * 0.5
            w, h = h, w
        return {
            "face_count": len(island),
            "loop_count": sum(len(f.loops) for f in island),
            "w": w,
            "h": h,
            "area": uv_utils.island_uv_area(island, uv_layer),
            "align_angle": ang,
            "center": uv_utils.island_uv_center(island, uv_layer),
        }

    def _aligned_point_set(self, island, uv_layer, angle, mirror_x=False):
        center = uv_utils.island_uv_center(island, uv_layer)
        ca, sa = math.cos(angle), math.sin(angle)
        pts = []
        for f in island:
            for lp in f.loops:
                dx = lp[uv_layer].uv.x - center.x
                dy = lp[uv_layer].uv.y - center.y
                rx = dx * ca - dy * sa
                ry = dx * sa + dy * ca
                if mirror_x:
                    rx = -rx
                pts.append((rx, ry))
        return pts

    def _point_cloud_distance(self, pts_a, pts_b):
        if not pts_a or not pts_b:
            return float("inf")
        sa = pts_a[::max(1, len(pts_a) // 64)]
        sb = pts_b[::max(1, len(pts_b) // 64)]
        total = 0.0
        for ax, ay in sa:
            best = float("inf")
            for bx, by in sb:
                d2 = (ax - bx) ** 2 + (ay - by) ** 2
                if d2 < best:
                    best = d2
            total += math.sqrt(best)
        return total / len(sa)

    def execute(self, context):
        tol = 0.03
        sync = uv_utils.is_uv_sync(context)
        objs = uv_utils.get_edit_mesh_objects(context)
        bm_refs, target_islands = uv_utils.collect_target_islands_multi(objs, sync, fallback_to_all=True)

        all_islands = []
        for obj, uv_layer, isl in target_islands:
            desc = self._island_descriptor(isl, uv_layer)
            if desc["area"] > 1e-10:
                all_islands.append((obj, uv_layer, isl, desc))

        if len(all_islands) < 2:
            bm_refs.clear()
            self.report({"WARNING"}, "Need at least 2 UV islands to stack.")
            return {"CANCELLED"}

        buckets = defaultdict(list)
        for item in all_islands:
            d = item[3]
            buckets[(d["face_count"], d["loop_count"])].append(item)

        stacked = 0
        updated_objs = set()

        for _, group in buckets.items():
            if len(group) < 2:
                continue
            used = [False] * len(group)
            for i in range(len(group)):
                if used[i]:
                    continue
                used[i] = True
                obj_a, uv_a, isl_a, d_a = group[i]
                ref_pts = self._aligned_point_set(isl_a, uv_a, d_a["align_angle"], mirror_x=False)
                scale_ref = max(d_a["w"], d_a["h"], 1e-5)

                for j in range(i + 1, len(group)):
                    if used[j]:
                        continue
                    obj_b, uv_b, isl_b, d_b = group[j]
                    if abs(d_a["w"] - d_b["w"]) / scale_ref > tol * 2.0:
                        continue
                    if abs(d_a["h"] - d_b["h"]) / scale_ref > tol * 2.0:
                        continue
                    if abs(d_a["area"] - d_b["area"]) / max(d_a["area"], 1e-8) > tol * 3.0:
                        continue

                    best_dist = float("inf")
                    best_cfg = None
                    for extra_ang in (0.0, math.pi):
                        for mir in (False, True):
                            cand_pts = self._aligned_point_set(isl_b, uv_b, d_b["align_angle"] + extra_ang, mirror_x=mir)
                            dist = self._point_cloud_distance(ref_pts, cand_pts) / scale_ref
                            if dist < best_dist:
                                best_dist = dist
                                best_cfg = (extra_ang, mir)

                    if best_dist <= tol and best_cfg is not None:
                        extra_ang, mir = best_cfg
                        used[j] = True
                        c_b = d_b["center"]
                        uv_utils.transform_island_uv(isl_b, uv_b, c_b, angle=d_b["align_angle"] + extra_ang)
                        if mir:
                            uv_utils.transform_island_uv(isl_b, uv_b, c_b, scale_x=-1.0, scale_y=1.0)
                        uv_utils.transform_island_uv(isl_b, uv_b, c_b, angle=-d_a["align_angle"])
                        delta = d_a["center"] - uv_utils.island_uv_center(isl_b, uv_b)
                        uv_utils.transform_island_uv(isl_b, uv_b, d_a["center"], translate=(delta.x, delta.y))
                        stacked += 1
                        updated_objs.add(obj_b)

        for obj in updated_objs:
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        bm_refs.clear()

        if stacked:
            ops_check.refresh_active_overlays(context)
        self.report({"INFO"}, f"Stacked {stacked} similar island(s)." if stacked else "No matching islands found.")
        return {"FINISHED"}


class BETTERUV_OT_symmetrize_uvs(bpy.types.Operator):
    """Copy UVs across the chosen symmetry axis"""
    bl_idname = "better_uv.symmetrize_uvs"
    bl_label = "Symmetrize UV"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    def execute(self, context):
        props = context.scene.better_uv
        axis = getattr(props, "symmetrize_axis", "X")
        axis_idx = {"X": 0, "Y": 1, "Z": 2}.get(axis, 0)
        sync = uv_utils.is_uv_sync(context)
        objs = uv_utils.get_edit_mesh_objects(context)
        copied_faces = 0

        bm_refs, target_faces_by_obj, is_partial = uv_utils.resolve_target_faces_multi(objs, sync)
        uv_utils.PROGRESS_STATE.begin(context, "Symmetrize UV", f"Analyzing symmetry ({axis})...", 0.05, cancellable=False)
        try:
            n_objs = max(1, len(objs))
            for oi, obj in enumerate(objs):
                target_faces = target_faces_by_obj.get(obj.name, [])
                if not target_faces:
                    continue
                bm = bm_refs[obj.name]
                uv_layer = bm.loops.layers.uv.verify()
                bm.verts.index_update()
                bm.verts.ensure_lookup_table()
                bm.faces.index_update()
                bm.faces.ensure_lookup_table()

                base_p = oi / n_objs
                span_p = 1.0 / n_objs
                uv_utils.PROGRESS_STATE.update(context, base_p + span_p * 0.25, f"Mapping vertices ({obj.name})...")

                plane_c, eps, vert_mirror = uv_utils.build_vertex_symmetry_map(bm, axis=axis, include_hidden=True)
                if not vert_mirror:
                    continue

                uv_utils.PROGRESS_STATE.update(context, base_p + span_p * 0.55, f"Mirroring UVs ({obj.name})...")

                # Choose source -> destination faces strictly within the active scope:
                #   - Full mesh (nothing or all selected): +side -> -side across entire visible mesh
                #   - Partial selection on both sides: +selected -> -selected ONLY
                #   - Partial selection on +side only: +selected -> mirrored -side counterparts ONLY
                #   - Partial selection on -side only: -selected -> mirrored +side counterparts ONLY
                if is_partial:
                    pos_sel = [f for f in target_faces if f.calc_center_median()[axis_idx] > plane_c + 1e-5]
                    neg_sel = [f for f in target_faces if f.calc_center_median()[axis_idx] < plane_c - 1e-5]
                    if pos_sel and neg_sel:
                        src_faces = pos_sel
                        dst_faces = neg_sel
                    elif pos_sel:
                        src_faces = pos_sel
                        dst_faces = [f for f in bm.faces if not f.hide and f.calc_center_median()[axis_idx] < plane_c - 1e-5]
                    elif neg_sel:
                        src_faces = neg_sel
                        dst_faces = [f for f in bm.faces if not f.hide and f.calc_center_median()[axis_idx] > plane_c + 1e-5]
                    else:
                        continue
                else:
                    src_faces = [f for f in bm.faces if not f.hide and f.calc_center_median()[axis_idx] > plane_c + 1e-5]
                    dst_faces = [f for f in bm.faces if not f.hide and f.calc_center_median()[axis_idx] < plane_c - 1e-5]

                src_face_by_verts = {tuple(sorted(v.index for v in f.verts)): f for f in src_faces}
                if not src_face_by_verts or not dst_faces:
                    continue

                changed = False
                unmatched_dst = []
                for f in dst_faces:
                    mvs = [vert_mirror.get(v.index) for v in f.verts]
                    if None in mvs:
                        unmatched_dst.append(f)
                        continue
                    src_f = src_face_by_verts.get(tuple(sorted(mvs)))
                    if src_f is None or len(src_f.loops) != len(f.loops):
                        unmatched_dst.append(f)
                        continue
                    src_uv_by_vi = {slp.vert.index: slp[uv_layer].uv for slp in src_f.loops}
                    for lp, mvi in zip(f.loops, mvs):
                        suv = src_uv_by_vi.get(mvi)
                        if suv is not None:
                            lp[uv_layer].uv = suv.copy()
                    copied_faces += 1
                    changed = True

                # Multi-candidate spatial fallback ONLY for any locally non-topologically-identical faces
                if unmatched_dst and src_faces:
                    kd_sf = kdtree.KDTree(len(src_faces))
                    for i, sf in enumerate(src_faces):
                        kd_sf.insert(sf.calc_center_median(), i)
                    kd_sf.balance()
                    fb_tol = eps * 5.0
                    for f in unmatched_dst:
                        mc = uv_utils._mirror_vec_on_axis(f.calc_center_median(), axis_idx, plane_c)
                        best_sf = None
                        best_err = float("inf")
                        for _, idx_c, dist_c in uv_utils._kd_find_k(kd_sf, mc, k=6):
                            if dist_c > fb_tol:
                                continue
                            sf = src_faces[idx_c]
                            if len(sf.loops) == len(f.loops) and dist_c < best_err:
                                best_err = dist_c
                                best_sf = sf
                        if best_sf is None:
                            continue
                        src_lps = list(best_sf.loops)
                        matched_uvs = []
                        ok = True
                        for lp in f.loops:
                            v_mir = uv_utils._mirror_vec_on_axis(lp.vert.co, axis_idx, plane_c)
                            best_lp = min(src_lps, key=lambda slp: (slp.vert.co - v_mir).length_squared)
                            if (best_lp.vert.co - v_mir).length > fb_tol:
                                ok = False
                                break
                            matched_uvs.append((lp, best_lp[uv_layer].uv.copy()))
                        if ok:
                            for lp, uv in matched_uvs:
                                lp[uv_layer].uv = uv
                            copied_faces += 1
                            changed = True

                if changed:
                    bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
                uv_utils.PROGRESS_STATE.update(context, base_p + span_p * 0.95, f"Done ({obj.name})")
        finally:
            bm_refs.clear()
            uv_utils.PROGRESS_STATE.end(context)

        if copied_faces == 0:
            self.report({"WARNING"}, f"No symmetrical faces matched across axis {axis}.")
            return {"CANCELLED"}
        ops_check.refresh_active_overlays(context)
        self.report({"INFO"}, f"Symmetrized UVs on {copied_faces} face(s) across {axis}.")
        return {"FINISHED"}


class BETTERUV_OT_symmetrize_selection(bpy.types.Operator):
    """Mirror the current selection across the chosen symmetry axis"""
    bl_idname = "better_uv.symmetrize_selection"
    bl_label = "Symmetrize Selection"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    def execute(self, context):
        props = context.scene.better_uv
        axis = getattr(props, "symmetrize_axis", "X")
        ts = context.scene.tool_settings
        sm = tuple(getattr(ts, "mesh_select_mode", (False, False, True)))
        if sm[2]:
            sel_mode = "FACE"
        elif sm[1]:
            sel_mode = "EDGE"
        else:
            sel_mode = "VERT"

        objs = uv_utils.get_edit_mesh_objects(context)
        total_added = 0
        uv_utils.PROGRESS_STATE.begin(context, "Symmetrize Selection", f"Mirroring selection ({axis})...", 0.10, cancellable=False)
        try:
            n_o = max(1, len(objs))
            for oi, obj in enumerate(objs):
                bm = bmesh.from_edit_mesh(obj.data)
                added, _, _ = uv_utils.symmetrize_bmesh_selection(bm, axis=axis, mode=sel_mode)
                if added > 0:
                    bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
                    total_added += added
                uv_utils.PROGRESS_STATE.update(context, 0.10 + 0.85 * ((oi + 1) / n_o), f"Done ({obj.name})")
        finally:
            uv_utils.PROGRESS_STATE.end(context)

        if total_added == 0:
            self.report({"INFO"}, f"Selection already symmetric (or no mirror match found on {axis}).")
        else:
            self.report({"INFO"}, f"Symmetrized selection on {axis} (+{total_added} {sel_mode.lower()}(s)).")
        return {"FINISHED"}


CLASSES = (
    BETTERUV_OT_average_scale,
    BETTERUV_OT_get_texel_density,
    BETTERUV_OT_set_texel_density,
    BETTERUV_OT_orient_islands,
    BETTERUV_OT_stack_similar,
    BETTERUV_OT_symmetrize_uvs,
    BETTERUV_OT_symmetrize_selection,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

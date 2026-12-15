# Better UV - Blender 5.0+ Extension
# Copyright (c) 2026 Naho Studio. All rights reserved.

import json
import math
from collections import defaultdict

import bpy
import bmesh
import numpy as np

try:
    import gpu
    from gpu_extras.batch import batch_for_shader
    _HAS_GPU = True
except ImportError:
    _HAS_GPU = False

from . import properties, uv_utils


CHECKER_MAT_NAME = "BetterUV_Checker_Mat"
CHECKER_IMG_PREFIX = "BetterUV_Checker_"
BACKUP_PROP_KEY = "_better_uv_mat_backup"


def _get_or_create_checker_image(size, grid_type="UV_GRID"):
    gtype = grid_type if grid_type in {"UV_GRID", "COLOR_GRID"} else "UV_GRID"
    img_name = f"{CHECKER_IMG_PREFIX}{gtype}_{size}"
    img = bpy.data.images.get(img_name)
    if img is None:
        img = bpy.data.images.new(name=img_name, width=size, height=size, alpha=False)
        img.generated_type = gtype
        img.generated_width = size
        img.generated_height = size
    elif img.generated_type != gtype or img.generated_width != size or img.generated_height != size:
        img.generated_type = gtype
        img.generated_width = size
        img.generated_height = size
    return img


def _get_or_create_checker_material(size, grid_type="UV_GRID"):
    img = _get_or_create_checker_image(size, grid_type)

    mat = bpy.data.materials.get(CHECKER_MAT_NAME)
    if mat is None:
        mat = bpy.data.materials.new(name=CHECKER_MAT_NAME)
    if getattr(mat, "node_tree", None) is None and hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (400, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 0)
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.85
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.location = (-250, 0)
    tex.image = img
    coord = nt.nodes.new("ShaderNodeTexCoord")
    coord.location = (-500, 0)

    nt.links.new(coord.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _target_mesh_objects(context):
    if context is None:
        return []
    if getattr(context, "mode", None) == "EDIT_MESH":
        return uv_utils.get_edit_mesh_objects(context)
    sel = getattr(context, "selected_objects", None) or ()
    objs = [o for o in sel if o.type == "MESH"]
    active = getattr(context, "active_object", None)
    if not objs and active and active.type == "MESH":
        objs = [active]
    return objs


def is_checker_active(context):
    objs = _target_mesh_objects(context)
    return any(BACKUP_PROP_KEY in obj for obj in objs)


def update_active_checker_material(context):
    """Live-switch UV Grid / Color Grid or resolution on the active checker material without leaving Edit Mode."""
    if context is None or not hasattr(context, "scene") or not hasattr(context.scene, "better_uv"):
        return
    mat = bpy.data.materials.get(CHECKER_MAT_NAME)
    if mat is None or getattr(mat, "node_tree", None) is None:
        return
    props = context.scene.better_uv
    size = int(props.checker_size)
    grid_type = getattr(props, "checker_type", "UV_GRID")
    img = _get_or_create_checker_image(size, grid_type)
    for node in mat.node_tree.nodes:
        if node.type == "TEX_IMAGE":
            node.image = img
    wm = getattr(context, "window_manager", None)
    if wm:
        for window in wm.windows:
            for area in window.screen.areas:
                if area.type in {"VIEW_3D", "IMAGE_EDITOR"}:
                    area.tag_redraw()


class BETTERUV_OT_toggle_checker(bpy.types.Operator):
    """Toggle a non-destructive UV checker material preview"""
    bl_idname = "better_uv.toggle_checker"
    bl_label = "Toggle UV Checker"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(_target_mesh_objects(context)) and not uv_utils.is_modal_busy()

    def execute(self, context):
        props = context.scene.better_uv
        objs = _target_mesh_objects(context)
        in_edit = (context.mode == "EDIT_MESH")
        any_active = any(BACKUP_PROP_KEY in obj for obj in objs)

        if any_active:
            restored = 0
            need_obj_mode = False
            for obj in objs:
                if BACKUP_PROP_KEY not in obj:
                    continue
                data = json.loads(obj[BACKUP_PROP_KEY])
                if data.get("mode") != "SLOT":
                    need_obj_mode = True
                    break

            if in_edit and need_obj_mode:
                bpy.ops.object.mode_set(mode="OBJECT")

            for obj in objs:
                if BACKUP_PROP_KEY not in obj:
                    continue
                data = json.loads(obj[BACKUP_PROP_KEY])
                if data.get("mode") == "SLOT":
                    poly_mats = data.get("poly_mats", [])
                    slot_idx = int(data.get("slot_idx", -1))
                    if in_edit and not need_obj_mode and obj.mode == "EDIT":
                        bm = bmesh.from_edit_mesh(obj.data)
                        bm.faces.ensure_lookup_table()
                        if len(poly_mats) == len(bm.faces):
                            max_s = max(0, len(obj.data.materials) - 2)
                            for f, mi in zip(bm.faces, poly_mats):
                                f.material_index = min(max(0, int(mi)), max_s)
                        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
                    else:
                        if len(poly_mats) == len(obj.data.polygons):
                            obj.data.polygons.foreach_set("material_index", poly_mats)
                    if 0 <= slot_idx < len(obj.data.materials):
                        m = obj.data.materials[slot_idx]
                        if m is not None and m.name == CHECKER_MAT_NAME:
                            obj.data.materials.pop(index=slot_idx)
                    del obj[BACKUP_PROP_KEY]
                    restored += 1
                else:
                    obj.data.materials.clear()
                    for mname in data.get("materials", []):
                        obj.data.materials.append(bpy.data.materials.get(mname) if mname else None)
                    poly_mats = data.get("poly_mats", [])
                    if len(poly_mats) == len(obj.data.polygons):
                        obj.data.polygons.foreach_set("material_index", poly_mats)
                    del obj[BACKUP_PROP_KEY]
                    restored += 1

            if in_edit and need_obj_mode:
                bpy.ops.object.mode_set(mode="EDIT")
            self.report({"INFO"}, f"Restored original materials on {restored} object(s).")
            return {"FINISHED"}

        size = int(props.checker_size)
        grid_type = getattr(props, "checker_type", "UV_GRID")
        checker_mat = _get_or_create_checker_material(size, grid_type)

        applied = 0
        for obj in objs:
            if in_edit and obj.mode == "EDIT":
                # Pure Edit-Mode slot append via BMesh — ZERO Object/Edit mode switches!
                bm = bmesh.from_edit_mesh(obj.data)
                bm.faces.ensure_lookup_table()
                poly_mats = [f.material_index for f in bm.faces]
                obj.data.materials.append(checker_mat)
                slot_idx = len(obj.data.materials) - 1
                obj[BACKUP_PROP_KEY] = json.dumps({
                    "mode": "SLOT",
                    "slot_idx": slot_idx,
                    "poly_mats": poly_mats,
                })
                for f in bm.faces:
                    f.material_index = slot_idx
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
            else:
                poly_mats = [0] * len(obj.data.polygons)
                if poly_mats:
                    obj.data.polygons.foreach_get("material_index", poly_mats)
                obj.data.materials.append(checker_mat)
                slot_idx = len(obj.data.materials) - 1
                obj[BACKUP_PROP_KEY] = json.dumps({
                    "mode": "SLOT",
                    "slot_idx": slot_idx,
                    "poly_mats": poly_mats,
                })
                if poly_mats:
                    obj.data.polygons.foreach_set("material_index", [slot_idx] * len(poly_mats))
            applied += 1

        lbl = "UV Grid" if grid_type == "UV_GRID" else "Color Grid"
        self.report({"INFO"}, f"Enabled {size}px {lbl} on {applied} object(s).")
        return {"FINISHED"}


class BETTERUV_OT_select_flipped(bpy.types.Operator):
    """Select all UV faces with inverted winding"""
    bl_idname = "better_uv.select_flipped"
    bl_label = "Flipped"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    def execute(self, context):
        sync = uv_utils.is_uv_sync(context)
        objs = uv_utils.get_edit_mesh_objects(context)
        bm_refs, target_by_obj, _ = uv_utils.resolve_target_faces_multi(objs, sync)
        found = 0
        for obj in objs:
            bm = bm_refs[obj.name]
            uv_layer = bm.loops.layers.uv.active
            if uv_layer is None:
                continue
            targets = target_by_obj.get(obj.name, [])
            uv_utils.deselect_all_uv(bm, uv_layer, sync)
            for f in targets:
                if uv_utils.face_uv_signed_area(f, uv_layer) < -1e-10:
                    if not sync:
                        f.select = True
                    uv_utils.set_face_uv_selected(f, uv_layer, sync, True)
                    found += 1
            uv_utils.flush_uv_selection(bm, sync)
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        bm_refs.clear()

        self.report({"INFO"}, f"Found {found} flipped UV face(s).")
        return {"FINISHED"}


class BETTERUV_OT_select_zero_area(bpy.types.Operator):
    """Select degenerate UV faces with near-zero area"""
    bl_idname = "better_uv.select_zero_area"
    bl_label = "Zero-Area"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    def execute(self, context):
        sync = uv_utils.is_uv_sync(context)
        objs = uv_utils.get_edit_mesh_objects(context)
        bm_refs, target_by_obj, _ = uv_utils.resolve_target_faces_multi(objs, sync)
        found = 0
        for obj in objs:
            bm = bm_refs[obj.name]
            uv_layer = bm.loops.layers.uv.active
            if uv_layer is None:
                continue
            targets = target_by_obj.get(obj.name, [])
            uv_utils.deselect_all_uv(bm, uv_layer, sync)
            for f in targets:
                if abs(uv_utils.face_uv_signed_area(f, uv_layer)) < 1e-8:
                    if not sync:
                        f.select = True
                    uv_utils.set_face_uv_selected(f, uv_layer, sync, True)
                    found += 1
            uv_utils.flush_uv_selection(bm, sync)
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        bm_refs.clear()

        self.report({"INFO"}, f"Found {found} zero-area UV face(s).")
        return {"FINISHED"}


def _point_in_tri_strict(px, py, a, b, c, eps=1e-6):
    d1 = (px - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (py - b[1])
    d2 = (px - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (py - c[1])
    d3 = (px - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (py - a[1])
    has_neg = (d1 < -eps) or (d2 < -eps) or (d3 < -eps)
    has_pos = (d1 > eps) or (d2 > eps) or (d3 > eps)
    return not (has_neg and has_pos) and (abs(d1) > eps and abs(d2) > eps and abs(d3) > eps)


def _segments_strict_intersect(a0, a1, b0, b1, eps=1e-6):
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    o1 = orient(a0, a1, b0)
    o2 = orient(a0, a1, b1)
    o3 = orient(b0, b1, a0)
    o4 = orient(b0, b1, a1)
    return (o1 * o2 < -eps * eps) and (o3 * o4 < -eps * eps)


def _triangles_overlap_strict(t1, t2):
    def shrink(t):
        cx = (t[0][0] + t[1][0] + t[2][0]) / 3.0
        cy = (t[0][1] + t[1][1] + t[2][1]) / 3.0
        s = 0.996
        return tuple((cx + (p[0] - cx) * s, cy + (p[1] - cy) * s) for p in t)

    a = shrink(t1)
    b = shrink(t2)
    for i in range(3):
        a0, a1 = a[i], a[(i + 1) % 3]
        for j in range(3):
            b0, b1 = b[j], b[(j + 1) % 3]
            if _segments_strict_intersect(a0, a1, b0, b1):
                return True
    for p in a:
        if _point_in_tri_strict(p[0], p[1], b[0], b[1], b[2]):
            return True
    for p in b:
        if _point_in_tri_strict(p[0], p[1], a[0], a[1], a[2]):
            return True
    return False


def find_overlapping_tri_pairs_np(pts, face_ids, shrink_s=0.996, eps=1e-6, vert_tri_ids=None):
    """
    NumPy-vectorized exact 2D triangle-vs-triangle overlap detector (O(N log N) sweep-and-prune
    + vectorized 9-edge & point-in-triangle narrowphase). 100% equivalent to `_triangles_overlap_strict`.
      - `pts`: (N, 3, 2) float64 UV triangle vertices
      - `face_ids`: (N,) int32 owning face IDs (same-face pairs are skipped)
      - `vert_tri_ids`: optional (N, 3) int32 vertex node IDs; when provided, skips pairs sharing a vertex.
    Returns list of `(ia, ib)` overlapping triangle index pairs.
    """
    n = pts.shape[0]
    if n < 2:
        return []

    c = pts.mean(axis=1, keepdims=True)
    sp = c + (pts - c) * shrink_s
    x0 = sp[:, :, 0].min(axis=1)
    x1 = sp[:, :, 0].max(axis=1)
    y0 = sp[:, :, 1].min(axis=1)
    y1 = sp[:, :, 1].max(axis=1)

    order = np.argsort(x0)
    sx0 = x0[order]
    sx1 = x1[order]
    sy0 = y0[order]
    sy1 = y1[order]
    sfid = face_ids[order]
    ends = np.searchsorted(sx0, sx1, side="left")

    cand_a = []
    cand_b = []
    for k in range(n - 1):
        hi = int(ends[k])
        if hi <= k + 1:
            continue
        yk0 = sy0[k]
        yk1 = sy1[k]
        fk = sfid[k]
        m = (sy0[k + 1:hi] < yk1) & (sy1[k + 1:hi] > yk0) & (sfid[k + 1:hi] != fk)
        if np.any(m):
            offs = np.flatnonzero(m) + (k + 1)
            cand_a.append(np.full(offs.size, order[k], dtype=np.int32))
            cand_b.append(order[offs])

    if not cand_a:
        return []

    ia_arr = np.concatenate(cand_a)
    ib_arr = np.concatenate(cand_b)

    if vert_tri_ids is not None and ia_arr.size > 0:
        va = vert_tri_ids[ia_arr]
        vb = vert_tri_ids[ib_arr]
        shared = (
            (va[:, 0] == vb[:, 0]) | (va[:, 0] == vb[:, 1]) | (va[:, 0] == vb[:, 2])
            | (va[:, 1] == vb[:, 0]) | (va[:, 1] == vb[:, 1]) | (va[:, 1] == vb[:, 2])
            | (va[:, 2] == vb[:, 0]) | (va[:, 2] == vb[:, 1]) | (va[:, 2] == vb[:, 2])
        )
        if np.any(shared):
            keep = ~shared
            ia_arr = ia_arr[keep]
            ib_arr = ib_arr[keep]
            if ia_arr.size == 0:
                return []

    out_pairs = []
    eps2 = eps * eps
    chunk = 65536
    for start in range(0, ia_arr.size, chunk):
        ia_c = ia_arr[start:start + chunk]
        ib_c = ib_arr[start:start + chunk]
        A = sp[ia_c]
        B = sp[ib_c]
        hit = np.zeros(ia_c.size, dtype=bool)

        for i in range(3):
            a0 = A[:, i, :]
            a1 = A[:, (i + 1) % 3, :]
            ax = a1[:, 0] - a0[:, 0]
            ay = a1[:, 1] - a0[:, 1]
            for j in range(3):
                b0 = B[:, j, :]
                b1 = B[:, (j + 1) % 3, :]
                o1 = ax * (b0[:, 1] - a0[:, 1]) - ay * (b0[:, 0] - a0[:, 0])
                o2 = ax * (b1[:, 1] - a0[:, 1]) - ay * (b1[:, 0] - a0[:, 0])
                cond1 = (o1 * o2) < -eps2
                if not np.any(cond1):
                    continue
                bx = b1[:, 0] - b0[:, 0]
                by = b1[:, 1] - b0[:, 1]
                o3 = bx * (a0[:, 1] - b0[:, 1]) - by * (a0[:, 0] - b0[:, 0])
                o4 = bx * (a1[:, 1] - b0[:, 1]) - by * (a1[:, 0] - b0[:, 0])
                hit |= (cond1 & ((o3 * o4) < -eps2))

        rem = np.flatnonzero(~hit)
        if rem.size > 0:
            Ar = A[rem]
            Br = B[rem]
            r_hit = np.zeros(rem.size, dtype=bool)
            for src, dst in ((Ar, Br), (Br, Ar)):
                da_x = dst[:, 0, 0] - dst[:, 1, 0]
                da_y = dst[:, 0, 1] - dst[:, 1, 1]
                db_x = dst[:, 1, 0] - dst[:, 2, 0]
                db_y = dst[:, 1, 1] - dst[:, 2, 1]
                dc_x = dst[:, 2, 0] - dst[:, 0, 0]
                dc_y = dst[:, 2, 1] - dst[:, 0, 1]
                for i in range(3):
                    px = src[:, i, 0]
                    py = src[:, i, 1]
                    d1 = (px - dst[:, 1, 0]) * da_y - da_x * (py - dst[:, 1, 1])
                    d2 = (px - dst[:, 2, 0]) * db_y - db_x * (py - dst[:, 2, 1])
                    d3 = (px - dst[:, 0, 0]) * dc_y - dc_x * (py - dst[:, 0, 1])
                    all_pos = (d1 > eps) & (d2 > eps) & (d3 > eps)
                    all_neg = (d1 < -eps) & (d2 < -eps) & (d3 < -eps)
                    r_hit |= (all_pos | all_neg)
            hit[rem] = r_hit

        if np.any(hit):
            for k in np.flatnonzero(hit):
                a_i = int(ia_c[k])
                b_i = int(ib_c[k])
                out_pairs.append((a_i, b_i) if a_i < b_i else (b_i, a_i))
    return out_pairs


class BETTERUV_OT_select_overlaps(bpy.types.Operator):
    """Select overlapping UV faces"""
    bl_idname = "better_uv.select_overlaps"
    bl_label = "Overlaps"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and not uv_utils.is_modal_busy()

    def execute(self, context):
        sync = uv_utils.is_uv_sync(context)
        objs = uv_utils.get_edit_mesh_objects(context)

        bm_refs, target_by_obj, _ = uv_utils.resolve_target_faces_multi(objs, sync)
        bm_list = []
        tri_pts_list = []
        tri_face_ids = []
        face_refs = []

        for obj in objs:
            bm = bm_refs[obj.name]
            uv_layer = bm.loops.layers.uv.active
            if uv_layer is None:
                continue
            targets = target_by_obj.get(obj.name, [])
            uv_utils.deselect_all_uv(bm, uv_layer, sync)
            bm_list.append((obj, bm, uv_layer))
            for f in targets:
                if abs(uv_utils.face_uv_signed_area(f, uv_layer)) < 1e-10:
                    continue
                tris = uv_utils.triangulate_face_uv(f, uv_layer)
                if not tris:
                    continue
                fid = len(face_refs)
                face_refs.append((f, uv_layer))
                for tri in tris:
                    tri_pts_list.append(tri)
                    tri_face_ids.append(fid)

        overlapping_faces = set()
        if len(tri_pts_list) >= 2:
            pts_arr = np.asarray(tri_pts_list, dtype=np.float64)
            fids_arr = np.asarray(tri_face_ids, dtype=np.int32)
            for ia, ib in find_overlapping_tri_pairs_np(pts_arr, fids_arr, shrink_s=0.996):
                overlapping_faces.add(face_refs[tri_face_ids[ia]])
                overlapping_faces.add(face_refs[tri_face_ids[ib]])

        for face, uv_layer in overlapping_faces:
            if not sync:
                face.select = True
            uv_utils.set_face_uv_selected(face, uv_layer, sync, True)

        for obj, bm, _ in bm_list:
            uv_utils.flush_uv_selection(bm, sync)
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        bm_refs.clear()

        self.report({"INFO"}, f"Found {len(overlapping_faces)} overlapping UV face(s).")
        return {"FINISHED"}


def _redraw_view_and_uv(context):
    wm = getattr(context, "window_manager", None) if context is not None else None
    if not wm:
        return
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type in {"VIEW_3D", "IMAGE_EDITOR"}:
                area.tag_redraw()


def is_stretch_overlay_active(context):
    wm = getattr(context, "window_manager", None) if context is not None else None
    if not wm:
        return False
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type == "IMAGE_EDITOR" and area.spaces.active:
                uv_ed = getattr(area.spaces.active, "uv_editor", None)
                if uv_ed is not None and getattr(uv_ed, "show_stretch", False):
                    return True
    return False


def update_active_stretch_type(context):
    if context is None or not hasattr(context, "scene") or not hasattr(context.scene, "better_uv"):
        return
    stype = getattr(context.scene.better_uv, "stretch_type", "AREA")
    wm = getattr(context, "window_manager", None)
    if not wm:
        return
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type == "IMAGE_EDITOR" and area.spaces.active:
                uv_ed = getattr(area.spaces.active, "uv_editor", None)
                if uv_ed is not None and hasattr(uv_ed, "display_stretch_type"):
                    try:
                        uv_ed.display_stretch_type = stype
                    except Exception:
                        pass
                area.tag_redraw()


class BETTERUV_OT_toggle_stretch_overlay(bpy.types.Operator):
    """Toggle Blender's UV Stretch visualization (Area or Angle) in all open UV Editors"""
    bl_idname = "better_uv.toggle_stretch_overlay"
    bl_label = "Stretch Overlay"
    bl_options = {"REGISTER"}

    def execute(self, context):
        wm = getattr(context, "window_manager", None)
        if not wm:
            return {"CANCELLED"}
        target = not is_stretch_overlay_active(context)
        stype = getattr(context.scene.better_uv, "stretch_type", "AREA")
        found_uv_ed = False
        for window in wm.windows:
            for area in window.screen.areas:
                if area.type == "IMAGE_EDITOR" and area.spaces.active:
                    uv_ed = getattr(area.spaces.active, "uv_editor", None)
                    if uv_ed is not None and hasattr(uv_ed, "show_stretch"):
                        uv_ed.show_stretch = target
                        if hasattr(uv_ed, "display_stretch_type"):
                            try:
                                uv_ed.display_stretch_type = stype
                            except Exception:
                                pass
                        found_uv_ed = True
                        area.tag_redraw()
        if not found_uv_ed:
            self.report({"WARNING"}, "Open a UV Editor area to view the Stretch overlay.")
            return {"CANCELLED"}
        self.report({"INFO"}, f"UV Stretch overlay {'ON (' + stype.title() + ')' if target else 'OFF'}.")
        return {"FINISHED"}


class _TexelMapState:
    """Non-destructive 3D & UV Texel Density heatmap overlay state."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.active = False
        self.handle_3d = None
        self.handle_uv = None
        self.tris_3d = []
        self.cols_3d = []
        self.tris_uv = []
        self.cols_uv = []
        self.min_td = 0.0
        self.med_td = 0.0
        self.max_td = 0.0
        self.ref_td = 0.0
        self.face_count = 0


TEXEL_MAP_STATE = _TexelMapState()


def is_texel_map_active():
    return bool(TEXEL_MAP_STATE.active)


def _ratio_to_heatmap_rgba(ratio, alpha=0.55):
    """
    Map texel-density ratio `r = face_td / ref_td` to a 5-stop scientific heatmap:
      <= 0.5x -> Deep Blue (under-resolved, e.g. compressed nose)
         0.7x -> Cyan
         1.0x -> Green (optimal target density)
         1.4x -> Yellow
      >= 2.0x -> Red (over-resolved / wasting UV space)
    """
    r = max(1e-4, float(ratio))
    t = max(-1.0, min(1.0, math.log2(r)))  # -1..+1 -> [0.5x .. 2.0x]
    u = 0.5 * (t + 1.0)  # 0.0 .. 1.0
    stops = (
        (0.00, (0.08, 0.25, 0.98)),
        (0.25, (0.05, 0.80, 0.95)),
        (0.50, (0.15, 0.88, 0.30)),
        (0.75, (0.98, 0.85, 0.12)),
        (1.00, (0.98, 0.15, 0.15)),
    )
    for k in range(len(stops) - 1):
        u0, c0 = stops[k]
        u1, c1 = stops[k + 1]
        if u <= u1:
            f = (u - u0) / max(u1 - u0, 1e-6)
            return (
                c0[0] + (c1[0] - c0[0]) * f,
                c0[1] + (c1[1] - c0[1]) * f,
                c0[2] + (c1[2] - c0[2]) * f,
                alpha,
            )
    return (0.98, 0.15, 0.15, alpha)


def refresh_texel_map_data(context):
    """Compute per-face texel density (px/m) and populate 3D & UV heatmap triangle batches."""
    objs = _target_mesh_objects(context)
    if not objs:
        return False

    props = context.scene.better_uv
    prefs = properties.get_addon_prefs(context)
    alpha = float(getattr(prefs, "texel_overlay_alpha", 0.55)) if prefs is not None else 0.55
    tex_w, tex_h = uv_utils.get_texture_dimensions(props)
    eff_tex = math.sqrt(float(tex_w) * float(tex_h))
    use_target = (getattr(props, "texel_map_mode", "MEDIAN") == "TARGET")
    in_edit = (getattr(context, "mode", None) == "EDIT_MESH")

    face_records = []  # (td, tris3d, tris2d)
    tds = []

    for obj in objs:
        mw = obj.matrix_world
        if in_edit and obj.mode == "EDIT":
            bm = bmesh.from_edit_mesh(obj.data)
            uv_layer = bm.loops.layers.uv.active
            if uv_layer is None:
                continue
            for f in bm.faces:
                if f.hide or len(f.loops) < 3:
                    continue
                a3 = uv_utils.face_world_area(f, mw)
                if a3 < 1e-10:
                    continue
                auv = abs(uv_utils.face_uv_signed_area(f, uv_layer))
                td = math.sqrt(auv / a3) * eff_tex
                wpts = [mw @ lp.vert.co for lp in f.loops]
                upts = [(lp[uv_layer].uv.x, lp[uv_layer].uv.y) for lp in f.loops]
                t3 = []
                t2 = []
                p0 = (wpts[0].x, wpts[0].y, wpts[0].z)
                u0 = upts[0]
                for i in range(1, len(wpts) - 1):
                    p1 = (wpts[i].x, wpts[i].y, wpts[i].z)
                    p2 = (wpts[i + 1].x, wpts[i + 1].y, wpts[i + 1].z)
                    t3.extend((p0, p1, p2))
                    t2.extend((u0, upts[i], upts[i + 1]))
                face_records.append((td, t3, t2))
                tds.append(td)
        else:
            mesh = obj.data
            uv_act = mesh.uv_layers.active if getattr(mesh, "uv_layers", None) else None
            if uv_act is None:
                continue
            uv_data = uv_act.data
            verts_m = mesh.vertices
            loops_m = mesh.loops
            for poly in mesh.polygons:
                if poly.hide or poly.loop_total < 3:
                    continue
                lstart = poly.loop_start
                ltot = poly.loop_total
                wpts = [mw @ verts_m[loops_m[lstart + k].vertex_index].co for k in range(ltot)]
                upts = [(uv_data[lstart + k].uv.x, uv_data[lstart + k].uv.y) for k in range(ltot)]
                # Compute 3D area & 2D UV area
                o3 = wpts[0]
                csum_x = csum_y = csum_z = 0.0
                for k in range(1, ltot - 1):
                    e1 = wpts[k] - o3
                    e2 = wpts[k + 1] - o3
                    cr = e1.cross(e2)
                    csum_x += cr.x
                    csum_y += cr.y
                    csum_z += cr.z
                a3 = 0.5 * math.sqrt(csum_x * csum_x + csum_y * csum_y + csum_z * csum_z)
                if a3 < 1e-10:
                    continue
                a2 = 0.0
                for k in range(ltot):
                    x0, y0 = upts[k]
                    x1, y1 = upts[(k + 1) % ltot]
                    a2 += x0 * y1 - x1 * y0
                auv = 0.5 * abs(a2)
                td = math.sqrt(auv / a3) * eff_tex
                t3 = []
                t2 = []
                p0 = (wpts[0].x, wpts[0].y, wpts[0].z)
                u0 = upts[0]
                for k in range(1, ltot - 1):
                    t3.extend((p0, (wpts[k].x, wpts[k].y, wpts[k].z), (wpts[k + 1].x, wpts[k + 1].y, wpts[k + 1].z)))
                    t2.extend((u0, upts[k], upts[k + 1]))
                face_records.append((td, t3, t2))
                tds.append(td)

    if not tds:
        return False

    tds_sorted = sorted(tds)
    min_td = tds_sorted[0]
    med_td = tds_sorted[len(tds_sorted) // 2]
    max_td = tds_sorted[-1]
    ref_td = float(props.texel_density) if use_target else max(med_td, 1e-3)
    if ref_td <= 1e-3:
        ref_td = max(max_td, 1.0)

    tris_3d = []
    cols_3d = []
    tris_uv = []
    cols_uv = []
    for td, t3, t2 in face_records:
        col = _ratio_to_heatmap_rgba(td / ref_td, alpha=alpha)
        tris_3d.extend(t3)
        cols_3d.extend([col] * len(t3))
        tris_uv.extend(t2)
        cols_uv.extend([col] * len(t2))

    TEXEL_MAP_STATE.tris_3d = tris_3d
    TEXEL_MAP_STATE.cols_3d = cols_3d
    TEXEL_MAP_STATE.tris_uv = tris_uv
    TEXEL_MAP_STATE.cols_uv = cols_uv
    TEXEL_MAP_STATE.min_td = min_td
    TEXEL_MAP_STATE.med_td = med_td
    TEXEL_MAP_STATE.max_td = max_td
    TEXEL_MAP_STATE.ref_td = ref_td
    TEXEL_MAP_STATE.face_count = len(face_records)
    _redraw_view_and_uv(context)
    return True


def _draw_texel_map_3d():
    if not _HAS_GPU or not TEXEL_MAP_STATE.active or not TEXEL_MAP_STATE.tris_3d:
        return
    pushed = False
    try:
        shader = gpu.shader.from_builtin("SMOOTH_COLOR")
        mv = gpu.matrix.get_model_view_matrix()
        proj = gpu.matrix.get_projection_matrix()
        gpu.matrix.push()
        pushed = True
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.matrix.load_matrix(uv_utils.make_view_depth_bias_matrix(proj, 0.0007, 6e-6) @ mv)
        batch = batch_for_shader(shader, "TRIS", {"pos": TEXEL_MAP_STATE.tris_3d, "color": TEXEL_MAP_STATE.cols_3d})
        shader.bind()
        batch.draw(shader)
    except Exception:
        pass
    finally:
        if pushed:
            try:
                gpu.matrix.pop()
            except Exception:
                pass
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("NONE")


def _draw_texel_map_uv():
    if not _HAS_GPU or not TEXEL_MAP_STATE.active or not TEXEL_MAP_STATE.tris_uv:
        return
    try:
        shader = gpu.shader.from_builtin("SMOOTH_COLOR")
        gpu.state.blend_set("ALPHA")
        batch = batch_for_shader(shader, "TRIS", {"pos": TEXEL_MAP_STATE.tris_uv, "color": TEXEL_MAP_STATE.cols_uv})
        shader.bind()
        batch.draw(shader)
    except Exception:
        pass
    finally:
        gpu.state.blend_set("NONE")


def disable_texel_map(context=None):
    if TEXEL_MAP_STATE.handle_3d is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(TEXEL_MAP_STATE.handle_3d, "WINDOW")
        except Exception:
            pass
    if TEXEL_MAP_STATE.handle_uv is not None:
        try:
            bpy.types.SpaceImageEditor.draw_handler_remove(TEXEL_MAP_STATE.handle_uv, "WINDOW")
        except Exception:
            pass
    TEXEL_MAP_STATE.reset()
    _redraw_view_and_uv(context)


class BETTERUV_OT_toggle_texel_map(bpy.types.Operator):
    """Toggle the 3D and UV Texel Density heatmap overlay"""
    bl_idname = "better_uv.toggle_texel_map"
    bl_label = "Texel Map"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return TEXEL_MAP_STATE.active or (bool(_target_mesh_objects(context)) and not uv_utils.is_modal_busy())

    def execute(self, context):
        if TEXEL_MAP_STATE.active:
            disable_texel_map(context)
            self.report({"INFO"}, "Texel Density heatmap OFF.")
            return {"FINISHED"}

        if not refresh_texel_map_data(context):
            self.report({"WARNING"}, "No valid UV faces found to compute Texel Density heatmap.")
            return {"CANCELLED"}

        TEXEL_MAP_STATE.active = True
        if _HAS_GPU:
            if hasattr(bpy.types, "SpaceView3D"):
                TEXEL_MAP_STATE.handle_3d = bpy.types.SpaceView3D.draw_handler_add(
                    _draw_texel_map_3d, (), "WINDOW", "POST_VIEW"
                )
            if hasattr(bpy.types, "SpaceImageEditor"):
                TEXEL_MAP_STATE.handle_uv = bpy.types.SpaceImageEditor.draw_handler_add(
                    _draw_texel_map_uv, (), "WINDOW", "POST_VIEW"
                )
        _redraw_view_and_uv(context)
        m_lbl = "Target" if getattr(context.scene.better_uv, "texel_map_mode", "MEDIAN") == "TARGET" else "Median"
        self.report(
            {"INFO"},
            f"Texel Map ON [{m_lbl} Ref {TEXEL_MAP_STATE.ref_td:.0f}]: min {TEXEL_MAP_STATE.min_td:.0f} | med {TEXEL_MAP_STATE.med_td:.0f} | max {TEXEL_MAP_STATE.max_td:.0f} px/m.",
        )
        return {"FINISHED"}


class BETTERUV_OT_refresh_texel_map(bpy.types.Operator):
    """Recompute the active 3D & UV Texel Density heatmap after UV edits"""
    bl_idname = "better_uv.refresh_texel_map"
    bl_label = "Refresh Texel Map"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return TEXEL_MAP_STATE.active and bool(_target_mesh_objects(context))

    def execute(self, context):
        if not refresh_texel_map_data(context):
            disable_texel_map(context)
            return {"CANCELLED"}
        m_lbl = "Target" if getattr(context.scene.better_uv, "texel_map_mode", "MEDIAN") == "TARGET" else "Median"
        self.report(
            {"INFO"},
            f"Texel Map refreshed [{m_lbl} Ref {TEXEL_MAP_STATE.ref_td:.0f}]: min {TEXEL_MAP_STATE.min_td:.0f} | med {TEXEL_MAP_STATE.med_td:.0f} | max {TEXEL_MAP_STATE.max_td:.0f} px/m.",
        )
        return {"FINISHED"}


class _PaddingOverlayState:
    """Real pixel padding bleed halo + UDIM/tile boundary overflow warning overlay."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.active = False
        self.handle_uv = None
        self.bleed_tris = []      # Safe padding bleed halo triangles (Amber/Cyan)
        self.alert_tris = []      # Violating island faces / bleed touching or crossing tile seam (Red)
        self.alert_lines = []     # Bright red border outline on tile-violating islands
        self.tile_alert_count = 0
        self.pad_collision_count = 0
        self.margin_px_label = ""


PADDING_OVERLAY_STATE = _PaddingOverlayState()


def is_padding_overlay_active():
    return bool(PADDING_OVERLAY_STATE.active)


def _island_outer_uv_segments(island_faces, uv_layer):
    """Return list of `(x0, y0, x1, y1, nx, ny)` outward-facing perimeter segments for an island."""
    edge_cnt = defaultdict(int)
    dir_edges = []
    for f in island_faces:
        lps = list(f.loops)
        m = len(lps)
        if m < 3:
            continue
        f_sign = 1.0 if uv_utils.face_uv_signed_area(f, uv_layer) >= 0.0 else -1.0
        pts = [(lp[uv_layer].uv.x, lp[uv_layer].uv.y) for lp in lps]
        keys = [(round(x / 1e-4), round(y / 1e-4)) for x, y in pts]
        for i in range(m):
            k0, k1 = keys[i], keys[(i + 1) % m]
            if k0 == k1:
                continue
            ek = (k0, k1) if k0 < k1 else (k1, k0)
            edge_cnt[ek] += 1
            dir_edges.append((pts[i], pts[(i + 1) % m], ek, f_sign))

    out_segs = []
    for (x0, y0), (x1, y1), ek, f_sign in dir_edges:
        if edge_cnt[ek] != 1:
            continue
        dx = x1 - x0
        dy = y1 - y0
        elen = math.hypot(dx, dy)
        if elen < 1e-7:
            continue
        # For CCW face (f_sign > 0), outward normal is right-hand normal (+dy, -dx) / elen
        nx = (dy / elen) * f_sign
        ny = (-dx / elen) * f_sign
        out_segs.append((x0, y0, x1, y1, nx, ny))
    return out_segs


def refresh_padding_overlay_data(context):
    """
    Compute real pixel padding bleed halos (`margin/2` around every UV island perimeter)
    AND detect tile-border violations (crossing/touching 0-1 or UDIM tile edges) + padding collisions!
    """
    objs = _target_mesh_objects(context)
    if not objs:
        return False

    props = context.scene.better_uv
    tex_w, tex_h = uv_utils.get_texture_dimensions(props)
    eff_margin = uv_utils.get_effective_pack_margin(props)
    unit = getattr(props, "pack_margin_unit", "PX")
    if unit == "PX":
        px = max(0, int(getattr(props, "pack_margin_px", 8)))
        pad_u = float(px) / float(max(64, tex_w)) * 0.5
        pad_v = float(px) / float(max(64, tex_h)) * 0.5
        lbl = f"{px} px ({tex_w}x{tex_h})"
    else:
        pad_u = eff_margin * 0.5
        pad_v = eff_margin * 0.5
        lbl = f"{eff_margin:.4f} UV"

    vis_pad_u = max(pad_u, 0.0012)
    vis_pad_v = max(pad_v, 0.0012)
    in_edit = (getattr(context, "mode", None) == "EDIT_MESH")
    sync = uv_utils.is_uv_sync(context) if in_edit else True

    bleed_tris = []
    alert_tris = []
    alert_lines = []
    tile_alerts = 0
    isl_padded_boxes = []

    for obj in objs:
        if in_edit and obj.mode == "EDIT":
            bm = bmesh.from_edit_mesh(obj.data)
            uv_layer = bm.loops.layers.uv.active
            if uv_layer is None:
                continue
            islands = uv_utils.extract_uv_islands(bm, uv_layer, sync, selected_only=False, include_all_visible=True)
            for isl in islands:
                u0, v0, u1, v1 = uv_utils.island_uv_bounds(isl, uv_layer)
                if (u1 - u0) < 1e-7 and (v1 - v0) < 1e-7:
                    continue
                t_u0 = int(math.floor(u0 + 1e-6))
                t_u1 = int(math.floor(u1 - 1e-6))
                crosses_tile = (
                    (t_u0 != t_u1)
                    or (u0 < t_u0 + pad_u - 1e-5)
                    or (u1 > t_u0 + 1.0 - pad_u + 1e-5)
                    or (v0 < pad_v - 1e-5)
                    or (v1 > 1.0 - pad_v + 1e-5)
                )
                isl_padded_boxes.append((u0 - pad_u, v0 - pad_v, u1 + pad_u, v1 + pad_v))
                segs = _island_outer_uv_segments(isl, uv_layer)
                if crosses_tile:
                    tile_alerts += 1
                    for f in isl:
                        for tri in uv_utils.triangulate_face_uv(f, uv_layer):
                            alert_tris.extend(tri)
                    for x0, y0, x1, y1, nx, ny in segs:
                        alert_lines.append((x0, y0))
                        alert_lines.append((x1, y1))
                        ox0, oy0 = x0 + nx * vis_pad_u, y0 + ny * vis_pad_v
                        ox1, oy1 = x1 + nx * vis_pad_u, y1 + ny * vis_pad_v
                        alert_tris.extend(((x0, y0), (x1, y1), (ox1, oy1), (x0, y0), (ox1, oy1), (ox0, oy0)))
                else:
                    for x0, y0, x1, y1, nx, ny in segs:
                        ox0, oy0 = x0 + nx * vis_pad_u, y0 + ny * vis_pad_v
                        ox1, oy1 = x1 + nx * vis_pad_u, y1 + ny * vis_pad_v
                        bleed_tris.extend(((x0, y0), (x1, y1), (ox1, oy1), (x0, y0), (ox1, oy1), (ox0, oy0)))

    # Fast bounding-box check for padding bleed collisions between distinct islands
    pad_collisions = 0
    n_b = len(isl_padded_boxes)
    if n_b <= 1500:
        for i in range(n_b):
            ax0, ay0, ax1, ay1 = isl_padded_boxes[i]
            for j in range(i + 1, n_b):
                bx0, by0, bx1, by1 = isl_padded_boxes[j]
                if ax1 > bx0 + 1e-5 and bx1 > ax0 + 1e-5 and ay1 > by0 + 1e-5 and by1 > ay0 + 1e-5:
                    pad_collisions += 1

    PADDING_OVERLAY_STATE.bleed_tris = bleed_tris
    PADDING_OVERLAY_STATE.alert_tris = alert_tris
    PADDING_OVERLAY_STATE.alert_lines = alert_lines
    PADDING_OVERLAY_STATE.tile_alert_count = tile_alerts
    PADDING_OVERLAY_STATE.pad_collision_count = pad_collisions
    PADDING_OVERLAY_STATE.margin_px_label = lbl
    _redraw_view_and_uv(context)
    return bool(bleed_tris or alert_tris)


def _draw_padding_overlay_uv():
    if not _HAS_GPU or not PADDING_OVERLAY_STATE.active:
        return
    try:
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        gpu.state.blend_set("ALPHA")
        if PADDING_OVERLAY_STATE.bleed_tris:
            b_ok = batch_for_shader(shader, "TRIS", {"pos": PADDING_OVERLAY_STATE.bleed_tris})
            shader.bind()
            shader.uniform_float("color", (0.12, 0.88, 0.96, 0.34))
            b_ok.draw(shader)
        if PADDING_OVERLAY_STATE.alert_tris:
            b_al = batch_for_shader(shader, "TRIS", {"pos": PADDING_OVERLAY_STATE.alert_tris})
            shader.bind()
            shader.uniform_float("color", (1.0, 0.16, 0.16, 0.44))
            b_al.draw(shader)
        if PADDING_OVERLAY_STATE.alert_lines:
            gpu.state.line_width_set(2.5)
            b_ln = batch_for_shader(shader, "LINES", {"pos": PADDING_OVERLAY_STATE.alert_lines})
            shader.bind()
            shader.uniform_float("color", (1.0, 0.22, 0.12, 0.96))
            b_ln.draw(shader)
    except Exception:
        pass
    finally:
        gpu.state.line_width_set(1.0)
        gpu.state.blend_set("NONE")


def disable_padding_overlay(context=None):
    if PADDING_OVERLAY_STATE.handle_uv is not None:
        try:
            bpy.types.SpaceImageEditor.draw_handler_remove(PADDING_OVERLAY_STATE.handle_uv, "WINDOW")
        except Exception:
            pass
    PADDING_OVERLAY_STATE.reset()
    _redraw_view_and_uv(context)


class BETTERUV_OT_toggle_padding_overlay(bpy.types.Operator):
    """Preview pixel padding margins and tile boundary alerts in the UV Editor"""
    bl_idname = "better_uv.toggle_padding_overlay"
    bl_label = "Padding"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return PADDING_OVERLAY_STATE.active or (
            getattr(context, "mode", None) == "EDIT_MESH" and not uv_utils.is_modal_busy()
        )

    def execute(self, context):
        if PADDING_OVERLAY_STATE.active:
            disable_padding_overlay(context)
            self.report({"INFO"}, "Padding bleed preview OFF.")
            return {"FINISHED"}
        if not refresh_padding_overlay_data(context):
            self.report({"WARNING"}, "No UV islands found in Edit Mode to preview padding.")
            return {"CANCELLED"}
        PADDING_OVERLAY_STATE.active = True
        if _HAS_GPU and hasattr(bpy.types, "SpaceImageEditor"):
            PADDING_OVERLAY_STATE.handle_uv = bpy.types.SpaceImageEditor.draw_handler_add(
                _draw_padding_overlay_uv, (), "WINDOW", "POST_VIEW"
            )
        _redraw_view_and_uv(context)
        self.report(
            {"INFO"},
            f"Padding ON ({PADDING_OVERLAY_STATE.margin_px_label}) — Tile border alerts: {PADDING_OVERLAY_STATE.tile_alert_count}.",
        )
        return {"FINISHED"}


class BETTERUV_OT_refresh_padding_overlay(bpy.types.Operator):
    """Recompute the active UV padding bleed & tile-overflow overlay after edits"""
    bl_idname = "better_uv.refresh_padding_overlay"
    bl_label = "Refresh Padding"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return PADDING_OVERLAY_STATE.active and getattr(context, "mode", None) == "EDIT_MESH"

    def execute(self, context):
        if not refresh_padding_overlay_data(context):
            disable_padding_overlay(context)
            return {"CANCELLED"}
        self.report(
            {"INFO"},
            f"Padding refreshed ({PADDING_OVERLAY_STATE.margin_px_label}) — Tile alerts: {PADDING_OVERLAY_STATE.tile_alert_count}.",
        )
        return {"FINISHED"}


def refresh_active_overlays(context):
    """Automatically recompute active Texel Map and Padding overlays after UV edits."""
    if context is None:
        return
    if TEXEL_MAP_STATE.active:
        try:
            refresh_texel_map_data(context)
        except Exception:
            pass
    if PADDING_OVERLAY_STATE.active:
        try:
            refresh_padding_overlay_data(context)
        except Exception:
            pass


CLASSES = (
    BETTERUV_OT_toggle_checker,
    BETTERUV_OT_toggle_stretch_overlay,
    BETTERUV_OT_toggle_texel_map,
    BETTERUV_OT_refresh_texel_map,
    BETTERUV_OT_toggle_padding_overlay,
    BETTERUV_OT_refresh_padding_overlay,
    BETTERUV_OT_select_flipped,
    BETTERUV_OT_select_zero_area,
    BETTERUV_OT_select_overlaps,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    disable_texel_map(None)
    disable_padding_overlay(None)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

# Better UV - Blender 5.0+ Extension
# Copyright (c) 2026 Naho Studio. All rights reserved.

import math

import bpy
import bmesh
from bpy.types import Operator, UIList
from mathutils import Vector

try:
    import gpu
    from gpu_extras.batch import batch_for_shader
    _HAS_GPU = True
except ImportError:
    _HAS_GPU = False

try:
    import blf
    _HAS_BLF = True
except ImportError:
    _HAS_BLF = False

from . import ops_check, uv_utils


_TRIM_PALETTE = (
    (0.18, 0.78, 1.00),  # Sky Cyan
    (1.00, 0.62, 0.18),  # Amber
    (0.32, 0.90, 0.45),  # Mint Green
    (0.95, 0.34, 0.56),  # Coral Rose
    (0.68, 0.46, 1.00),  # Violet
    (1.00, 0.88, 0.24),  # Gold
    (0.20, 0.92, 0.82),  # Teal
    (1.00, 0.42, 0.30),  # Vermilion
)


def _next_trim_color(idx):
    return _TRIM_PALETTE[int(idx) % len(_TRIM_PALETTE)]


def _normalized_trim_bounds(trim):
    u0 = max(0.0, min(1.0, float(trim.u_min)))
    v0 = max(0.0, min(1.0, float(trim.v_min)))
    u1 = max(0.0, min(1.0, float(trim.u_max)))
    v1 = max(0.0, min(1.0, float(trim.v_max)))
    if u1 < u0:
        u0, u1 = u1, u0
    if v1 < v0:
        v0, v1 = v1, v0
    return u0, v0, u1, v1


def _effective_trim_inner_bounds(trim, props):
    """Return `(u0, v0, u1, v1)` inset by `trim_padding_px` (clamped safely so box never inverts)."""
    u0, v0, u1, v1 = _normalized_trim_bounds(trim)
    w = max(u1 - u0, 1e-6)
    h = max(v1 - v0, 1e-6)
    tex_w, tex_h = uv_utils.get_texture_dimensions(props)
    pad_px = max(0, int(getattr(props, "trim_padding_px", 2)))
    pad_u = min(float(pad_px) / float(max(64, tex_w)), w * 0.25)
    pad_v = min(float(pad_px) / float(max(64, tex_h)), h * 0.25)
    return u0 + pad_u, v0 + pad_v, u1 - pad_u, v1 - pad_v


class _TrimOverlayState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.active = False
        self.handle_view = None
        self.handle_pixel = None


TRIM_OVERLAY_STATE = _TrimOverlayState()


def is_trim_overlay_active():
    return bool(TRIM_OVERLAY_STATE.active)


def redraw_uv_editors(context=None):
    ctx = context if context is not None else getattr(bpy, "context", None)
    wm = getattr(ctx, "window_manager", None) if ctx is not None else None
    if not wm:
        return
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type == "IMAGE_EDITOR":
                area.tag_redraw()


def _draw_trim_overlay_view():
    if not _HAS_GPU or not TRIM_OVERLAY_STATE.active:
        return
    ctx = getattr(bpy, "context", None)
    scene = getattr(ctx, "scene", None) if ctx is not None else None
    props = getattr(scene, "better_uv", None) if scene is not None else None
    if props is None or len(props.trim_regions) == 0:
        return

    active_idx = int(getattr(props, "trim_active_index", 0))
    try:
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        gpu.state.blend_set("ALPHA")

        for idx, trim in enumerate(props.trim_regions):
            u0, v0, u1, v1 = _normalized_trim_bounds(trim)
            if (u1 - u0) < 1e-5 or (v1 - v0) < 1e-5:
                continue
            is_act = (idx == active_idx)
            r, g, b = float(trim.color[0]), float(trim.color[1]), float(trim.color[2])

            # Translucent fill
            fill_tris = [(u0, v0), (u1, v0), (u1, v1), (u0, v0), (u1, v1), (u0, v1)]
            b_fill = batch_for_shader(shader, "TRIS", {"pos": fill_tris})
            shader.bind()
            shader.uniform_float("color", (r, g, b, 0.24 if is_act else 0.11))
            b_fill.draw(shader)

            # Crisp border outline
            border_lines = [(u0, v0), (u1, v0), (u1, v0), (u1, v1), (u1, v1), (u0, v1), (u0, v1), (u0, v0)]
            gpu.state.line_width_set(3.0 if is_act else 1.5)
            b_ln = batch_for_shader(shader, "LINES", {"pos": border_lines})
            shader.bind()
            shader.uniform_float("color", (1.0, 0.96, 0.72, 0.98) if is_act else (r, g, b, 0.80))
            b_ln.draw(shader)

            # Subtle inner margin guide on active trim
            if is_act and int(getattr(props, "trim_padding_px", 0)) > 0:
                iu0, iv0, iu1, iv1 = _effective_trim_inner_bounds(trim, props)
                if (iu1 - iu0) > 1e-4 and (iv1 - iv0) > 1e-4:
                    in_lines = [(iu0, iv0), (iu1, iv0), (iu1, iv0), (iu1, iv1), (iu1, iv1), (iu0, iv1), (iu0, iv1), (iu0, iv0)]
                    gpu.state.line_width_set(1.0)
                    b_in = batch_for_shader(shader, "LINES", {"pos": in_lines})
                    shader.bind()
                    shader.uniform_float("color", (1.0, 1.0, 1.0, 0.45))
                    b_in.draw(shader)
    except Exception:
        pass
    finally:
        gpu.state.line_width_set(1.0)
        gpu.state.blend_set("NONE")


def _draw_trim_overlay_pixel():
    if not _HAS_BLF or not TRIM_OVERLAY_STATE.active:
        return
    ctx = getattr(bpy, "context", None)
    scene = getattr(ctx, "scene", None) if ctx is not None else None
    props = getattr(scene, "better_uv", None) if scene is not None else None
    region = getattr(ctx, "region", None) if ctx is not None else None
    v2d = getattr(region, "view2d", None) if region is not None else None
    if props is None or v2d is None or len(props.trim_regions) == 0:
        return

    active_idx = int(getattr(props, "trim_active_index", 0))
    font_id = 0
    try:
        blf.size(font_id, 12)
        for idx, trim in enumerate(props.trim_regions):
            u0, v0, u1, v1 = _normalized_trim_bounds(trim)
            if (u1 - u0) < 1e-4 or (v1 - v0) < 1e-4:
                continue
            p0 = v2d.view_to_region(u0, v0, clip=False)
            p1 = v2d.view_to_region(u1, v1, clip=False)
            if p0 is None or p1 is None:
                continue
            px_w = abs(p1[0] - p0[0])
            px_h = abs(p1[1] - p0[1])
            if px_w < 34 or px_h < 16:
                continue
            is_act = (idx == active_idx)
            blf.color(font_id, 1.0, 0.98, 0.80, 0.98) if is_act else blf.color(font_id, 0.95, 0.95, 0.95, 0.82)
            label = f"{trim.name} [T]" if trim.allow_tile else trim.name
            tx = min(p0[0], p1[0]) + 6
            ty = max(p0[1], p1[1]) - 16
            blf.position(font_id, tx, ty, 0)
            blf.draw(font_id, label)
    except Exception:
        pass


def enable_trim_overlay(context=None):
    if not TRIM_OVERLAY_STATE.active:
        TRIM_OVERLAY_STATE.active = True
        if _HAS_GPU and hasattr(bpy.types, "SpaceImageEditor"):
            TRIM_OVERLAY_STATE.handle_view = bpy.types.SpaceImageEditor.draw_handler_add(
                _draw_trim_overlay_view, (), "WINDOW", "POST_VIEW"
            )
            if _HAS_BLF:
                TRIM_OVERLAY_STATE.handle_pixel = bpy.types.SpaceImageEditor.draw_handler_add(
                    _draw_trim_overlay_pixel, (), "WINDOW", "POST_PIXEL"
                )
    redraw_uv_editors(context)


def disable_trim_overlay(context=None):
    if TRIM_OVERLAY_STATE.handle_view is not None:
        try:
            bpy.types.SpaceImageEditor.draw_handler_remove(TRIM_OVERLAY_STATE.handle_view, "WINDOW")
        except Exception:
            pass
    if TRIM_OVERLAY_STATE.handle_pixel is not None:
        try:
            bpy.types.SpaceImageEditor.draw_handler_remove(TRIM_OVERLAY_STATE.handle_pixel, "WINDOW")
        except Exception:
            pass
    TRIM_OVERLAY_STATE.reset()
    redraw_uv_editors(context)


def _fit_island_into_trim(island_faces, uv_layer, matrix_world, trim, props, fit_mode_override=None, pre_straightened=False):
    """
    Transform `island_faces` cleanly into `trim`:
      - Straightens island H/V first (unless already straightened).
      - Auto-rotates 90° when `trim_allow_rotate` is ON (and respects `trim.fit_axis`).
      - Supports:
          * `FIT`        -> uniform aspect-preserving scale centered inside trim inner bounds
          * `FILL`       -> independent U/V scale filling exact trim inner bounds
          * `TILE_STRIP` -> matches trim cross-axis thickness and tiles seamlessly along strip axis!
    Returns `(rot_90_applied, used_mode)`.
    """
    u0, v0, u1, v1 = _effective_trim_inner_bounds(trim, props)
    tw = max(u1 - u0, 1e-6)
    th = max(v1 - v0, 1e-6)
    tc_u = 0.5 * (u0 + u1)
    tc_v = 0.5 * (v0 + v1)

    if not pre_straightened:
        ang = uv_utils.dominant_hv_angle_for_island(island_faces, uv_layer)
        if abs(ang) > 1e-4:
            c = uv_utils.island_uv_center(island_faces, uv_layer)
            uv_utils.transform_island_uv(island_faces, uv_layer, c, angle=ang)

    min_u, min_v, max_u, max_v = uv_utils.island_uv_bounds(island_faces, uv_layer)
    iw = max(max_u - min_u, 1e-6)
    ih = max(max_v - min_v, 1e-6)

    allow_rot = bool(getattr(props, "trim_allow_rotate", True))
    fit_axis = getattr(trim, "fit_axis", "AUTO")

    need_rot90 = False
    if fit_axis == "HORIZONTAL":
        if ih > iw * 1.02:
            need_rot90 = True
    elif fit_axis == "VERTICAL":
        if iw > ih * 1.02:
            need_rot90 = True
    elif allow_rot:
        # Rotate 90° if swapping axes improves fit / aspect match with the trim box
        aspect_same = abs(math.log((iw / ih) / (tw / th)))
        aspect_swap = abs(math.log((ih / iw) / (tw / th)))
        if aspect_swap + 1e-4 < aspect_same:
            need_rot90 = True

    if need_rot90:
        c = uv_utils.island_uv_center(island_faces, uv_layer)
        uv_utils.transform_island_uv(island_faces, uv_layer, c, angle=math.pi * 0.5)
        min_u, min_v, max_u, max_v = uv_utils.island_uv_bounds(island_faces, uv_layer)
        iw = max(max_u - min_u, 1e-6)
        ih = max(max_v - min_v, 1e-6)

    raw_mode = fit_mode_override if fit_mode_override is not None else getattr(props, "trim_fit_mode", "FIT")
    if raw_mode == "FIT" and bool(getattr(trim, "allow_tile", False)):
        mode = "TILE_STRIP"
    else:
        mode = raw_mode

    if mode == "FILL":
        sx = tw / iw
        sy = th / ih
    elif mode == "TILE_STRIP":
        # Horizontal trim strip (tw >= th): lock vertical thickness `th` and tile freely along U!
        # Vertical trim strip (th > tw): lock horizontal width `tw` and tile freely along V!
        is_horiz_strip = (fit_axis == "HORIZONTAL") or (fit_axis == "AUTO" and tw >= th)
        s = (th / ih) if is_horiz_strip else (tw / iw)
        sx = s
        sy = s
    else:
        # Uniform FIT inside trim inner bounds
        s = min(tw / iw, th / ih)
        sx = s
        sy = s

    cur_c = Vector((0.5 * (min_u + max_u), 0.5 * (min_v + max_v)))
    if mode == "TILE_STRIP":
        # Anchor strip cleanly at trim's start edge (u0 for horizontal, v0 for vertical) and center cross-axis!
        is_horiz_strip = (fit_axis == "HORIZONTAL") or (fit_axis == "AUTO" and tw >= th)
        if is_horiz_strip:
            new_half_w = 0.5 * iw * sx
            target_c = Vector((u0 + new_half_w, tc_v))
        else:
            new_half_h = 0.5 * ih * sy
            target_c = Vector((tc_u, v0 + new_half_h))
    else:
        target_c = Vector((tc_u, tc_v))

    delta = target_c - cur_c
    uv_utils.transform_island_uv(
        island_faces, uv_layer, cur_c, scale_x=sx, scale_y=sy, translate=(delta.x, delta.y)
    )
    return need_rot90, mode


def _score_island_trim_match(iw, ih, island_world_area, trim, props, eff_tex):
    """
    Compute lower-is-better Auto Hotspot match score between an island and a trim region:
      1. Aspect ratio similarity (with 0° vs 90° testing when `trim_allow_rotate` is ON).
      2. World surface area vs trim UV area at target Texel Density (when `trim_hotspot_world_scale` is ON).
      3. Tiling strip specialization bonus when `trim.allow_tile` is True on elongated strips.
    """
    u0, v0, u1, v1 = _effective_trim_inner_bounds(trim, props)
    tw = max(u1 - u0, 1e-6)
    th = max(v1 - v0, 1e-6)
    trim_area = tw * th
    t_asp = tw / th
    i_asp = max(iw, 1e-6) / max(ih, 1e-6)

    allow_rot = bool(getattr(props, "trim_allow_rotate", True))
    fit_axis = getattr(trim, "fit_axis", "AUTO")
    allow_tile = bool(getattr(trim, "allow_tile", False))

    if fit_axis == "HORIZONTAL":
        eff_i_asp = max(i_asp, 1.0 / i_asp)
        asp_err = abs(math.log(eff_i_asp / t_asp))
    elif fit_axis == "VERTICAL":
        eff_i_asp = min(i_asp, 1.0 / i_asp)
        asp_err = abs(math.log(eff_i_asp / t_asp))
    elif allow_rot:
        asp_err = min(abs(math.log(i_asp / t_asp)), abs(math.log((1.0 / i_asp) / t_asp)))
    else:
        asp_err = abs(math.log(i_asp / t_asp))

    # For a tiling strip trim, an elongated island matching the strip orientation should NOT be penalized for being longer!
    is_elongated = max(i_asp, 1.0 / i_asp) >= 2.2
    trim_is_strip = max(t_asp, 1.0 / t_asp) >= 2.0
    if allow_tile and is_elongated and trim_is_strip:
        asp_err *= 0.25

    area_err = 0.0
    if bool(getattr(props, "trim_hotspot_world_scale", True)) and island_world_area > 1e-10:
        td = max(1.0, float(getattr(props, "texel_density", 512.0)))
        uv_per_m = td / max(eff_tex, 64.0)
        desired_uv_area = max(1e-8, island_world_area * (uv_per_m * uv_per_m))
        if allow_tile and trim_is_strip:
            # Match cross-axis strip width in world space rather than total area!
            isl_short_uv = math.sqrt(desired_uv_area / max(i_asp, 1.0 / i_asp))
            trim_short_uv = min(tw, th)
            area_err = abs(math.log(max(isl_short_uv, 1e-6) / max(trim_short_uv, 1e-6))) * 0.55
        else:
            area_err = abs(math.log(desired_uv_area / max(trim_area, 1e-8))) * 0.45

    return asp_err + area_err


class BETTERUV_UL_trim_regions(UIList):
    """Compact scrollable list of Trim Sheet regions"""
    bl_idname = "BETTERUV_UL_trim_regions"

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        props = getattr(getattr(context, "scene", None), "better_uv", None)
        u0, v0, u1, v1 = _normalized_trim_bounds(item)
        if props is not None:
            tex_w, tex_h = uv_utils.get_texture_dimensions(props)
            dim_txt = f"{int(round((u1 - u0) * tex_w))}x{int(round((v1 - v0) * tex_h))}"
        else:
            dim_txt = f"{(u1 - u0):.2f}x{(v1 - v0):.2f}"

        row = layout.row(align=True)
        sub_c = row.row(align=True)
        sub_c.scale_x = 0.30
        sub_c.prop(item, "color", text="")
        row.prop(item, "name", text="", emboss=False)
        if item.allow_tile:
            row.label(text="", icon="MOD_ARRAY")
        sub_d = row.row(align=True)
        sub_d.alignment = "RIGHT"
        sub_d.label(text=dim_txt)


class BETTERUV_OT_toggle_trim_overlay(Operator):
    """Toggle the Trim Sheet visual overlay in all UV Editors"""
    bl_idname = "better_uv.toggle_trim_overlay"
    bl_label = "Trim Overlay"
    bl_options = {"REGISTER"}

    def execute(self, context):
        if TRIM_OVERLAY_STATE.active:
            disable_trim_overlay(context)
            self.report({"INFO"}, "Trim Sheet overlay OFF.")
            return {"FINISHED"}
        props = context.scene.better_uv
        if len(props.trim_regions) == 0:
            self.report({"WARNING"}, "Add or generate Trim Sheet regions first.")
            return {"CANCELLED"}
        enable_trim_overlay(context)
        self.report({"INFO"}, f"Trim Sheet overlay ON ({len(props.trim_regions)} region(s)).")
        return {"FINISHED"}


class BETTERUV_OT_trim_add(Operator):
    """Add a new Trim Sheet region on the 0-1 UV tile"""
    bl_idname = "better_uv.trim_add"
    bl_label = "Add Trim"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.better_uv
        idx = len(props.trim_regions)
        item = props.trim_regions.add()
        item.name = f"Trim {idx + 1:02d}"
        item.color = _next_trim_color(idx)
        # Stack new default strips neatly down the 0-1 tile
        band_h = 0.25
        slot = idx % 4
        item.u_min = 0.0
        item.u_max = 1.0
        item.v_max = 1.0 - slot * band_h
        item.v_min = max(0.0, item.v_max - band_h)
        props.trim_active_index = idx
        enable_trim_overlay(context)
        self.report({"INFO"}, f"Added {item.name}.")
        return {"FINISHED"}


class BETTERUV_OT_trim_from_uv(Operator):
    """Create a Trim Sheet region from the bounding box of the selected UV islands/faces"""
    bl_idname = "better_uv.trim_from_uv"
    bl_label = "Trim from Selection"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return getattr(context, "mode", None) == "EDIT_MESH" and not uv_utils.is_modal_busy()

    def execute(self, context):
        sync = uv_utils.is_uv_sync(context)
        objs = uv_utils.get_edit_mesh_objects(context)
        if not objs:
            self.report({"WARNING"}, "No mesh in Edit Mode.")
            return {"CANCELLED"}

        bm_refs, target_islands = uv_utils.collect_target_islands_multi(objs, sync, fallback_to_all=False)
        if not target_islands:
            bm_refs.clear()
            self.report({"WARNING"}, "Select UV faces or an island first to capture a Trim region.")
            return {"CANCELLED"}

        min_u = float("inf")
        min_v = float("inf")
        max_u = float("-inf")
        max_v = float("-inf")
        for _, uv_layer, isl in target_islands:
            u0, v0, u1, v1 = uv_utils.island_uv_bounds(isl, uv_layer)
            min_u = min(min_u, u0)
            min_v = min(min_v, v0)
            max_u = max(max_u, u1)
            max_v = max(max_v, v1)
        bm_refs.clear()

        u0 = max(0.0, min(1.0, min_u))
        v0 = max(0.0, min(1.0, min_v))
        u1 = max(0.0, min(1.0, max_u))
        v1 = max(0.0, min(1.0, max_v))
        if (u1 - u0) < 1e-4 or (v1 - v0) < 1e-4:
            self.report({"WARNING"}, "Selected UV region has zero area inside 0-1.")
            return {"CANCELLED"}

        props = context.scene.better_uv
        idx = len(props.trim_regions)
        item = props.trim_regions.add()
        item.name = f"Trim {idx + 1:02d}"
        item.u_min = u0
        item.v_min = v0
        item.u_max = u1
        item.v_max = v1
        item.color = _next_trim_color(idx)
        asp = (u1 - u0) / max(v1 - v0, 1e-6)
        if asp >= 2.5:
            item.fit_axis = "HORIZONTAL"
            item.allow_tile = True
        elif asp <= 0.4:
            item.fit_axis = "VERTICAL"
            item.allow_tile = True
        props.trim_active_index = idx
        enable_trim_overlay(context)
        self.report({"INFO"}, f"Captured {item.name} ({u0:.3f},{v0:.3f}) - ({u1:.3f},{v1:.3f}).")
        return {"FINISHED"}


class BETTERUV_OT_trim_generate_grid(Operator):
    """Generate a quick Trim Sheet layout (Mixed Trim Sheet, Horizontal Strips, or Custom Cols x Rows Grid)"""
    bl_idname = "better_uv.trim_generate_grid"
    bl_label = "Generate Trim Layout"
    bl_options = {"REGISTER", "UNDO"}

    preset: bpy.props.EnumProperty(
        name="Layout",
        items=[
            ("MIXED_TRIM", "Mixed Trim", "Classic environment art sheet: 2 top strips, 2 mid panels, 4 bottom detail squares"),
            ("STRIPS_4", "4 Strips", "4 horizontal tiling trim bands across 0-1"),
            ("GRID", "Custom Grid", "Uniform Cols x Rows grid of panels"),
        ],
        default="MIXED_TRIM",
    )

    @classmethod
    def description(cls, context, properties):
        _desc = {
            "MIXED_TRIM": "Generate a mixed trim sheet layout with top strips, middle panels, and bottom detail squares.",
            "STRIPS_4": "Generate 4 horizontal tiling trim bands across the 0-1 UV tile.",
            "GRID": "Generate a uniform grid of trim panels using the Columns and Rows settings.",
        }
        return _desc.get(getattr(properties, "preset", "MIXED_TRIM"), "Generate a quick Trim Sheet layout.")

    def execute(self, context):
        props = context.scene.better_uv
        props.trim_regions.clear()

        specs = []  # (name, u0, v0, u1, v1, fit_axis, allow_tile)
        if self.preset == "MIXED_TRIM":
            specs = [
                ("Top Strip Thin", 0.0, 0.875, 1.0, 1.0, "HORIZONTAL", True),
                ("Top Strip Wide", 0.0, 0.70, 1.0, 0.875, "HORIZONTAL", True),
                ("Mid Strip", 0.0, 0.55, 1.0, 0.70, "HORIZONTAL", True),
                ("Panel Large L", 0.0, 0.20, 0.50, 0.55, "AUTO", False),
                ("Panel Large R", 0.50, 0.20, 1.0, 0.55, "AUTO", False),
                ("Detail Sq 1", 0.0, 0.0, 0.25, 0.20, "AUTO", False),
                ("Detail Sq 2", 0.25, 0.0, 0.50, 0.20, "AUTO", False),
                ("Detail Sq 3", 0.50, 0.0, 0.75, 0.20, "AUTO", False),
                ("Detail Sq 4", 0.75, 0.0, 1.0, 0.20, "AUTO", False),
            ]
        elif self.preset == "STRIPS_4":
            for r in range(4):
                v1 = 1.0 - r * 0.25
                v0 = v1 - 0.25
                specs.append((f"Strip {r + 1:02d}", 0.0, v0, 1.0, v1, "HORIZONTAL", True))
        else:
            cols = max(1, int(getattr(props, "trim_grid_cols", 2)))
            rows = max(1, int(getattr(props, "trim_grid_rows", 4)))
            cw = 1.0 / cols
            ch = 1.0 / rows
            idx = 1
            for r in range(rows):
                v1 = 1.0 - r * ch
                v0 = max(0.0, v1 - ch)
                for c in range(cols):
                    u0 = c * cw
                    u1 = min(1.0, u0 + cw)
                    asp = cw / max(ch, 1e-6)
                    is_h_strip = (cols == 1 and asp >= 2.0)
                    is_v_strip = (rows == 1 and asp <= 0.5)
                    f_ax = "HORIZONTAL" if is_h_strip else ("VERTICAL" if is_v_strip else "AUTO")
                    specs.append((f"Trim {idx:02d}", u0, v0, u1, v1, f_ax, is_h_strip or is_v_strip))
                    idx += 1

        for idx, (name, u0, v0, u1, v1, f_ax, tile) in enumerate(specs):
            it = props.trim_regions.add()
            it.name = name
            it.u_min = u0
            it.v_min = v0
            it.u_max = u1
            it.v_max = v1
            it.color = _next_trim_color(idx)
            it.fit_axis = f_ax
            it.allow_tile = tile

        props.trim_active_index = 0
        enable_trim_overlay(context)
        self.report({"INFO"}, f"Generated {len(specs)} Trim Sheet region(s).")
        return {"FINISHED"}


class BETTERUV_OT_trim_remove(Operator):
    """Remove the active Trim Sheet region"""
    bl_idname = "better_uv.trim_remove"
    bl_label = "Remove Trim"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.better_uv
        n = len(props.trim_regions)
        if n == 0:
            return {"CANCELLED"}
        idx = max(0, min(n - 1, int(props.trim_active_index)))
        props.trim_regions.remove(idx)
        props.trim_active_index = max(0, min(len(props.trim_regions) - 1, idx))
        if len(props.trim_regions) == 0 and TRIM_OVERLAY_STATE.active:
            disable_trim_overlay(context)
        else:
            redraw_uv_editors(context)
        return {"FINISHED"}


class BETTERUV_OT_trim_clear(Operator):
    """Clear all Trim Sheet regions"""
    bl_idname = "better_uv.trim_clear"
    bl_label = "Clear Trims"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.better_uv
        props.trim_regions.clear()
        props.trim_active_index = 0
        if TRIM_OVERLAY_STATE.active:
            disable_trim_overlay(context)
        self.report({"INFO"}, "Cleared all Trim Sheet regions.")
        return {"FINISHED"}


class BETTERUV_OT_fit_to_trim(Operator):
    """Fit selected UV islands cleanly into the active Trim Sheet region"""
    bl_idname = "better_uv.fit_to_trim"
    bl_label = "Fit to Trim"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        props = getattr(getattr(context, "scene", None), "better_uv", None)
        return (
            getattr(context, "mode", None) == "EDIT_MESH"
            and props is not None
            and len(props.trim_regions) > 0
            and not uv_utils.is_modal_busy()
        )

    def execute(self, context):
        props = context.scene.better_uv
        n = len(props.trim_regions)
        if n == 0:
            self.report({"WARNING"}, "Create at least one Trim region first.")
            return {"CANCELLED"}
        idx = max(0, min(n - 1, int(props.trim_active_index)))
        trim = props.trim_regions[idx]

        sync = uv_utils.is_uv_sync(context)
        objs = uv_utils.get_edit_mesh_objects(context)
        if not objs:
            self.report({"WARNING"}, "No mesh in Edit Mode.")
            return {"CANCELLED"}

        bm_refs, target_islands = uv_utils.collect_target_islands_multi(objs, sync, fallback_to_all=True)
        if not target_islands:
            bm_refs.clear()
            self.report({"WARNING"}, "No UV islands found.")
            return {"CANCELLED"}

        updated_objs = set()
        fitted = 0
        for obj, uv_layer, isl in target_islands:
            _fit_island_into_trim(isl, uv_layer, obj.matrix_world, trim, props)
            updated_objs.add(obj)
            fitted += 1

        for obj in updated_objs:
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        bm_refs.clear()

        ops_check.refresh_active_overlays(context)
        redraw_uv_editors(context)
        self.report({"INFO"}, f"Fitted {fitted} UV island(s) into '{trim.name}'.")
        return {"FINISHED"}


class BETTERUV_OT_auto_hotspot(Operator):
    """Automatically match every selected UV island to its best-fitting Trim Sheet region by aspect ratio and world area"""
    bl_idname = "better_uv.auto_hotspot"
    bl_label = "Auto Hotspot"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        props = getattr(getattr(context, "scene", None), "better_uv", None)
        return (
            getattr(context, "mode", None) == "EDIT_MESH"
            and props is not None
            and len(props.trim_regions) > 0
            and not uv_utils.is_modal_busy()
        )

    def execute(self, context):
        props = context.scene.better_uv
        trims = list(props.trim_regions)
        if not trims:
            self.report({"WARNING"}, "Create or generate Trim Sheet regions first.")
            return {"CANCELLED"}

        sync = uv_utils.is_uv_sync(context)
        objs = uv_utils.get_edit_mesh_objects(context)
        if not objs:
            self.report({"WARNING"}, "No mesh in Edit Mode.")
            return {"CANCELLED"}

        tex_w, tex_h = uv_utils.get_texture_dimensions(props)
        eff_tex = math.sqrt(float(tex_w) * float(tex_h))

        bm_refs, target_islands = uv_utils.collect_target_islands_multi(objs, sync, fallback_to_all=True)
        if not target_islands:
            bm_refs.clear()
            self.report({"WARNING"}, "No UV islands found.")
            return {"CANCELLED"}

        updated_objs = set()
        mapped = 0
        used_trims = set()

        for obj, uv_layer, isl in target_islands:
            # Straighten H/V first so aspect ratio reflects the island's true rectangular envelope
            ang = uv_utils.dominant_hv_angle_for_island(isl, uv_layer)
            if abs(ang) > 1e-4:
                c = uv_utils.island_uv_center(isl, uv_layer)
                uv_utils.transform_island_uv(isl, uv_layer, c, angle=ang)
            min_u, min_v, max_u, max_v = uv_utils.island_uv_bounds(isl, uv_layer)
            iw = max(max_u - min_u, 1e-6)
            ih = max(max_v - min_v, 1e-6)
            w_area = uv_utils.island_world_area(isl, obj.matrix_world)

            best_trim = None
            best_score = float("inf")
            for trim in trims:
                u0, v0, u1, v1 = _normalized_trim_bounds(trim)
                if (u1 - u0) < 1e-5 or (v1 - v0) < 1e-5:
                    continue
                sc = _score_island_trim_match(iw, ih, w_area, trim, props, eff_tex)
                if sc < best_score:
                    best_score = sc
                    best_trim = trim

            if best_trim is None:
                continue

            _fit_island_into_trim(isl, uv_layer, obj.matrix_world, best_trim, props, pre_straightened=True)
            updated_objs.add(obj)
            used_trims.add(best_trim.name)
            mapped += 1

        for obj in updated_objs:
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        bm_refs.clear()

        ops_check.refresh_active_overlays(context)
        redraw_uv_editors(context)
        self.report({"INFO"}, f"Auto Hotspot mapped {mapped} island(s) across {len(used_trims)} trim region(s).")
        return {"FINISHED"}


CLASSES = (
    BETTERUV_UL_trim_regions,
    BETTERUV_OT_toggle_trim_overlay,
    BETTERUV_OT_trim_add,
    BETTERUV_OT_trim_from_uv,
    BETTERUV_OT_trim_generate_grid,
    BETTERUV_OT_trim_remove,
    BETTERUV_OT_trim_clear,
    BETTERUV_OT_fit_to_trim,
    BETTERUV_OT_auto_hotspot,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    disable_trim_overlay(None)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

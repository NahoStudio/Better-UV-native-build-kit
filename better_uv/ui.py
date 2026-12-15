# Better UV - Blender 5.0+ Add-on
# Copyright (c) 2026 Naho Studio. All rights reserved.

import bpy
from bpy.types import Panel

from . import ops_brush_unwrap, ops_check, ops_pack, ops_trim, ops_unwrap, ops_uv_hover, pack_native, uv_utils


class BETTERUV_OT_cancel_progress(bpy.types.Operator):
    """Cancel the currently running Better UV operation and restore original UVs"""
    bl_idname = "better_uv.cancel_progress"
    bl_label = "Cancel Operation"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        st = uv_utils.PROGRESS_STATE
        return bool(st.active and st.cancellable)

    def execute(self, context):
        uv_utils.PROGRESS_STATE.cancel_requested = True
        return {"FINISHED"}


def _draw_progress_bar(layout):
    st = uv_utils.PROGRESS_STATE
    if not st.active:
        return False
    pct = int(max(0.0, min(1.0, st.factor)) * 100.0)
    box = layout.box()
    hdr = box.row(align=True)
    hdr.label(text=st.title or "Better UV", icon="TIME")
    if st.cancellable:
        hdr.operator("better_uv.cancel_progress", text="", icon="X")
    bar_text = f"{pct}%  {st.stage}" if st.stage else f"{pct}%"
    if hasattr(box, "progress"):
        box.progress(factor=st.factor, type="BAR", text=bar_text)
    else:
        box.label(text=bar_text)
    return True


def _draw_top_toolbar(layout, props, busy):
    row = layout.row(align=True)
    row.enabled = not busy
    lbl = getattr(props, "active_preset_name", "Presets") or "Presets"
    row.menu("BETTERUV_MT_presets", text=lbl, icon="PRESET")
    row.operator("better_uv.save_custom_preset", text="", icon="ADD")
    row.operator("better_uv.call_pie_menu", text="", icon="MOD_MULTIRES")


def _draw_unwrap_section(layout, props, packing, brushing):
    box = layout.box()
    box.label(text="Unwrap & Rectify", icon="UV_DATA")
    col = box.column(align=True)

    if brushing:
        st = ops_brush_unwrap.BRUSH_STATE
        mode = st.mode

        mode_row = col.row(align=True)
        op_ms = mode_row.operator(
            "better_uv.brush_unwrap_action",
            text="Select",
            icon="FACESEL",
            depress=(mode == "SELECT"),
        )
        op_ms.action = "MODE_SELECT"
        op_me = mode_row.operator(
            "better_uv.brush_unwrap_action",
            text="Edges",
            icon="EDGESEL",
            depress=(mode == "EDGES"),
        )
        op_me.action = "MODE_EDGES"

        info = col.box()
        if mode == "EDGES":
            irow = info.row(align=True)
            irow.label(
                text=f"Inside: {st.enclosed_face_count} faces  |  Islands: {st.accepted_count}",
                icon="EDGESEL",
            )
            if st.accepted_count > 0:
                op_cl = irow.operator("better_uv.brush_unwrap_action", text="", icon="LOOP_BACK", emboss=True)
                op_cl.action = "CLEAR_ISLANDS"
            row = col.row(align=True)
            row.scale_y = 1.35
            op_mk = row.operator("better_uv.brush_unwrap_action", text="Create Island (Enter / U)", icon="UV_ISLANDSEL")
            op_mk.action = "CREATE_ISLAND"
            if st.enclosed_alt_count >= 2 or st.can_flip_last:
                op_fl = row.operator("better_uv.brush_unwrap_action", text="", icon="ARROW_LEFTRIGHT")
                op_fl.action = "FLIP_SIDE"
            row_open = col.row(align=True)
            row_open.scale_y = 1.2
            op_oc = row_open.operator("better_uv.brush_unwrap_action", text="Unwrap Open Cut", icon="MOD_UVPROJECT")
            op_oc.action = "UNWRAP_OPEN_CUT"
            op_is = row_open.operator("better_uv.brush_unwrap_action", text="Import Seams", icon="IMPORT")
            op_is.action = "IMPORT_SEAMS"
        else:
            irow = info.row(align=True)
            irow.label(text=f"Selected: {st.selected_face_count} faces  |  Islands: {st.accepted_count}", icon="FACESEL")
            if st.accepted_count > 0:
                op_cl = irow.operator("better_uv.brush_unwrap_action", text="", icon="LOOP_BACK", emboss=True)
                op_cl.action = "CLEAR_ISLANDS"
            row = col.row(align=True)
            row.scale_y = 1.35
            op_mk = row.operator("better_uv.brush_unwrap_action", text="Create Island (Enter / U)", icon="UV_ISLANDSEL")
            op_mk.action = "CREATE_ISLAND"

        sym_split = col.split(factor=0.56, align=True)
        op_sym = sym_split.operator(
            "better_uv.brush_unwrap_action",
            text="Symmetrize",
            icon="MOD_MIRROR",
            depress=st.symmetrize_live,
        )
        op_sym.action = "TOGGLE_SYMMETRY"
        ax_row = sym_split.row(align=True)
        ax_row.prop(props, "symmetrize_axis", expand=True)

        row = col.row(align=True)
        row.scale_y = 1.35
        op_all = row.operator("better_uv.brush_unwrap_action", text="Accept All & Exit", icon="FILE_TICK")
        op_all.action = "ACCEPT_ALL"
        return

    col.enabled = not packing

    sp_su = col.split(factor=0.54, align=True)
    sp_su.scale_y = 1.35
    sp_su.operator("better_uv.smart_unwrap", text="Smart Unwrap", icon="MOD_UVPROJECT")
    su_opts = sp_su.row(align=True)
    su_opts.prop(props, "unwrap_ao_seams", text="AO", icon="SHADING_RENDERED", toggle=True)
    su_opts.prop(props, "unwrap_cut_internal", text="Int", icon="CLIPUV_HLT", toggle=True)

    cycle_lbl = ops_unwrap.get_unwrap_cycle_label()
    if cycle_lbl:
        c_row = col.row(align=True)
        c_row.scale_y = 0.90
        c_row.label(text=cycle_lbl, icon="INFO")
        c_row.operator("better_uv.reset_unwrap_cycle", text="", icon="LOOP_BACK")

    zone_row = col.row(align=True)
    op_zp = zone_row.operator("better_uv.mark_seam_zone", text="Protect", icon="LOCKED")
    op_zp.zone = "PROTECT"
    op_za = zone_row.operator("better_uv.mark_seam_zone", text="Attract", icon="SNAP_ON")
    op_za.zone = "ATTRACT"
    op_zc = zone_row.operator("better_uv.mark_seam_zone", text="", icon="X")
    op_zc.zone = "CLEAR"
    ctrl_on = ops_unwrap.is_control_overlay_active()
    zone_row.operator("better_uv.toggle_control_overlay", text="", icon="HIDE_OFF" if ctrl_on else "HIDE_ON", depress=ctrl_on)

    row = col.row(align=True)
    row.scale_y = 1.25
    op_sel = row.operator("better_uv.brush_unwrap", text="Select", icon="FACESEL")
    op_sel.start_mode = "SELECT"
    op_edg = row.operator("better_uv.brush_unwrap", text="Edges", icon="EDGESEL")
    op_edg.start_mode = "EDGES"

    col.separator(factor=0.45)
    row = col.row(align=True)
    row.scale_y = 1.2
    op_fq = row.operator("better_uv.auto_follow_quads", text="Follow Quads", icon="UV_ISLANDSEL")
    op_fq.exclude_circular = False
    op_fq_nc = row.operator("better_uv.auto_follow_quads", text="No Circles", icon="MESH_CIRCLE")
    op_fq_nc.exclude_circular = True
    row = col.row(align=True)
    op_st = row.operator("better_uv.straighten_edges", text="Straighten", icon="EDGESEL")
    op_st.relax_neighbors = False
    op_str = row.operator("better_uv.straighten_edges", text="Straighten & Relax", icon="MOD_SMOOTH")
    op_str.relax_neighbors = True
    col.operator("better_uv.stitch_weld", text="Stitch / Weld", icon="AUTOMERGE_ON")
    row = col.row(align=True)
    row.scale_y = 1.15
    row.operator("better_uv.minimize_stretch", text="Min Stretch", icon="FULLSCREEN_EXIT")
    row.operator("better_uv.uv_relax", text="Relax", icon="MOD_SMOOTH")
    row = col.row(align=True)
    op_bp = row.operator("better_uv.local_res_boost", text="Boost Res +", icon="ADD")
    op_bp.factor = 1.40
    op_bm = row.operator("better_uv.local_res_boost", text="Reduce Res -", icon="REMOVE")
    op_bm.factor = 0.70
    row = col.row(align=True)
    op_pin = row.operator("better_uv.pin_uvs", text="Pin", icon="PINNED")
    op_pin.clear = False
    op_unpin = row.operator("better_uv.pin_uvs", text="Unpin", icon="UNPINNED")
    op_unpin.clear = True
    row = col.row(align=True)
    row.operator("better_uv.seams_from_islands", text="Seams from UVs", icon="MOD_EDGESPLIT")
    row.operator("better_uv.clear_seams", text="Clear Seams", icon="X")


def _draw_scale_orient_section(layout, props, packing, show_density=True):
    box = layout.box()
    box.label(text="Scale & Orient", icon="FULLSCREEN_ENTER")
    col = box.column(align=True)
    col.enabled = not packing

    row = col.row(align=True)
    row.scale_y = 1.2
    row.operator("better_uv.average_scale", text="Better Average Scale", icon="CON_SIZELIKE")

    if show_density:
        row = col.row(align=True)
        row.prop(props, "texture_size", text="Map")
        row.prop(props, "texture_aspect", text="")
        row = col.row(align=True)
        row.prop(props, "texel_density", text="px/m")
        row = col.row(align=True)
        row.operator("better_uv.get_texel_density", text="Get", icon="EYEDROPPER")
        row.operator("better_uv.set_texel_density", text="Set", icon="CHECKMARK")

    col.separator(factor=0.45)
    row = col.row(align=True)
    op = row.operator("better_uv.orient_islands", text="Auto", icon="ORIENTATION_LOCAL")
    op.mode = "AUTO"
    op = row.operator("better_uv.orient_islands", text="H")
    op.mode = "HORIZONTAL"
    op = row.operator("better_uv.orient_islands", text="V")
    op.mode = "VERTICAL"
    op = row.operator("better_uv.orient_islands", text="World Up", icon="ORIENTATION_GLOBAL")
    op.mode = "WORLD_UP"

    col.separator(factor=0.35)
    row = col.row(align=True)
    row.operator("better_uv.stack_similar", text="Stack Similar", icon="DUPLICATE")
    row.operator("better_uv.symmetrize_uvs", text="Symmetrize UV", icon="MOD_MIRROR")
    sym_split = col.split(factor=0.56, align=True)
    sym_split.operator("better_uv.symmetrize_selection", text="Symmetrize Sel", icon="RESTRICT_SELECT_OFF")
    ax_row = sym_split.row(align=True)
    ax_row.prop(props, "symmetrize_axis", expand=True)


def _draw_pack_section(layout, props, packing, brushing=False):
    box = layout.box()
    hdr = box.row(align=True)
    hdr.enabled = not brushing
    hdr.label(text="Pack Islands", icon="PACKAGE")
    hdr.operator("better_uv.measure_coverage", text=f"{props.uv_coverage:.1f}%", icon="FILE_REFRESH")

    col = box.column(align=True)
    if brushing:
        col.enabled = False
    if packing:
        st = ops_pack.PACK_STATE
        info = col.box()
        eng_tag = getattr(st, "engine_label", "")
        eng_suffix = f"  [{eng_tag}]" if eng_tag else ""
        info.label(text=f"Optimizing... Pass {st.iteration}{eng_suffix}", icon="TIME")
        info.label(text=f"Coverage: {st.best_coverage:.2f}% ({st.improvements}x better)")
        if st.capped_by_strip:
            info.label(text="Long strip limits scale (run Smart Unwrap)", icon="INFO")
        row = col.row(align=True)
        row.scale_y = 1.4
        op_ok = row.operator("better_uv.smart_pack_finish", text="Apply Pack", icon="CHECKMARK")
        op_ok.apply = True
        op_no = row.operator("better_uv.smart_pack_finish", text="Cancel", icon="X")
        op_no.apply = False
    else:
        row = col.row(align=True)
        row.scale_y = 1.35
        row.operator("better_uv.smart_pack", text="Start Smart Pack", icon="PLAY")
        row.operator("better_uv.quick_pack", text="Quick", icon="FF")

        col.separator(factor=0.35)
        pm_row = col.row(align=True)
        pm_row.prop(props, "pack_mode", expand=True)
        if props.pack_mode != "TO_FREE":
            col.prop(props, "pack_udim_tiles", text="UDIM Tiles")
        m_split = col.split(factor=0.66, align=True)
        if props.pack_margin_unit == "PX":
            m_split.prop(props, "pack_margin_px", text="Margin")
        else:
            m_split.prop(props, "pack_margin", text="Margin")
        u_row = m_split.row(align=True)
        u_row.prop(props, "pack_margin_unit", expand=True)
        row = col.row(align=True)
        row.prop(props, "pack_rotate", text="Rotate UVs", toggle=True)
        if props.pack_rotate:
            step_sub = row.row(align=True)
            step_sub.scale_x = 0.65
            step_sub.prop(props, "pack_rot_step", text="")
        row.prop(props, "pack_keep_scale", text="Keep Scale", toggle=True)
        row2 = col.row(align=True)
        row2.prop(props, "pack_keep_stacked", text="Keep Stacked", toggle=True)
        row2.prop(props, "pack_pixel_snap", text="Pixel Snap", toggle=True)
        row3 = col.row(align=True)
        row3.prop(props, "pack_exact_shape", text="Exact Shape", toggle=True)
        boost_sub = row3.row(align=True)
        boost_sub.enabled = (not props.pack_keep_scale) and (props.pack_mode != "TO_FREE") and (props.pack_udim_tiles == 1)
        boost_sub.prop(props, "pack_boost_small", text="Boost Small", toggle=True)
        from . import properties as _buv_props
        _prefs_eng = _buv_props.get_addon_prefs()
        _eng_mode = getattr(_prefs_eng, "pack_engine", "AUTO") if _prefs_eng is not None else "AUTO"
        eng_row = col.row(align=True)
        eng_row.scale_y = 0.85
        eng_row.label(
            text=f"Engine: {pack_native.get_engine_status_label(_eng_mode)}",
            icon=("SHADERFX" if (pack_native.is_native_available() and _eng_mode != "PYTHON") else "INFO"),
        )


def _draw_trim_section(layout, props, busy, compact=False):
    box = layout.box()
    hdr = box.row(align=True)
    hdr.label(text="Trim Sheets", icon="GRID")
    ov_on = ops_trim.is_trim_overlay_active()
    hdr.operator(
        "better_uv.toggle_trim_overlay",
        text="Overlay",
        icon="HIDE_OFF" if ov_on else "HIDE_ON",
        depress=ov_on,
    )

    col = box.column(align=True)
    col.enabled = not busy

    if not compact:
        # Quick generators & capture
        gen_row = col.row(align=True)
        op_m = gen_row.operator("better_uv.trim_generate_grid", text="Mixed", icon="MOD_BUILD")
        op_m.preset = "MIXED_TRIM"
        op_s = gen_row.operator("better_uv.trim_generate_grid", text="4 Strips", icon="SEQ_STRIP_DUPLICATE")
        op_s.preset = "STRIPS_4"
        op_g = gen_row.operator("better_uv.trim_generate_grid", text="Grid", icon="MESH_GRID")
        op_g.preset = "GRID"

        gr_row = col.row(align=True)
        gr_row.prop(props, "trim_grid_cols", text="Cols")
        gr_row.prop(props, "trim_grid_rows", text="Rows")
        gr_row.operator("better_uv.trim_from_uv", text="From UV", icon="EYEDROPPER")

        # Trim regions list + add/remove/clear controls
        list_row = col.row(align=True)
        list_row.template_list(
            "BETTERUV_UL_trim_regions", "", props, "trim_regions", props, "trim_active_index", rows=3
        )
        side = list_row.column(align=True)
        side.operator("better_uv.trim_add", text="", icon="ADD")
        side.operator("better_uv.trim_remove", text="", icon="REMOVE")
        side.operator("better_uv.trim_clear", text="", icon="TRASH")

        # Active trim coordinates & options
        n_trims = len(props.trim_regions)
        if n_trims > 0:
            idx = max(0, min(n_trims - 1, int(props.trim_active_index)))
            tr = props.trim_regions[idx]
            r_u = col.row(align=True)
            r_u.prop(tr, "u_min", text="U0")
            r_u.prop(tr, "u_max", text="U1")
            r_v = col.row(align=True)
            r_v.prop(tr, "v_min", text="V0")
            r_v.prop(tr, "v_max", text="V1")
            r_opt = col.row(align=True)
            r_opt.prop(tr, "fit_axis", text="")
            r_opt.prop(tr, "allow_tile", text="Tile Strip", toggle=True)

    # Fit to Trim & Auto Hotspot actions
    col.separator(factor=0.35)
    act_row = col.row(align=True)
    act_row.scale_y = 1.25
    act_row.operator("better_uv.fit_to_trim", text="Fit to Trim", icon="FULLSCREEN_EXIT")
    act_row.operator("better_uv.auto_hotspot", text="Auto Hotspot", icon="AUTO")

    mode_row = col.row(align=True)
    mode_row.prop(props, "trim_fit_mode", expand=True)
    opt_row = col.row(align=True)
    opt_row.prop(props, "trim_padding_px", text="Margin px")
    opt_row.prop(props, "trim_allow_rotate", text="Rot 90°", toggle=True)
    if not compact:
        col.prop(props, "trim_hotspot_world_scale", text="Hotspot World Scale", toggle=True)


def _draw_check_section(context, layout, props, packing, brushing=False, show_inspector=True):
    box = layout.box()
    box.label(text="Check", icon="VIEWZOOM")
    col = box.column(align=True)

    checker_on = ops_check.is_checker_active(context)
    row = col.row(align=True)
    row.enabled = not (packing or brushing)
    row.operator(
        "better_uv.toggle_checker",
        text="Restore Materials" if checker_on else "UV Checker",
        icon="CHECKBOX_HLT" if checker_on else "TEXTURE",
        depress=checker_on,
    )

    row = col.row(align=True)
    row.enabled = not packing
    row.prop(props, "checker_type", text="")
    row.prop(props, "checker_size", text="")

    col.separator(factor=0.35)
    stretch_on = ops_check.is_stretch_overlay_active(context)
    texel_on = ops_check.is_texel_map_active()
    ov_row = col.row(align=True)
    ov_row.enabled = not (packing or brushing)
    ov_row.operator(
        "better_uv.toggle_stretch_overlay",
        text="Stretch",
        icon="MOD_DISPLACE",
        depress=stretch_on,
    )
    ov_row.operator(
        "better_uv.toggle_texel_map",
        text="Texel Map",
        icon="COLOR",
        depress=texel_on,
    )
    if texel_on:
        ov_row.operator("better_uv.refresh_texel_map", text="", icon="FILE_REFRESH")

    if stretch_on:
        st_row = col.row(align=True)
        st_row.prop(props, "stretch_type", expand=True)

    if texel_on:
        tm = ops_check.TEXEL_MAP_STATE
        tex_w, tex_h = uv_utils.get_texture_dimensions(props)
        is_target_mode = (getattr(props, "texel_map_mode", "MEDIAN") == "TARGET")
        tbox = col.box()
        tcol = tbox.column(align=True)
        trow = tcol.row(align=True)
        trow.prop(props, "texel_map_mode", expand=True)
        if is_target_mode:
            tcol.prop(props, "texel_density", text="Target px/m")
            tcol.label(text=f"Ref (Target): {tm.ref_td:.0f} px/m  |  Map {tex_w}x{tex_h}")
        else:
            tcol.label(text=f"Ref (Median): {tm.ref_td:.0f} px/m  |  Map {tex_w}x{tex_h}")
        tcol.label(text=f"Min {tm.min_td:.0f}  |  Med {tm.med_td:.0f}  |  Max {tm.max_td:.0f} px/m")
        tcol.label(text="Blue: Low   |   Green: OK   |   Red: High")

    pad_on = ops_check.is_padding_overlay_active()
    hov_on = ops_uv_hover.is_uv_hover_active()
    ov2_row = col.row(align=True)
    ov2_row.enabled = not (packing or brushing)
    ov2_row.operator(
        "better_uv.toggle_padding_overlay",
        text="Padding",
        icon="MESH_GRID",
        depress=pad_on,
    )
    if pad_on:
        ov2_row.operator("better_uv.refresh_padding_overlay", text="", icon="FILE_REFRESH")
    if show_inspector:
        ov2_row.operator(
            "better_uv.uv_hover",
            text="Stop Hover" if hov_on else "UV Hover",
            icon="HAND",
            depress=hov_on,
        )

    if pad_on:
        ps = ops_check.PADDING_OVERLAY_STATE
        pbox = col.box()
        pcol = pbox.column(align=True)
        pcol.label(text=f"Bleed: {ps.margin_px_label}")
        if ps.tile_alert_count > 0:
            pcol.label(text=f"Tile Alerts: {ps.tile_alert_count} island(s) touch border!", icon="ERROR")
        else:
            pcol.label(text="Tile Borders: OK (0 violations)", icon="CHECKMARK")
        if ps.pad_collision_count > 0:
            pcol.label(text=f"Close Bleed Pairs: {ps.pad_collision_count}", icon="INFO")

    if show_inspector:
        col.separator(factor=0.35)
        row = col.row(align=True)
        row.enabled = not (packing or brushing)
        row.operator("better_uv.select_flipped", text="Flipped")
        row.operator("better_uv.select_overlaps", text="Overlaps")
        row.operator("better_uv.select_zero_area", text="Zero-Area")


class BETTERUV_PT_uv_main(Panel):
    """Better UV sidebar panel in the UV Editor"""
    bl_label = "Better UV"
    bl_idname = "BETTERUV_PT_uv_main"
    bl_space_type = "IMAGE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Better UV"

    def draw(self, context):
        layout = self.layout
        props = context.scene.better_uv
        prog_busy = _draw_progress_bar(layout)
        packing = ops_pack.PACK_STATE.running
        brushing = ops_brush_unwrap.BRUSH_STATE.running
        busy = packing or brushing or prog_busy

        _draw_top_toolbar(layout, props, busy)
        _draw_unwrap_section(layout, props, packing or prog_busy, brushing)
        _draw_scale_orient_section(layout, props, busy, show_density=True)
        _draw_pack_section(layout, props, packing, brushing or prog_busy)
        _draw_trim_section(layout, props, busy, compact=False)
        _draw_check_section(context, layout, props, packing or prog_busy, brushing=brushing, show_inspector=True)


class BETTERUV_PT_view3d_main(Panel):
    """Better UV sidebar panel in the 3D Viewport"""
    bl_label = "Better UV"
    bl_idname = "BETTERUV_PT_view3d_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Better UV"

    def draw(self, context):
        layout = self.layout
        props = context.scene.better_uv
        prog_busy = _draw_progress_bar(layout)
        packing = ops_pack.PACK_STATE.running
        brushing = ops_brush_unwrap.BRUSH_STATE.running
        busy = packing or brushing or prog_busy

        _draw_top_toolbar(layout, props, busy)
        _draw_unwrap_section(layout, props, packing or prog_busy, brushing)
        _draw_scale_orient_section(layout, props, busy, show_density=False)
        _draw_pack_section(layout, props, packing, brushing or prog_busy)
        if len(props.trim_regions) > 0:
            _draw_trim_section(layout, props, busy, compact=True)
        _draw_check_section(context, layout, props, packing or prog_busy, brushing=brushing, show_inspector=False)


CLASSES = (
    BETTERUV_OT_cancel_progress,
    BETTERUV_PT_uv_main,
    BETTERUV_PT_view3d_main,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    uv_utils.PROGRESS_STATE.reset()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

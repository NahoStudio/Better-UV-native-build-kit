# Better UV - Blender 5.0+ Extension
# Copyright (c) 2026 Naho Studio. All rights reserved.

import bpy
from bpy.types import Menu, Operator

from . import ops_brush_unwrap, ops_check, ops_pack, ops_uv_hover, uv_utils


_ADDON_KEYMAPS = []

_PIE_KEYMAP_SPECS = (
    ("UV Editor", "EMPTY", "UV Editor Pie Menu"),
    ("Mesh", "EMPTY", "3D Viewport (Edit Mode) Pie Menu"),
)


def iter_pie_keymap_entries(context):
    """Yield `(label, km, kmi)` for all registered Better UV Pie Menu keymap items."""
    wm = getattr(context, "window_manager", None) if context is not None else None
    kc = getattr(getattr(wm, "keyconfigs", None), "user", None) if wm is not None else None
    if kc is None:
        return
    for km_name, _, label in _PIE_KEYMAP_SPECS:
        km = kc.keymaps.get(km_name)
        if km is None:
            continue
        for kmi in km.keymap_items:
            if kmi.idname == "better_uv.call_pie_menu":
                yield label, km, kmi


class BETTERUV_MT_pie_menu(Menu):
    """Context-aware Better UV Pie Menu for UV Editor and 3D Viewport"""
    bl_idname = "BETTERUV_MT_pie_menu"
    bl_label = "Better UV"

    def draw(self, context):
        layout = self.layout
        pie = layout.menu_pie()
        space_type = getattr(getattr(context, "space_data", None), "type", "VIEW_3D")

        # 0. Continuous Smart Pack running -> only Apply / Cancel controls!
        if ops_pack.PACK_STATE.running:
            # West
            op_ok = pie.operator("better_uv.smart_pack_finish", text="Apply Pack", icon="CHECKMARK")
            op_ok.apply = True
            # East
            op_no = pie.operator("better_uv.smart_pack_finish", text="Cancel Pack", icon="X")
            op_no.apply = False
            return

        # 1. Interactive Select / Edges mode active -> show live sculpting/tracing actions!
        if ops_brush_unwrap.BRUSH_STATE.running:
            st = ops_brush_unwrap.BRUSH_STATE
            # West
            op_ms = pie.operator("better_uv.brush_unwrap_action", text="Select Mode", icon="FACESEL")
            op_ms.action = "MODE_SELECT"
            # East
            op_me = pie.operator("better_uv.brush_unwrap_action", text="Edges Mode", icon="EDGESEL")
            op_me.action = "MODE_EDGES"
            # South
            op_ex = pie.operator("better_uv.brush_unwrap_action", text="Accept All & Exit", icon="FILE_TICK")
            op_ex.action = "ACCEPT_ALL"
            # North
            op_mk = pie.operator("better_uv.brush_unwrap_action", text="Create Island", icon="UV_ISLANDSEL")
            op_mk.action = "CREATE_ISLAND"
            # North-West
            op_oc = pie.operator("better_uv.brush_unwrap_action", text="Unwrap Open Cut", icon="MOD_UVPROJECT")
            op_oc.action = "UNWRAP_OPEN_CUT"
            # North-East
            op_is = pie.operator("better_uv.brush_unwrap_action", text="Import Seams", icon="IMPORT")
            op_is.action = "IMPORT_SEAMS"
            # South-West
            sym_lbl = "Symmetry: ON" if st.symmetrize_live else "Symmetry: OFF"
            op_sym = pie.operator("better_uv.brush_unwrap_action", text=sym_lbl, icon="MOD_MIRROR")
            op_sym.action = "TOGGLE_SYMMETRY"
            # South-East
            op_fl = pie.operator("better_uv.brush_unwrap_action", text="Flip Side", icon="ARROW_LEFTRIGHT")
            op_fl.action = "FLIP_SIDE"
            return

        # 2. UV Editor Pie Menu
        if space_type == "IMAGE_EDITOR":
            # West
            pie.operator("better_uv.minimize_stretch", text="Min Stretch", icon="FULLSCREEN_EXIT")
            # East
            pie.operator("better_uv.uv_relax", text="Relax", icon="MOD_SMOOTH")
            # South
            pie.operator("better_uv.quick_pack", text="Quick Pack", icon="PACKAGE")
            # North
            pie.operator("better_uv.smart_unwrap", text="Smart Unwrap", icon="MOD_UVPROJECT")
            # North-West
            op_sr = pie.operator("better_uv.straighten_edges", text="Straighten & Relax", icon="EDGESEL")
            op_sr.relax_neighbors = True
            # North-East
            pie.operator("better_uv.stitch_weld", text="Stitch / Weld", icon="AUTOMERGE_ON")
            # South-West
            pie.operator("better_uv.average_scale", text="Average Scale", icon="CON_SIZELIKE")
            # South-East
            hov_on = ops_uv_hover.is_uv_hover_active()
            pie.operator("better_uv.uv_hover", text="Stop Hover" if hov_on else "UV Hover", icon="HAND")
            return

        # 3. 3D Viewport Pie Menu
        # West
        op_sel = pie.operator("better_uv.brush_unwrap", text="Select Mode", icon="FACESEL")
        op_sel.start_mode = "SELECT"
        # East
        op_edg = pie.operator("better_uv.brush_unwrap", text="Edges Mode", icon="EDGESEL")
        op_edg.start_mode = "EDGES"
        # South
        pie.operator("better_uv.quick_pack", text="Quick Pack", icon="PACKAGE")
        # North
        pie.operator("better_uv.smart_unwrap", text="Smart Unwrap", icon="MOD_UVPROJECT")
        # North-West
        op_zp = pie.operator("better_uv.mark_seam_zone", text="Protect Zone", icon="LOCKED")
        op_zp.zone = "PROTECT"
        # North-East
        op_za = pie.operator("better_uv.mark_seam_zone", text="Attract Zone", icon="SNAP_ON")
        op_za.zone = "ATTRACT"
        # South-West
        chk_on = ops_check.is_checker_active(context)
        pie.operator("better_uv.toggle_checker", text="Restore Mats" if chk_on else "UV Checker", icon="TEXTURE")
        # South-East
        tm_on = ops_check.is_texel_map_active()
        pie.operator("better_uv.toggle_texel_map", text="Texel Map OFF" if tm_on else "Texel Map", icon="COLOR")


class BETTERUV_OT_call_pie_menu(Operator):
    """Open the contextual Better UV Pie Menu (UV Editor & 3D Viewport)"""
    bl_idname = "better_uv.call_pie_menu"
    bl_label = "Better UV Pie Menu"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return getattr(context, "mode", None) == "EDIT_MESH" and not uv_utils.PROGRESS_STATE.active

    def execute(self, context):
        wm_ops = getattr(getattr(bpy, "ops", None), "wm", None)
        if wm_ops is not None and hasattr(wm_ops, "call_menu_pie"):
            wm_ops.call_menu_pie(name="BETTERUV_MT_pie_menu")
        return {"FINISHED"}


class BETTERUV_OT_reset_pie_keymaps(Operator):
    """Reset Better UV Pie Menu shortcuts to Alt + Right Click"""
    bl_idname = "better_uv.reset_pie_keymaps"
    bl_label = "Reset Shortcuts"
    bl_options = {"REGISTER"}

    def execute(self, context):
        reset_cnt = 0
        for _, _, kmi in iter_pie_keymap_entries(context):
            kmi.type = "RIGHTMOUSE"
            kmi.value = "PRESS"
            kmi.shift = False
            kmi.alt = True
            kmi.ctrl = False
            kmi.oskey = False
            kmi.active = True
            reset_cnt += 1
        self.report({"INFO"}, f"Reset {reset_cnt} Better UV shortcut(s) to Alt + Right Click.")
        return {"FINISHED"}


def _register_keymaps():
    _unregister_keymaps()
    wm = getattr(getattr(bpy, "context", None), "window_manager", None)
    kc = getattr(getattr(wm, "keyconfigs", None), "addon", None) if wm is not None else None
    if kc is None:
        return
    for km_name, space_type, _ in _PIE_KEYMAP_SPECS:
        try:
            km = kc.keymaps.new(name=km_name, space_type=space_type)
            kmi = km.keymap_items.new(
                "better_uv.call_pie_menu",
                type="RIGHTMOUSE",
                value="PRESS",
                alt=True,
            )
            _ADDON_KEYMAPS.append((km, kmi))
        except Exception:
            pass


def _unregister_keymaps():
    for km, kmi in _ADDON_KEYMAPS:
        try:
            km.keymap_items.remove(kmi)
        except Exception:
            pass
    _ADDON_KEYMAPS.clear()


CLASSES = (
    BETTERUV_MT_pie_menu,
    BETTERUV_OT_call_pie_menu,
    BETTERUV_OT_reset_pie_keymaps,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    _register_keymaps()


def unregister():
    _unregister_keymaps()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

# Better UV - Blender 5.0+ Extension
# Copyright (c) 2026 Naho Studio. All rights reserved.

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    StringProperty,
)
from bpy.types import AddonPreferences, Menu, Operator, PropertyGroup


_DEFAULT_OVERLAY_COLORS = {
    "color_accepted": (0.20, 0.92, 0.45, 0.85),
    "color_preview": (0.10, 0.92, 1.00, 0.95),
    "color_hover": (1.00, 0.86, 0.20, 0.98),
    "color_erase": (1.00, 0.20, 0.20, 0.98),
}

BUILTIN_PRESETS = (
    (
        "GAME_2K",
        "Game 2K (8px)",
        {
            "texture_size": "2048",
            "texture_aspect": "1_1",
            "texel_density": 512.0,
            "pack_mode": "ALL",
            "pack_udim_tiles": 1,
            "pack_margin_unit": "PX",
            "pack_margin_px": 8,
            "pack_margin": 0.0039,
            "pack_rotate": False,
            "pack_keep_scale": False,
            "pack_keep_stacked": False,
            "pack_pixel_snap": False,
            "pack_boost_small": False,
            "unwrap_ao_seams": True,
            "unwrap_cut_internal": True,
            "checker_type": "UV_GRID",
            "checker_size": "2048",
        },
    ),
    (
        "HERO_4K",
        "Hero 4K (16px)",
        {
            "texture_size": "4096",
            "texture_aspect": "1_1",
            "texel_density": 1024.0,
            "pack_mode": "ALL",
            "pack_udim_tiles": 1,
            "pack_margin_unit": "PX",
            "pack_margin_px": 16,
            "pack_margin": 0.0039,
            "pack_rotate": False,
            "pack_keep_scale": False,
            "pack_keep_stacked": False,
            "pack_pixel_snap": False,
            "pack_boost_small": False,
            "unwrap_ao_seams": True,
            "unwrap_cut_internal": True,
            "checker_type": "UV_GRID",
            "checker_size": "4096",
        },
    ),
    (
        "UDIM_4K",
        "UDIM 4K (2 Tiles)",
        {
            "texture_size": "4096",
            "texture_aspect": "1_1",
            "texel_density": 1024.0,
            "pack_mode": "ALL",
            "pack_udim_tiles": 2,
            "pack_margin_unit": "PX",
            "pack_margin_px": 16,
            "pack_margin": 0.0039,
            "pack_rotate": False,
            "pack_keep_scale": False,
            "pack_keep_stacked": False,
            "pack_pixel_snap": False,
            "pack_boost_small": False,
            "unwrap_ao_seams": True,
            "unwrap_cut_internal": True,
            "checker_type": "COLOR_GRID",
            "checker_size": "4096",
        },
    ),
    (
        "MOBILE_1K",
        "Mobile 1K (4px)",
        {
            "texture_size": "1024",
            "texture_aspect": "1_1",
            "texel_density": 256.0,
            "pack_mode": "ALL",
            "pack_udim_tiles": 1,
            "pack_margin_unit": "PX",
            "pack_margin_px": 4,
            "pack_margin": 0.0039,
            "pack_rotate": True,
            "pack_keep_scale": False,
            "pack_keep_stacked": True,
            "pack_pixel_snap": True,
            "pack_boost_small": False,
            "unwrap_ao_seams": True,
            "unwrap_cut_internal": True,
            "checker_type": "UV_GRID",
            "checker_size": "1024",
        },
    ),
)

_BUILTIN_PRESET_MAP = {pid: (label, data) for pid, label, data in BUILTIN_PRESETS}


def get_addon_prefs(context=None):
    """Safely resolve Better UV AddonPreferences (works for both Blender Extensions and legacy add-ons)."""
    ctx = context if context is not None else getattr(bpy, "context", None)
    prefs = getattr(ctx, "preferences", None) if ctx is not None else None
    addons = getattr(prefs, "addons", None) if prefs is not None else None
    if addons is None:
        return None
    pkg_key = __package__ or "better_uv"
    entry = addons.get(pkg_key)
    if entry is None and "." in pkg_key:
        entry = addons.get(pkg_key.rsplit(".", 1)[-1])
    return getattr(entry, "preferences", None) if entry is not None else None


def _on_checker_props_update(self, context):
    from . import ops_check
    ops_check.update_active_checker_material(context)


def _on_stretch_type_update(self, context):
    from . import ops_check
    ops_check.update_active_stretch_type(context)


def _on_texel_map_props_update(self, context):
    from . import ops_check
    if ops_check.is_texel_map_active():
        ops_check.refresh_texel_map_data(context)
    if ops_check.is_padding_overlay_active():
        ops_check.refresh_padding_overlay_data(context)


def _on_padding_props_update(self, context):
    from . import ops_check
    if ops_check.is_padding_overlay_active():
        ops_check.refresh_padding_overlay_data(context)


def _apply_preset_dict_to_scene(props, data, preset_label):
    for key, val in data.items():
        if hasattr(props, key):
            setattr(props, key, val)
    if hasattr(props, "active_preset_name"):
        props.active_preset_name = str(preset_label)


def _on_trim_props_update(self, context):
    from . import ops_trim
    if ops_trim.is_trim_overlay_active():
        ops_trim.redraw_uv_editors(context)


class BetterUVTrimRegion(PropertyGroup):
    """Single rectangular trim region on the 0-1 UV tile for Trim Sheets & Auto Hotspot."""
    name: StringProperty(name="Name", default="Trim", update=_on_trim_props_update)
    u_min: FloatProperty(
        name="U Min", default=0.0, min=0.0, max=1.0, precision=4, update=_on_trim_props_update
    )
    v_min: FloatProperty(
        name="V Min", default=0.0, min=0.0, max=1.0, precision=4, update=_on_trim_props_update
    )
    u_max: FloatProperty(
        name="U Max", default=1.0, min=0.0, max=1.0, precision=4, update=_on_trim_props_update
    )
    v_max: FloatProperty(
        name="V Max", default=0.25, min=0.0, max=1.0, precision=4, update=_on_trim_props_update
    )
    color: FloatVectorProperty(
        name="Color",
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        default=(0.20, 0.78, 1.0),
        update=_on_trim_props_update,
    )
    fit_axis: EnumProperty(
        name="Orientation",
        description="Preferred UV alignment for islands mapped to this trim",
        items=[
            ("AUTO", "Auto", "Match island orientation automatically"),
            ("HORIZONTAL", "Horizontal", "Keep islands horizontal along U"),
            ("VERTICAL", "Vertical", "Keep islands vertical along V"),
        ],
        default="AUTO",
    )
    allow_tile: BoolProperty(
        name="Tile Strip",
        description="Match trim thickness and let elongated islands tile seamlessly along the strip axis",
        default=False,
    )


class BetterUVPresetItem(PropertyGroup):
    """Persistent user-saved Better UV scene preset stored in AddonPreferences."""
    name: StringProperty(name="Preset Name", default="Custom Preset")
    texture_size: EnumProperty(
        name="Map Size",
        items=[("512", "512", ""), ("1024", "1K", ""), ("2048", "2K", ""), ("4096", "4K", ""), ("8192", "8K", "")],
        default="2048",
    )
    texture_aspect: EnumProperty(
        name="Aspect",
        items=[("1_1", "1:1", ""), ("2_1", "2:1", ""), ("1_2", "1:2", ""), ("4_1", "4:1", ""), ("1_4", "1:4", "")],
        default="1_1",
    )
    texel_density: FloatProperty(name="Texel Density", default=512.0, min=1.0, max=65536.0)
    pack_mode: EnumProperty(
        name="Pack Mode",
        items=[("ALL", "All", ""), ("BY_MATERIAL", "By Mat", ""), ("TO_FREE", "To Free", "")],
        default="ALL",
    )
    pack_udim_tiles: IntProperty(name="UDIM Tiles", default=1, min=1, max=10)
    pack_margin_unit: EnumProperty(name="Unit", items=[("PX", "px", ""), ("UV", "UV", "")], default="PX")
    pack_margin_px: IntProperty(name="Margin (px)", default=8, min=0, max=128)
    pack_margin: FloatProperty(name="Margin (UV)", default=0.002, min=0.0, max=0.1)
    pack_rotate: BoolProperty(name="Rotate UVs", default=False)
    pack_rot_step: EnumProperty(
        name="Rotation Step",
        items=[("90", "90°", ""), ("45", "45°", ""), ("22.5", "22.5°", ""), ("10", "10°", ""), ("5", "5°", "")],
        default="90",
    )
    pack_exact_shape: BoolProperty(name="Exact Shape", default=True)
    pack_keep_scale: BoolProperty(name="Keep Scale", default=False)
    pack_keep_stacked: BoolProperty(name="Keep Stacked", default=False)
    pack_pixel_snap: BoolProperty(name="Pixel Snap", default=False)
    pack_boost_small: BoolProperty(name="Boost Small Islands", default=False)
    unwrap_ao_seams: BoolProperty(name="AO Seams", default=True)
    unwrap_cut_internal: BoolProperty(name="Cut Internal", default=True)


class BETTERUV_OT_apply_preset(Operator):
    """Apply a built-in or custom Better UV workflow preset to the active scene"""
    bl_idname = "better_uv.apply_preset"
    bl_label = "Apply Preset"
    bl_options = {"REGISTER", "UNDO"}

    preset_id: StringProperty(name="Preset ID", default="GAME_2K")
    is_custom: BoolProperty(name="Custom", default=False)

    @classmethod
    def description(cls, context, properties):
        pid = getattr(properties, "preset_id", "GAME_2K")
        is_custom = bool(getattr(properties, "is_custom", False))
        if is_custom:
            prefs = get_addon_prefs(context)
            if prefs is not None:
                item = next((p for p in prefs.custom_presets if p.name == pid), None)
                if item is not None:
                    pad = f"{item.pack_margin_px}px" if item.pack_margin_unit == "PX" else f"{item.pack_margin:.4f} UV"
                    return (
                        f"Apply custom preset '{item.name}': {item.texture_size}px ({item.texture_aspect}), "
                        f"{item.texel_density:.0f} px/m, padding {pad}, UDIM {item.pack_udim_tiles}."
                    )
            return f"Apply custom preset '{pid}'."
        entry = _BUILTIN_PRESET_MAP.get(pid)
        if entry is not None:
            label, d = entry
            pad = f"{d['pack_margin_px']}px" if d.get("pack_margin_unit") == "PX" else f"{d.get('pack_margin', 0.004):.4f} UV"
            return (
                f"Apply {label}: {d['texture_size']}px map, {d['texel_density']:.0f} px/m, "
                f"padding {pad}, UDIM {d['pack_udim_tiles']}."
            )
        return "Apply a Better UV workflow preset to the active scene."

    def execute(self, context):
        if not hasattr(context.scene, "better_uv"):
            return {"CANCELLED"}
        props = context.scene.better_uv

        if self.is_custom:
            prefs = get_addon_prefs(context)
            if prefs is None:
                return {"CANCELLED"}
            item = next((p for p in prefs.custom_presets if p.name == self.preset_id), None)
            if item is None:
                self.report({"WARNING"}, f"Preset '{self.preset_id}' not found.")
                return {"CANCELLED"}
            data = {
                "texture_size": item.texture_size,
                "texture_aspect": item.texture_aspect,
                "texel_density": float(item.texel_density),
                "pack_mode": item.pack_mode,
                "pack_udim_tiles": int(item.pack_udim_tiles),
                "pack_margin_unit": item.pack_margin_unit,
                "pack_margin_px": int(item.pack_margin_px),
                "pack_margin": float(item.pack_margin),
                "pack_rotate": bool(item.pack_rotate),
                "pack_rot_step": str(getattr(item, "pack_rot_step", "90")),
                "pack_exact_shape": bool(getattr(item, "pack_exact_shape", True)),
                "pack_keep_scale": bool(item.pack_keep_scale),
                "pack_keep_stacked": bool(item.pack_keep_stacked),
                "pack_pixel_snap": bool(item.pack_pixel_snap),
                "pack_boost_small": bool(getattr(item, "pack_boost_small", False)),
                "unwrap_ao_seams": bool(item.unwrap_ao_seams),
                "unwrap_cut_internal": bool(getattr(item, "unwrap_cut_internal", True)),
            }
            _apply_preset_dict_to_scene(props, data, item.name)
            self.report({"INFO"}, f"Applied custom preset: {item.name}.")
            return {"FINISHED"}

        entry = _BUILTIN_PRESET_MAP.get(self.preset_id)
        if entry is None:
            self.report({"WARNING"}, f"Unknown preset: {self.preset_id}.")
            return {"CANCELLED"}
        label, data = entry
        _apply_preset_dict_to_scene(props, data, label)
        self.report({"INFO"}, f"Applied preset: {label}.")
        return {"FINISHED"}


class BETTERUV_OT_save_custom_preset(Operator):
    """Save the current Better UV scene settings as a reusable custom preset"""
    bl_idname = "better_uv.save_custom_preset"
    bl_label = "Save Better UV Preset"
    bl_options = {"REGISTER"}

    preset_name: StringProperty(
        name="Preset Name",
        description="Name for your custom Better UV preset",
        default="My Preset",
    )

    def invoke(self, context, event):
        wm = getattr(context, "window_manager", None)
        if wm is not None and hasattr(wm, "invoke_props_dialog"):
            return wm.invoke_props_dialog(self)
        return self.execute(context)

    def execute(self, context):
        prefs = get_addon_prefs(context)
        if prefs is None or not hasattr(context.scene, "better_uv"):
            self.report({"WARNING"}, "Unable to access Better UV preferences.")
            return {"CANCELLED"}
        name = (self.preset_name or "").strip()
        if not name:
            self.report({"WARNING"}, "Enter a valid preset name.")
            return {"CANCELLED"}

        props = context.scene.better_uv
        item = next((p for p in prefs.custom_presets if p.name == name), None)
        if item is None:
            item = prefs.custom_presets.add()
            item.name = name

        item.texture_size = props.texture_size
        item.texture_aspect = props.texture_aspect
        item.texel_density = float(props.texel_density)
        item.pack_mode = props.pack_mode
        item.pack_udim_tiles = int(props.pack_udim_tiles)
        item.pack_margin_unit = props.pack_margin_unit
        item.pack_margin_px = int(props.pack_margin_px)
        item.pack_margin = float(props.pack_margin)
        item.pack_rotate = bool(props.pack_rotate)
        item.pack_rot_step = str(props.pack_rot_step)
        item.pack_exact_shape = bool(props.pack_exact_shape)
        item.pack_keep_scale = bool(props.pack_keep_scale)
        item.pack_keep_stacked = bool(props.pack_keep_stacked)
        item.pack_pixel_snap = bool(props.pack_pixel_snap)
        item.pack_boost_small = bool(props.pack_boost_small)
        item.unwrap_ao_seams = bool(props.unwrap_ao_seams)
        item.unwrap_cut_internal = bool(props.unwrap_cut_internal)
        props.active_preset_name = name

        try:
            context.preferences.is_dirty = True
        except Exception:
            pass
        self.report({"INFO"}, f"Saved Better UV preset: '{name}'.")
        return {"FINISHED"}


class BETTERUV_OT_delete_custom_preset(Operator):
    """Delete a saved custom Better UV preset"""
    bl_idname = "better_uv.delete_custom_preset"
    bl_label = "Delete Preset"
    bl_options = {"REGISTER"}

    preset_name: StringProperty(name="Preset Name", default="")

    def execute(self, context):
        prefs = get_addon_prefs(context)
        if prefs is None:
            return {"CANCELLED"}
        idx = next((i for i, p in enumerate(prefs.custom_presets) if p.name == self.preset_name), -1)
        if idx < 0:
            self.report({"WARNING"}, f"Preset '{self.preset_name}' not found.")
            return {"CANCELLED"}
        prefs.custom_presets.remove(idx)
        if hasattr(context.scene, "better_uv") and context.scene.better_uv.active_preset_name == self.preset_name:
            context.scene.better_uv.active_preset_name = "Presets"
        try:
            context.preferences.is_dirty = True
        except Exception:
            pass
        self.report({"INFO"}, f"Deleted custom preset: '{self.preset_name}'.")
        return {"FINISHED"}


class BETTERUV_MT_presets(Menu):
    """Quick production presets for Better UV"""
    bl_idname = "BETTERUV_MT_presets"
    bl_label = "Better UV Presets"

    def draw(self, context):
        layout = self.layout
        for pid, label, _ in BUILTIN_PRESETS:
            op = layout.operator("better_uv.apply_preset", text=label, icon="PRESET")
            op.preset_id = pid
            op.is_custom = False

        prefs = get_addon_prefs(context)
        if prefs is not None and len(prefs.custom_presets) > 0:
            layout.separator()
            for item in prefs.custom_presets:
                op = layout.operator("better_uv.apply_preset", text=item.name, icon="SOLO_ON")
                op.preset_id = item.name
                op.is_custom = True

        layout.separator()
        layout.operator("better_uv.save_custom_preset", text="Save Current as Preset...", icon="ADD")


class BETTERUV_OT_apply_pref_defaults(Operator):
    """Apply your Better UV preference defaults to the active scene"""
    bl_idname = "better_uv.apply_pref_defaults"
    bl_label = "Apply Defaults to Scene"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        prefs = get_addon_prefs(context)
        if prefs is None or not hasattr(context.scene, "better_uv"):
            return {"CANCELLED"}
        props = context.scene.better_uv
        props.texture_size = prefs.default_texture_size
        props.pack_margin_unit = prefs.default_margin_unit
        props.pack_margin_px = prefs.default_margin_px
        self.report({"INFO"}, "Applied Better UV defaults to the current scene.")
        return {"FINISHED"}


class BETTERUV_OT_reset_pref_defaults(Operator):
    """Reset Better UV overlay colors and default settings back to factory values"""
    bl_idname = "better_uv.reset_pref_defaults"
    bl_label = "Reset Factory Defaults"
    bl_options = {"REGISTER"}

    def execute(self, context):
        prefs = get_addon_prefs(context)
        if prefs is None:
            return {"CANCELLED"}
        prefs.line_width_scale = 1.0
        prefs.color_accepted = _DEFAULT_OVERLAY_COLORS["color_accepted"]
        prefs.color_preview = _DEFAULT_OVERLAY_COLORS["color_preview"]
        prefs.color_hover = _DEFAULT_OVERLAY_COLORS["color_hover"]
        prefs.color_erase = _DEFAULT_OVERLAY_COLORS["color_erase"]
        prefs.default_texture_size = "2048"
        prefs.default_margin_unit = "PX"
        prefs.default_margin_px = 8
        prefs.texel_overlay_alpha = 0.55
        self.report({"INFO"}, "Reset Better UV preferences to factory defaults.")
        return {"FINISHED"}


class BetterUVPreferences(AddonPreferences):
    bl_idname = __package__ or "better_uv"

    # --- 3D Edges Mode Overlay ---
    line_width_scale: FloatProperty(
        name="Line Thickness",
        description="Scale factor for 3D overlay lines in Edges Mode",
        default=1.0,
        min=0.5,
        max=2.5,
        precision=2,
    )
    color_accepted: FloatVectorProperty(
        name="Accepted Islands",
        description="Color of completed UV island borders and slits in 3D Viewport",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=(0.20, 0.92, 0.45, 0.85),
    )
    color_preview: FloatVectorProperty(
        name="Enclosed Preview",
        description="Color of the enclosed region outline in Edges Mode",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=(0.10, 0.92, 1.00, 0.95),
    )
    color_hover: FloatVectorProperty(
        name="Active Trace / Hover",
        description="Color of the active edge path preview while tracing lines",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=(1.00, 0.86, 0.20, 0.98),
    )
    color_erase: FloatVectorProperty(
        name="Delete Preview (Ctrl)",
        description="Color of the edge line highlighted for deletion when holding Ctrl",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=(1.00, 0.20, 0.20, 0.98),
    )

    # --- Production Defaults ---
    default_texture_size: EnumProperty(
        name="Default Map Size",
        description="Default texture resolution for Texel Density and Pixel Padding",
        items=[
            ("512", "512", "512 px"),
            ("1024", "1K", "1024 px"),
            ("2048", "2K", "2048 px"),
            ("4096", "4K", "4096 px"),
            ("8192", "8K", "8192 px"),
        ],
        default="2048",
    )
    default_margin_unit: EnumProperty(
        name="Default Padding Unit",
        description="Default unit for island packing padding",
        items=[
            ("PX", "Pixels (px)", "Real pixel padding scaled to Map resolution"),
            ("UV", "UV Units", "Raw 0-1 UV space margin"),
        ],
        default="PX",
    )
    default_margin_px: IntProperty(
        name="Default Padding (px)",
        description="Default minimum island gap in pixels",
        default=8,
        min=0,
        max=128,
    )
    texel_overlay_alpha: FloatProperty(
        name="Texel Heatmap Opacity",
        description="Opacity of the 3D & UV Texel Density heatmap overlay",
        default=0.55,
        min=0.10,
        max=0.95,
        precision=2,
    )
    pack_engine: EnumProperty(
        name="Packing Engine",
        description="Choose between Cooperative Vulkan GPU + C++17 CPU, dedicated Vulkan GPU, C++17 CPU only, or built-in Python/NumPy",
        items=[
            ("AUTO", "Auto (Vulkan GPU + CPU)", "Use hardware Vulkan GPU + multi-thread C++17 CPU cooperatively when available (falls back to CPU/Python)"),
            ("GPU", "Vulkan GPU", "Run packing evaluation on the Vulkan Compute GPU backend"),
            ("CPU", "Native C++ CPU", "Use multi-thread C++17 CPU engine only"),
            ("PYTHON", "Python (Built-in)", "Force built-in Python/NumPy engine"),
        ],
        default="AUTO",
    )

    # --- Persistent Custom Presets ---
    custom_presets: CollectionProperty(type=BetterUVPresetItem)

    def draw(self, context):
        layout = self.layout

        # 1. Pie Menu Shortcuts (live Blender Keymap editor!)
        box_km = layout.box()
        hdr_km = box_km.row(align=True)
        hdr_km.label(text="Pie Menu Shortcuts", icon="KEYINGSET")
        hdr_km.operator("better_uv.reset_pie_keymaps", text="Reset", icon="LOOP_BACK")

        from . import ops_pie_menu
        wm = getattr(context, "window_manager", None)
        kc = getattr(getattr(wm, "keyconfigs", None), "user", None) if wm is not None else None
        try:
            import rna_keymap_ui
        except ImportError:
            rna_keymap_ui = None

        drawn_km = 0
        if kc is not None:
            for label, km, kmi in ops_pie_menu.iter_pie_keymap_entries(context):
                col_km = box_km.column(align=True)
                col_km.label(text=label)
                if rna_keymap_ui is not None:
                    rna_keymap_ui.draw_kmi([], kc, km, kmi, col_km, 0)
                else:
                    row_fb = col_km.row(align=True)
                    row_fb.prop(kmi, "active", text="")
                    row_fb.prop(kmi, "type", text="", full_event=True)
                drawn_km += 1
        if drawn_km == 0:
            box_km.label(text="Default shortcut: Alt + Right Click (Edit Mode in UV Editor & 3D Viewport)", icon="INFO")

        # 2. Edges Mode 3D Overlay
        box = layout.box()
        box.label(text="Edges Mode 3D Overlay", icon="EDGESEL")
        box.prop(self, "line_width_scale")
        grid = box.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        grid.prop(self, "color_accepted")
        grid.prop(self, "color_preview")
        grid.prop(self, "color_hover")
        grid.prop(self, "color_erase")

        # 2b. Native Packing Engine Status
        from . import pack_native
        box_eng = layout.box()
        hdr_eng = box_eng.row(align=True)
        hdr_eng.label(
            text=f"Packing Engine: {pack_native.get_engine_status_label(self.pack_engine)}",
            icon=("SHADERFX" if (pack_native.is_native_available() and self.pack_engine != "PYTHON") else "PACKAGE"),
        )
        box_eng.prop(self, "pack_engine")
        box_eng.label(text=pack_native.get_engine_detail_text(), icon="INFO")

        # 3. Scene & Overlay Defaults
        box2 = layout.box()
        box2.label(text="Scene & Overlay Defaults", icon="PREFERENCES")
        row = box2.row(align=True)
        row.prop(self, "default_texture_size")
        row.prop(self, "default_margin_unit")
        row.prop(self, "default_margin_px")
        box2.prop(self, "texel_overlay_alpha")
        row_btn = box2.row(align=True)
        row_btn.operator("better_uv.apply_pref_defaults", icon="CHECKMARK")
        row_btn.operator("better_uv.reset_pref_defaults", icon="LOOP_BACK")

        # 4. Saved Custom Presets
        if len(self.custom_presets) > 0:
            box_pr = layout.box()
            box_pr.label(text=f"Saved Custom Presets ({len(self.custom_presets)})", icon="PRESET")
            for item in self.custom_presets:
                prow = box_pr.row(align=True)
                pad_lbl = f"{item.pack_margin_px}px" if item.pack_margin_unit == "PX" else f"{item.pack_margin:.4f}UV"
                prow.label(text=f"{item.name}  ({item.texture_size}, {pad_lbl}, UDIM {item.pack_udim_tiles})")
                op_a = prow.operator("better_uv.apply_preset", text="Apply", icon="CHECKMARK")
                op_a.preset_id = item.name
                op_a.is_custom = True
                op_d = prow.operator("better_uv.delete_custom_preset", text="", icon="TRASH")
                op_d.preset_name = item.name

        # 5. Quick Reference
        box3 = layout.box()
        box3.label(text="Quick Reference", icon="INFO")
        col = box3.column(align=True)
        col.label(text="Pie Menu (UV & 3D Edit Mode): Alt + Right Click   (customizable above)")
        col.label(text="Edges Mode LMB: Trace line   |   Double-Click / Alt+LMB: Full quad loop   |   RMB: New chain")
        col.label(text="Ctrl+LMB: Delete yellow or green line   |   Enter / U: Create Island   |   I: Flip Side   |   Alt+X: Symmetry")


class BetterUVProperties(PropertyGroup):
    # --- Active Preset Label ---
    active_preset_name: StringProperty(
        name="Active Preset",
        description="Name of the last applied Better UV preset",
        default="Presets",
    )

    # --- Scale & Texel Density ---
    texture_size: EnumProperty(
        name="Texture Size",
        description="Target texture resolution used for texel density and pixel padding",
        items=[
            ("512", "512", "512 px"),
            ("1024", "1K", "1024 px"),
            ("2048", "2K", "2048 px"),
            ("4096", "4K", "4096 px"),
            ("8192", "8K", "8192 px"),
        ],
        default="2048",
        update=_on_texel_map_props_update,
    )
    texture_aspect: EnumProperty(
        name="Aspect Ratio",
        description="Texture width-to-height aspect ratio (supports non-square maps like 2:1 and 1:2)",
        items=[
            ("1_1", "1:1", "Square texture (e.g. 2048 x 2048)"),
            ("2_1", "2:1", "Wide 2:1 texture (e.g. 2048 x 1024)"),
            ("1_2", "1:2", "Tall 1:2 texture (e.g. 1024 x 2048)"),
            ("4_1", "4:1", "Wide 4:1 texture (e.g. 2048 x 512)"),
            ("1_4", "1:4", "Tall 1:4 texture (e.g. 512 x 2048)"),
        ],
        default="1_1",
        update=_on_texel_map_props_update,
    )
    texel_density: FloatProperty(
        name="Texel Density",
        description="Target resolution in pixels per meter (px/m)",
        default=512.0,
        min=1.0,
        max=65536.0,
        precision=1,
        update=_on_texel_map_props_update,
    )

    # --- Smart Unwrap Control ---
    unwrap_ao_seams: BoolProperty(
        name="AO Auto-Seams",
        description="Use ambient occlusion to guide automatic cuts into recessed creases",
        default=True,
    )
    unwrap_cut_internal: BoolProperty(
        name="Cut Internal Parts",
        description="Detect and separate enclosed internal cavities into distinct UV islands",
        default=True,
    )

    # --- Pack Islands ---
    pack_mode: EnumProperty(
        name="Pack Mode",
        description="Choose how UV islands are packed",
        items=[
            ("ALL", "All", "Pack all visible UV islands (across 1 or multiple UDIM tiles)"),
            ("BY_MATERIAL", "By Mat", "Pack each material separately into 0-1 (or into dedicated UDIM tiles when UDIM > 1)"),
            ("TO_FREE", "To Free", "Keep unselected islands frozen and pack selected islands into leftover free space"),
        ],
        default="ALL",
    )
    pack_udim_tiles: IntProperty(
        name="UDIM Tiles",
        description="Number of UDIM tiles (1001, 1002, ...) to distribute UV islands across with uniform texel density",
        default=1,
        min=1,
        max=10,
    )
    pack_margin_unit: EnumProperty(
        name="Margin Unit",
        description="Set island packing gap in real pixels (px) or raw 0-1 UV units",
        items=[
            ("PX", "px", "Padding in real pixels at the active Map resolution"),
            ("UV", "UV", "Padding in raw 0-1 UV units"),
        ],
        default="PX",
        update=_on_padding_props_update,
    )
    pack_margin_px: IntProperty(
        name="Margin (px)",
        description="Minimum gap between UV islands in real pixels at the active Map size",
        default=8,
        min=0,
        max=128,
        update=_on_padding_props_update,
    )
    pack_margin: FloatProperty(
        name="Margin",
        description="Minimum gap between UV islands in UV units (Blender default: 0.002)",
        default=0.002,
        min=0.0,
        max=0.1,
        step=0.1,
        precision=4,
        update=_on_padding_props_update,
    )
    pack_rotate: BoolProperty(
        name="Rotate UVs",
        description="Allow rotating UV islands during packing for tighter coverage (leave OFF to keep current upright orientation)",
        default=False,
    )
    pack_rot_step: EnumProperty(
        name="Rotation Step",
        description="Rotation increment used when Rotate UVs is enabled (finer steps require the Native C++/GPU engine)",
        items=[
            ("90", "90°", "Rotate islands in 90° steps (4 orientations)"),
            ("45", "45°", "Rotate islands in 45° steps (8 orientations, Native engine)"),
            ("22.5", "22.5°", "Rotate islands in 22.5° steps (16 orientations, Native engine)"),
            ("10", "10°", "Rotate islands in 10° steps (36 orientations, Native engine)"),
            ("5", "5°", "Rotate islands in 5° steps (72 orientations, Native engine)"),
        ],
        default="90",
    )
    pack_exact_shape: BoolProperty(
        name="Exact Shape",
        description="Nest islands inside concave cavities and holes using exact polygon silhouettes",
        default=True,
    )
    pack_keep_scale: BoolProperty(
        name="Keep Scale",
        description="Preserve island UV scale while fitting inside the UV tile",
        default=False,
    )
    pack_keep_stacked: BoolProperty(
        name="Keep Stacked",
        description="Keep stacked or overlapping UV islands locked together as rigid groups during packing",
        default=False,
    )
    pack_pixel_snap: BoolProperty(
        name="Pixel Snap",
        description="Snap packed UV island origins to exact integer pixel boundaries",
        default=False,
    )
    pack_boost_small: BoolProperty(
        name="Boost Small Islands",
        description="Scale up small islands into remaining free space during packing",
        default=False,
    )
    uv_coverage: FloatProperty(
        name="UV Coverage",
        description="Measured percentage of the 0-1 UV tile covered by islands",
        default=0.0,
        min=0.0,
        max=100.0,
        precision=2,
    )

    # --- Symmetry ---
    symmetrize_axis: EnumProperty(
        name="Symmetry Axis",
        description="Local axis used to mirror face/edge selection and UVs",
        items=[
            ("X", "X", "Mirror across X axis (Left / Right)"),
            ("Y", "Y", "Mirror across Y axis (Front / Back)"),
            ("Z", "Z", "Mirror across Z axis (Top / Bottom)"),
        ],
        default="X",
    )

    # --- Trim Sheets & Auto Hotspot ---
    trim_regions: CollectionProperty(type=BetterUVTrimRegion)
    trim_active_index: IntProperty(
        name="Active Trim",
        description="Index of the active Trim Sheet region",
        default=0,
        update=_on_trim_props_update,
    )
    trim_fit_mode: EnumProperty(
        name="Fit Mode",
        description="How islands are scaled when placed into a trim region",
        items=[
            ("FIT", "Fit", "Scale uniformly to fit inside the trim (zero aspect distortion)"),
            ("FILL", "Fill", "Stretch U and V independently to fill the entire trim rectangle"),
            ("TILE_STRIP", "Tile", "Match the trim's cross-axis thickness and tile seamlessly along its strip axis"),
        ],
        default="FIT",
    )
    trim_padding_px: IntProperty(
        name="Trim Margin (px)",
        description="Inner safety margin in pixels inside each trim region",
        default=2,
        min=0,
        max=64,
        update=_on_trim_props_update,
    )
    trim_allow_rotate: BoolProperty(
        name="Auto Rotate",
        description="Allow rotating islands 90° to match a trim region's aspect ratio",
        default=True,
    )
    trim_hotspot_world_scale: BoolProperty(
        name="Match World Scale",
        description="Weight Auto Hotspot matching by real 3D area & target Texel Density (px/m) as well as aspect ratio",
        default=True,
    )
    trim_grid_cols: IntProperty(name="Cols", default=2, min=1, max=16)
    trim_grid_rows: IntProperty(name="Rows", default=4, min=1, max=16)

    # --- Check & Overlays ---
    checker_type: EnumProperty(
        name="Grid Type",
        description="Checker texture style: black & white UV Grid or labeled Color Grid",
        items=[
            ("UV_GRID", "UV Grid", "Classic black and white checkerboard UV Grid"),
            ("COLOR_GRID", "Color Grid", "Colored UV Grid with coordinate labels"),
        ],
        default="UV_GRID",
        update=_on_checker_props_update,
    )
    checker_size: EnumProperty(
        name="Checker Size",
        description="Resolution of the temporary UV checker texture",
        items=[
            ("1024", "1K", "1024 x 1024 checker"),
            ("2048", "2K", "2048 x 2048 checker"),
            ("4096", "4K", "4096 x 4096 checker"),
        ],
        default="2048",
        update=_on_checker_props_update,
    )
    stretch_type: EnumProperty(
        name="Stretch Type",
        description="Distortion metric displayed by the UV Stretch overlay",
        items=[
            ("AREA", "Area", "Show UV area distortion (highlights compressed or expanded regions)"),
            ("ANGLE", "Angle", "Show UV angular distortion"),
        ],
        default="AREA",
        update=_on_stretch_type_update,
    )
    texel_map_mode: EnumProperty(
        name="Texel Heatmap Reference",
        description="Compare face texel density against the mesh median or against your target px/m",
        items=[
            ("MEDIAN", "Median", "Highlight low/high resolution areas relative to the mesh median density"),
            ("TARGET", "Target", "Compare every face against your target Texel Density (px/m)"),
        ],
        default="MEDIAN",
        update=_on_texel_map_props_update,
    )


CLASSES = (
    BetterUVTrimRegion,
    BetterUVPresetItem,
    BETTERUV_OT_apply_preset,
    BETTERUV_OT_save_custom_preset,
    BETTERUV_OT_delete_custom_preset,
    BETTERUV_MT_presets,
    BETTERUV_OT_apply_pref_defaults,
    BETTERUV_OT_reset_pref_defaults,
    BetterUVPreferences,
    BetterUVProperties,
)


def _on_load_post(_dummy=None):
    """Apply Better UV preference defaults automatically on new unsaved scenes."""
    try:
        if getattr(bpy.data, "filepath", ""):
            return
        prefs = get_addon_prefs()
        if prefs is None:
            return
        for scene in getattr(bpy.data, "scenes", ()):
            props = getattr(scene, "better_uv", None)
            if props is None:
                continue
            if getattr(props, "active_preset_name", "Presets") == "Presets":
                props.texture_size = prefs.default_texture_size
                props.pack_margin_unit = prefs.default_margin_unit
                props.pack_margin_px = prefs.default_margin_px
    except Exception:
        pass


try:
    _on_load_post = bpy.app.handlers.persistent(_on_load_post)
except Exception:
    pass


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.better_uv = bpy.props.PointerProperty(type=BetterUVProperties)
    handlers = getattr(getattr(bpy, "app", None), "handlers", None)
    if handlers is not None and hasattr(handlers, "load_post"):
        if _on_load_post not in handlers.load_post:
            handlers.load_post.append(_on_load_post)


def unregister():
    handlers = getattr(getattr(bpy, "app", None), "handlers", None)
    if handlers is not None and hasattr(handlers, "load_post"):
        if _on_load_post in handlers.load_post:
            handlers.load_post.remove(_on_load_post)
    if hasattr(bpy.types.Scene, "better_uv"):
        del bpy.types.Scene.better_uv
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

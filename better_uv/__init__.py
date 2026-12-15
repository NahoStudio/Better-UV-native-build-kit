# Better UV - Blender 5.0+ Extension
# Copyright (c) 2026 Naho Studio. All rights reserved.

_IS_RELOAD = "uv_utils" in locals()

import importlib

from . import (
    uv_utils,
    pack_native,
    properties,
    ops_check,
    ops_pack,
    ops_scale_orient,
    ops_unwrap,
    ops_brush_unwrap,
    ops_rectify,
    ops_uv_hover,
    ops_trim,
    ops_pie_menu,
    ui,
)

if _IS_RELOAD:
    for _mod in (
        uv_utils,
        pack_native,
        properties,
        ops_check,
        ops_pack,
        ops_scale_orient,
        ops_unwrap,
        ops_brush_unwrap,
        ops_rectify,
        ops_uv_hover,
        ops_trim,
        ops_pie_menu,
        ui,
    ):
        importlib.reload(_mod)

_MODULES = (
    properties,
    ops_unwrap,
    ops_brush_unwrap,
    ops_rectify,
    ops_scale_orient,
    ops_pack,
    ops_trim,
    ops_check,
    ops_uv_hover,
    ops_pie_menu,
    ui,
)


def register():
    for mod in _MODULES:
        mod.register()


def unregister():
    for mod in reversed(_MODULES):
        try:
            mod.unregister()
        except Exception:
            pass


if __name__ == "__main__":
    register()

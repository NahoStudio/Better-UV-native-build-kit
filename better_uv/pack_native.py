# Better UV - Blender 5.0+ Extension
# Native C++17 / Vulkan GPU Packing Engine Bridge (ctypes)
# Copyright (c) 2026 Naho Studio. All rights reserved.

import ctypes
import math
import os
import platform
import sys

BUV_PACK_ABI_VERSION = 1

BUV_BACKEND_AUTO = 0
BUV_BACKEND_CPU = 1
BUV_BACKEND_VULKAN_GPU = 2

BUV_CAP_CPU_MT = 1 << 0
BUV_CAP_VULKAN_GPU = 1 << 1
BUV_CAP_VULKAN_SW = 1 << 2
BUV_CAP_UNWRAP_NATIVE = 1 << 3
BUV_CAP_SEAM_GNN = 1 << 4

BUV_FLAG_ALLOW_ROTATE = 1 << 0
BUV_FLAG_KEEP_SCALE = 1 << 1
BUV_FLAG_PIXEL_SNAP = 1 << 2
BUV_FLAG_PRECISE_SHAPE = 1 << 3

BUV_UFLAG_USE_AO = 1 << 0
BUV_UFLAG_CUT_INTERNAL = 1 << 1
BUV_UFLAG_SPLIT_CREASES = 1 << 2
BUV_UFLAG_CROWN_T = 1 << 3
BUV_UFLAG_DETACH_PARTS = 1 << 4
BUV_UFLAG_SENSITIVE_PARTS = 1 << 5
BUV_UFLAG_BACK_SPINE = 1 << 6
BUV_UFLAG_SPLIT_DISTAL = 1 << 7
BUV_UFLAG_MID_LIMB = 1 << 8


class BuvPackConfig(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_int32),
        ("backend", ctypes.c_int32),
        ("num_threads", ctypes.c_int32),
        ("num_tiles", ctypes.c_int32),
        ("rot_steps", ctypes.c_int32),
        ("grid_res", ctypes.c_int32),
        ("max_iterations", ctypes.c_int32),
        ("max_time_ms", ctypes.c_int32),
        ("seed", ctypes.c_int32),
        ("tex_w", ctypes.c_int32),
        ("tex_h", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("margin", ctypes.c_double),
        ("tile_offset_u", ctypes.c_double),
        ("best_scale_hint", ctypes.c_double),
    ]


class BuvIslandInput(ctypes.Structure):
    _fields_ = [
        ("tri_offset", ctypes.c_int32),
        ("tri_count", ctypes.c_int32),
        ("width", ctypes.c_double),
        ("height", ctypes.c_double),
        ("area", ctypes.c_double),
        ("is_fixed", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
        ("fixed_px", ctypes.c_double),
        ("fixed_py", ctypes.c_double),
        ("fixed_rot_rad", ctypes.c_double),
        ("fixed_scale", ctypes.c_double),
    ]


class BuvIslandOutput(ctypes.Structure):
    _fields_ = [
        ("px", ctypes.c_double),
        ("py", ctypes.c_double),
        ("rot_rad", ctypes.c_double),
        ("eff_scale", ctypes.c_double),
        ("tile_idx", ctypes.c_int32),
        ("valid", ctypes.c_int32),
    ]


class BuvPackStats(ctypes.Structure):
    _fields_ = [
        ("success", ctypes.c_int32),
        ("backend_used", ctypes.c_int32),
        ("threads_used", ctypes.c_int32),
        ("iterations_done", ctypes.c_int32),
        ("cancelled", ctypes.c_int32),
        ("grid_res_used", ctypes.c_int32),
        ("best_scale", ctypes.c_double),
        ("coverage_pct", ctypes.c_double),
        ("elapsed_ms", ctypes.c_double),
    ]


class BuvUnwrapConfig(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_int32),
        ("variant_id", ctypes.c_int32),
        ("num_threads", ctypes.c_int32),
        ("max_time_ms", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("crease_deg", ctypes.c_double),
        ("seam_side_sign", ctypes.c_double),
    ]


class BuvUnwrapStats(ctypes.Structure):
    _fields_ = [
        ("success", ctypes.c_int32),
        ("is_organic", ctypes.c_int32),
        ("creature_type", ctypes.c_int32),
        ("num_charts", ctypes.c_int32),
        ("num_seams", ctypes.c_int32),
        ("num_appendages", ctypes.c_int32),
        ("threads_used", ctypes.c_int32),
        ("cancelled", ctypes.c_int32),
        ("elapsed_ms", ctypes.c_double),
    ]


class _NativeEngineLoader:
    def __init__(self):
        self._tried = False
        self._lib = None
        self._caps = 0
        self._name = ""
        self._lib_path = ""
        self._error = ""

    def reset(self):
        self._tried = False
        self._lib = None
        self._caps = 0
        self._name = ""
        self._lib_path = ""
        self._error = ""

    @staticmethod
    def _candidate_filenames():
        mach = (platform.machine() or "").lower()
        is_arm = ("arm" in mach) or ("aarch64" in mach)
        if sys.platform.startswith("win"):
            return (
                ("better_uv_pack_win_arm64.dll", "better_uv_pack_win_x64.dll", "better_uv_pack.dll")
                if is_arm
                else ("better_uv_pack_win_x64.dll", "better_uv_pack.dll")
            )
        if sys.platform == "darwin":
            return (
                ("better_uv_pack_macos_arm64.dylib", "better_uv_pack_macos_universal.dylib", "better_uv_pack.dylib")
                if is_arm
                else ("better_uv_pack_macos_x64.dylib", "better_uv_pack_macos_universal.dylib", "better_uv_pack.dylib")
            )
        return (
            ("better_uv_pack_linux_arm64.so", "better_uv_pack_linux_x64.so", "libbetter_uv_pack.so")
            if is_arm
            else ("better_uv_pack_linux_x64.so", "libbetter_uv_pack.so", "better_uv_pack.so")
        )

    def ensure_loaded(self):
        if self._tried:
            return self._lib is not None
        self._tried = True
        here = os.path.dirname(os.path.abspath(__file__))
        search_dirs = (os.path.join(here, "bin"), here)
        found_path = None
        for d in search_dirs:
            if not os.path.isdir(d):
                continue
            for fn in self._candidate_filenames():
                p = os.path.join(d, fn)
                if os.path.isfile(p):
                    found_path = p
                    break
            if found_path:
                break

        if not found_path:
            self._error = "Native binary not installed for this OS (using Python engine)"
            return False

        try:
            lib = ctypes.CDLL(found_path)
            lib.buv_get_abi_version.argtypes = []
            lib.buv_get_abi_version.restype = ctypes.c_int32

            abi = int(lib.buv_get_abi_version())
            if abi != BUV_PACK_ABI_VERSION:
                self._error = f"ABI mismatch: binary v{abi} != expected v{BUV_PACK_ABI_VERSION}"
                return False

            lib.buv_get_capabilities.argtypes = [ctypes.c_char_p, ctypes.c_int32]
            lib.buv_get_capabilities.restype = ctypes.c_int32

            lib.buv_create_cancel_token.argtypes = []
            lib.buv_create_cancel_token.restype = ctypes.c_void_p

            lib.buv_request_cancel.argtypes = [ctypes.c_void_p]
            lib.buv_request_cancel.restype = None

            lib.buv_destroy_cancel_token.argtypes = [ctypes.c_void_p]
            lib.buv_destroy_cancel_token.restype = None

            lib.buv_pack_run.argtypes = [
                ctypes.POINTER(BuvPackConfig),
                ctypes.POINTER(BuvIslandInput),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_int32,
                ctypes.POINTER(BuvIslandOutput),
                ctypes.POINTER(BuvPackStats),
                ctypes.c_void_p,
            ]
            lib.buv_pack_run.restype = ctypes.c_int32

            if hasattr(lib, "buv_unwrap_compute_seams"):
                lib.buv_unwrap_compute_seams.argtypes = [
                    ctypes.POINTER(BuvUnwrapConfig),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(BuvUnwrapStats),
                    ctypes.c_void_p,
                ]
                lib.buv_unwrap_compute_seams.restype = ctypes.c_int32

            if hasattr(lib, "buv_unwrap_load_seam_model"):
                lib.buv_unwrap_load_seam_model.argtypes = [ctypes.c_char_p]
                lib.buv_unwrap_load_seam_model.restype = ctypes.c_int32
            if hasattr(lib, "buv_unwrap_has_seam_model"):
                lib.buv_unwrap_has_seam_model.argtypes = []
                lib.buv_unwrap_has_seam_model.restype = ctypes.c_int32
            if hasattr(lib, "buv_unwrap_extract_features"):
                lib.buv_unwrap_extract_features.argtypes = [
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_float),
                ]
                lib.buv_unwrap_extract_features.restype = ctypes.c_int32

            # Auto-load neural Edge-GNN weights (`better_uv_seam_net.bin`) from bin/ if present!
            if hasattr(lib, "buv_unwrap_load_seam_model"):
                for md in search_dirs:
                    mp = os.path.join(md, "better_uv_seam_net.bin")
                    if os.path.isfile(mp):
                        try:
                            lib.buv_unwrap_load_seam_model(mp.encode("utf-8"))
                        except Exception:
                            pass
                        break

            buf = ctypes.create_string_buffer(256)
            caps = int(lib.buv_get_capabilities(buf, 256))
            self._lib = lib
            self._caps = caps
            self._name = buf.value.decode("utf-8", errors="replace")
            self._lib_path = found_path
            self._error = ""
            return True
        except Exception as exc:
            self._lib = None
            self._error = f"Failed to load native engine: {exc}"
            return False

    @property
    def lib(self):
        self.ensure_loaded()
        return self._lib

    @property
    def capabilities(self):
        self.ensure_loaded()
        return self._caps

    @property
    def engine_name(self):
        self.ensure_loaded()
        return self._name

    @property
    def error_message(self):
        self.ensure_loaded()
        return self._error


_LOADER = _NativeEngineLoader()


def is_native_available():
    return _LOADER.ensure_loaded()


def has_vulkan_gpu():
    return bool(_LOADER.capabilities & BUV_CAP_VULKAN_GPU)


def has_any_vulkan():
    return bool(_LOADER.capabilities & (BUV_CAP_VULKAN_GPU | BUV_CAP_VULKAN_SW))


def has_native_unwrap():
    return bool(
        _LOADER.ensure_loaded()
        and (_LOADER.capabilities & BUV_CAP_UNWRAP_NATIVE)
        and hasattr(_LOADER.lib, "buv_unwrap_compute_seams")
    )


def get_engine_status_label(mode="AUTO"):
    """Short human-readable status badge for UI / Preferences."""
    if mode == "PYTHON":
        return "Python Engine"
    if _LOADER.ensure_loaded():
        caps = _LOADER.capabilities
        threads = os.cpu_count() or 4
        if mode == "CPU":
            return f"Native C++ ({threads}T)"
        if mode == "GPU":
            if caps & BUV_CAP_VULKAN_GPU:
                return "Vulkan GPU"
            if caps & BUV_CAP_VULKAN_SW:
                return "Vulkan SW"
            return f"Native C++ ({threads}T)"
        if caps & BUV_CAP_VULKAN_GPU:
            return f"Vulkan GPU + CPU ({threads}T)"
        return f"Native C++ ({threads}T)"
    return "Python Engine"


def get_engine_detail_text():
    if _LOADER.ensure_loaded():
        gnn_tag = " [GNN Loaded]" if has_seam_gnn() else " [GNN Ready]"
        return f"{_LOADER.engine_name}{gnn_tag} ({os.path.basename(_LOADER._lib_path)})"
    return _LOADER.error_message or "Python/NumPy fallback active"


def create_cancel_token():
    lib = _LOADER.lib
    return lib.buv_create_cancel_token() if lib is not None else None


def request_cancel(token):
    lib = _LOADER.lib
    if lib is not None and token:
        lib.buv_request_cancel(token)


def destroy_cancel_token(token):
    lib = _LOADER.lib
    if lib is not None and token:
        lib.buv_destroy_cancel_token(token)


def _fan_triangulate_poly(poly):
    """Yield `(x0, y0, x1, y1, x2, y2)` triangles from a 2D polygon loop."""
    m = len(poly)
    if m < 3:
        return
    p0 = poly[0]
    for i in range(1, m - 1):
        p1 = poly[i]
        p2 = poly[i + 1]
        yield (p0[0], p0[1], p1[0], p1[1], p2[0], p2[1])


def pack_subjob_native(
    sub,
    margin,
    allow_rotate=False,
    rot_steps=4,
    keep_scale=False,
    exact_shape=True,
    pixel_snap=False,
    tex_w=2048,
    tex_h=2048,
    max_iterations=24,
    max_time_ms=0,
    seed=101,
    best_scale_hint=0.0,
    backend=BUV_BACKEND_AUTO,
    grid_res=0,
    cancel_token=None,
):
    """
    Pack a Better UV `sub` job using the native C++17/GPU engine.
    Returns `(score, placements_list, stats_dict)` where each placement is
    `(px, py, rot_rad_or_k, eff_scale)` (rot_rad stored as float; exact 90-deg multiples
    preserve full backward compatibility with `_write_pack_placements`), or `(0.0, None, None)` on failure.
    """
    lib = _LOADER.lib
    if lib is None:
        return 0.0, None, None

    groups = sub["groups"]
    items = sub["items"]
    areas = sub["areas"]
    n_mov = len(groups)
    if n_mov == 0:
        return 0.0, None, None

    fixed_groups = sub.get("fixed_groups") or []
    fixed_pls = sub.get("fixed_placements") or []
    n_fix = min(len(fixed_groups), len(fixed_pls))
    n_total = n_mov + n_fix

    # Build flat triangle buffer (float64) & BuvIslandInput array
    flat_tris = []
    in_arr = (BuvIslandInput * n_total)()

    for i in range(n_mov):
        g = groups[i]
        w, h, _, _ = items[i]
        t_off = len(flat_tris) // 6
        for poly in g.get("aligned_polys", ()):
            for t6 in _fan_triangulate_poly(poly):
                flat_tris.extend(t6)
        t_cnt = (len(flat_tris) // 6) - t_off
        in_arr[i] = BuvIslandInput(
            tri_offset=t_off,
            tri_count=t_cnt,
            width=float(w),
            height=float(h),
            area=float(areas[i]),
            is_fixed=0,
            _pad0=0,
            fixed_px=0.0,
            fixed_py=0.0,
            fixed_rot_rad=0.0,
            fixed_scale=1.0,
        )

    half_m = margin * 0.5
    for j in range(n_fix):
        fg = fixed_groups[j]
        fpx, fpy, frk, fsc = fixed_pls[j]
        f_rot_rad = float(frk) if isinstance(frk, float) else (float(frk) * (math.pi * 0.5))
        t_off = len(flat_tris) // 6
        for poly in fg.get("aligned_polys", ()):
            for t6 in _fan_triangulate_poly(poly):
                flat_tris.extend(t6)
        t_cnt = (len(flat_tris) // 6) - t_off
        in_arr[n_mov + j] = BuvIslandInput(
            tri_offset=t_off,
            tri_count=t_cnt,
            width=float(fg.get("w", 1e-5)),
            height=float(fg.get("h", 1e-5)),
            area=float(fg.get("area", 0.0)),
            is_fixed=1,
            _pad0=0,
            # Fixed obstacle actual UV starts at (fpx + half_m, fpy + half_m)
            fixed_px=float(fpx) + half_m,
            fixed_py=float(fpy) + half_m,
            fixed_rot_rad=f_rot_rad,
            fixed_scale=float(fsc),
        )

    num_tris = len(flat_tris) // 6
    if num_tris > 0:
        tri_buf = (ctypes.c_double * len(flat_tris))(*flat_tris)
    else:
        tri_buf = None

    flags = 0
    if allow_rotate:
        flags |= BUV_FLAG_ALLOW_ROTATE
    if keep_scale:
        flags |= BUV_FLAG_KEEP_SCALE
    if pixel_snap:
        flags |= BUV_FLAG_PIXEL_SNAP
    if exact_shape:
        flags |= BUV_FLAG_PRECISE_SHAPE

    cfg = BuvPackConfig(
        abi_version=BUV_PACK_ABI_VERSION,
        backend=int(backend),
        num_threads=0,
        num_tiles=int(sub.get("num_tiles", 1)),
        rot_steps=int(rot_steps) if allow_rotate else 1,
        grid_res=int(grid_res),
        max_iterations=int(max_iterations),
        max_time_ms=int(max_time_ms),
        seed=int(seed),
        tex_w=int(tex_w),
        tex_h=int(tex_h),
        flags=flags,
        margin=float(margin),
        tile_offset_u=float(sub.get("tile_offset_u", 0.0)),
        best_scale_hint=float(best_scale_hint),
    )

    out_arr = (BuvIslandOutput * n_total)()
    stats = BuvPackStats()

    ok = lib.buv_pack_run(
        ctypes.byref(cfg),
        in_arr,
        n_total,
        tri_buf,
        num_tris,
        out_arr,
        ctypes.byref(stats),
        cancel_token,
    )

    if not ok or not stats.success:
        return 0.0, None, {
            "success": False,
            "cancelled": bool(stats.cancelled),
            "elapsed_ms": float(stats.elapsed_ms),
            "iterations_done": int(stats.iterations_done),
        }

    placements = []
    for i in range(n_mov):
        o = out_arr[i]
        if not o.valid:
            return 0.0, None, None
        placements.append((float(o.px), float(o.py), float(o.rot_rad), float(o.eff_scale)))

    # Keep-scale score convention matches ops_pack._find_best_pack_keep_scale:
    # if scale >= 1.0, score = 1000.0 + compactness; else score = scale * 100.0
    if keep_scale:
        sc_val = float(stats.best_scale)
        score = (1000.0 + float(stats.coverage_pct)) if sc_val >= 0.999999 else (sc_val * 100.0)
    else:
        score = float(stats.coverage_pct)

    stats_dict = {
        "success": True,
        "backend_used": int(stats.backend_used),
        "threads_used": int(stats.threads_used),
        "iterations_done": int(stats.iterations_done),
        "cancelled": bool(stats.cancelled),
        "grid_res_used": int(stats.grid_res_used),
        "best_scale": float(stats.best_scale),
        "coverage_pct": float(stats.coverage_pct),
        "elapsed_ms": float(stats.elapsed_ms),
    }
    return score, placements, stats_dict


def unwrap_compute_seams_native(
    verts_xyz,
    face_vert_offsets,
    face_vert_indices,
    edge_verts,
    edge_sharp=None,
    face_zone=None,
    variant_id=0,
    use_ao=True,
    cut_internal=True,
    split_creases=True,
    crease_deg=74.0,
    seam_side_sign=1.0,
    crown_t=False,
    detach_parts=False,
    sensitive_parts=False,
    back_spine=False,
    split_distal=True,
    mid_limb=False,
    max_time_ms=0,
    cancel_token=None,
):
    """
    Run C++17 Multi-Thread Universal Smart Unwrap seam computation on a connected shell.
    Accepts NumPy contiguous arrays (preferred, zero-copy) or Python sequences.
    Releases Python GIL during the native C++ call!
    Returns `(ok, seam_u8_np, planar_u8_np, planar_normals_f64_np, stats_dict)`.
    """
    if not has_native_unwrap():
        return False, None, None, None, None

    import numpy as np
    lib = _LOADER.lib

    v_arr = np.ascontiguousarray(verts_xyz, dtype=np.float64).reshape(-1)
    nv = v_arr.size // 3
    fo_arr = np.ascontiguousarray(face_vert_offsets, dtype=np.int32).reshape(-1)
    fi_arr = np.ascontiguousarray(face_vert_indices, dtype=np.int32).reshape(-1)
    nf = max(0, fo_arr.size - 1)
    ev_arr = np.ascontiguousarray(edge_verts, dtype=np.int32).reshape(-1)
    ne = ev_arr.size // 2
    if nv <= 0 or nf <= 0 or ne <= 0:
        return False, None, None, None, None

    es_arr = (
        np.ascontiguousarray(edge_sharp, dtype=np.uint8).reshape(-1)
        if edge_sharp is not None
        else np.zeros(ne, dtype=np.uint8)
    )
    fz_arr = (
        np.ascontiguousarray(face_zone, dtype=np.uint8).reshape(-1)
        if face_zone is not None
        else np.zeros(nf, dtype=np.uint8)
    )

    out_seam = np.zeros(ne, dtype=np.uint8)
    out_planar = np.zeros(nf, dtype=np.uint8)
    out_pnorm = np.zeros((nf, 3), dtype=np.float64)

    flags = 0
    if use_ao:
        flags |= BUV_UFLAG_USE_AO
    if cut_internal:
        flags |= BUV_UFLAG_CUT_INTERNAL
    if split_creases:
        flags |= BUV_UFLAG_SPLIT_CREASES
    if crown_t:
        flags |= BUV_UFLAG_CROWN_T
    if detach_parts:
        flags |= BUV_UFLAG_DETACH_PARTS
    if sensitive_parts:
        flags |= BUV_UFLAG_SENSITIVE_PARTS
    if back_spine:
        flags |= BUV_UFLAG_BACK_SPINE
    if split_distal:
        flags |= BUV_UFLAG_SPLIT_DISTAL
    if mid_limb:
        flags |= BUV_UFLAG_MID_LIMB

    cfg = BuvUnwrapConfig(
        abi_version=BUV_PACK_ABI_VERSION,
        variant_id=int(variant_id),
        num_threads=0,
        max_time_ms=int(max_time_ms),
        flags=flags,
        crease_deg=float(crease_deg),
        seam_side_sign=float(seam_side_sign),
    )
    stats = BuvUnwrapStats()

    ok = lib.buv_unwrap_compute_seams(
        ctypes.byref(cfg),
        v_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        nv,
        fo_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        fi_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nf,
        ev_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        es_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ne,
        fz_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_seam.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_planar.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_pnorm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(stats),
        cancel_token,
    )

    stats_dict = {
        "success": bool(ok and stats.success),
        "is_organic": bool(stats.is_organic),
        "creature_type": int(stats.creature_type),
        "num_charts": int(stats.num_charts),
        "num_seams": int(stats.num_seams),
        "num_appendages": int(stats.num_appendages),
        "threads_used": int(stats.threads_used),
        "cancelled": bool(stats.cancelled),
        "elapsed_ms": float(stats.elapsed_ms),
    }
    if not stats_dict["success"]:
        return False, None, None, None, stats_dict
    return True, out_seam, out_planar, out_pnorm, stats_dict


def load_seam_model(filepath):
    """Load a trained `better_uv_seam_net.bin` (BUVS v1) Edge-GNN model into the C++17 engine."""
    lib = _LOADER.lib
    if lib is None or not hasattr(lib, "buv_unwrap_load_seam_model") or not filepath:
        return False
    return bool(lib.buv_unwrap_load_seam_model(str(filepath).encode("utf-8")))


def has_seam_gnn():
    """Return True if the C++17 Edge-GNN neural seam predictor has weights loaded."""
    lib = _LOADER.lib
    if lib is None or not hasattr(lib, "buv_unwrap_has_seam_model"):
        return False
    return bool(lib.buv_unwrap_has_seam_model())


def extract_unwrap_features_native(
    verts_xyz,
    face_vert_offsets,
    face_vert_indices,
    edge_verts,
    edge_sharp=None,
    compute_probs=False,
):
    """
    Extract exact 16 pose/scale-invariant intrinsic edge features + Loop/Star edge graph
    directly from the C++17 DLL (100% zero train/inference feature skew!).
    Returns dict `{feats, is_manifold, loop_nbs, star_offsets, star_indices, probs}` or None.
    """
    lib = _LOADER.lib
    if lib is None or not hasattr(lib, "buv_unwrap_extract_features"):
        return None
    import numpy as np

    v_arr = np.ascontiguousarray(verts_xyz, dtype=np.float64).reshape(-1)
    nv = v_arr.size // 3
    fo_arr = np.ascontiguousarray(face_vert_offsets, dtype=np.int32).reshape(-1)
    fi_arr = np.ascontiguousarray(face_vert_indices, dtype=np.int32).reshape(-1)
    nf = max(0, fo_arr.size - 1)
    ev_arr = np.ascontiguousarray(edge_verts, dtype=np.int32).reshape(-1)
    ne = ev_arr.size // 2
    if nv <= 0 or nf <= 0 or ne <= 0:
        return None
    es_arr = (
        np.ascontiguousarray(edge_sharp, dtype=np.uint8).reshape(-1)
        if edge_sharp is not None
        else np.zeros(ne, dtype=np.uint8)
    )

    # Pass 1: query required star_indices size + populate fixed-size arrays
    feats = np.zeros((ne, 16), dtype=np.float32)
    is_man = np.zeros(ne, dtype=np.uint8)
    loop_nbs = np.full((ne, 2), -1, dtype=np.int32)
    star_off = np.zeros(ne + 1, dtype=np.int32)
    probs = np.zeros(ne, dtype=np.float32) if compute_probs else None

    # Pre-allocate generous buffer (14 * ne) to finish in 1 single C++ pass!
    cap = max(64, ne * 16)
    star_idx = np.zeros(cap, dtype=np.int32)
    req = int(lib.buv_unwrap_extract_features(
        v_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), nv,
        fo_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        fi_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), nf,
        ev_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        es_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ne,
        feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        is_man.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        loop_nbs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        star_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        star_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), cap,
        probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if probs is not None else None,
    ))
    if req < 0:
        return None
    if req > cap:
        star_idx = np.zeros(req, dtype=np.int32)
        req = int(lib.buv_unwrap_extract_features(
            v_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), nv,
            fo_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            fi_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), nf,
            ev_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            es_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ne,
            feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            is_man.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            loop_nbs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            star_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            star_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), req,
            probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if probs is not None else None,
        ))
        if req < 0:
            return None
    return {
        "feats": feats,
        "is_manifold": is_man,
        "loop_nbs": loop_nbs,
        "star_offsets": star_off,
        "star_indices": star_idx[:req].copy(),
        "probs": probs,
    }

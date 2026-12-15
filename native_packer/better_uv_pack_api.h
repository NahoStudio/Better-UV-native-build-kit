// Better UV Native Engine — Stable C ABI (v1)
// Covers both Multi-Thread/Vulkan Packing and Multi-Thread Universal Smart Unwrap.
// Copyright (c) 2026 Naho Studio. Licensed under GPL-3.0-or-later.

#ifndef BETTER_UV_PACK_API_H
#define BETTER_UV_PACK_API_H

#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
  #ifdef BUV_PACK_EXPORTS
    #define BUV_API __declspec(dllexport)
  #else
    #define BUV_API __declspec(dllimport)
  #endif
#else
  #define BUV_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define BUV_PACK_ABI_VERSION   1

// Backend selection
#define BUV_BACKEND_AUTO       0
#define BUV_BACKEND_CPU        1
#define BUV_BACKEND_VULKAN_GPU 2

// Capability bits
#define BUV_CAP_CPU_MT         (1 << 0)
#define BUV_CAP_VULKAN_GPU     (1 << 1)
#define BUV_CAP_VULKAN_SW      (1 << 2)
#define BUV_CAP_UNWRAP_NATIVE  (1 << 3)
#define BUV_CAP_SEAM_GNN       (1 << 4)

// Pack flags
#define BUV_FLAG_ALLOW_ROTATE  (1u << 0)
#define BUV_FLAG_KEEP_SCALE    (1u << 1)
#define BUV_FLAG_PIXEL_SNAP    (1u << 2)
#define BUV_FLAG_PRECISE_SHAPE (1u << 3)

// Unwrap flags
#define BUV_UFLAG_USE_AO          (1u << 0)
#define BUV_UFLAG_CUT_INTERNAL    (1u << 1)
#define BUV_UFLAG_SPLIT_CREASES   (1u << 2)
#define BUV_UFLAG_CROWN_T         (1u << 3)
#define BUV_UFLAG_DETACH_PARTS    (1u << 4)
#define BUV_UFLAG_SENSITIVE_PARTS (1u << 5)
#define BUV_UFLAG_BACK_SPINE      (1u << 6)
#define BUV_UFLAG_SPLIT_DISTAL    (1u << 7)
#define BUV_UFLAG_MID_LIMB        (1u << 8)

typedef struct BuvPackConfig {
    int32_t  abi_version;     // must equal BUV_PACK_ABI_VERSION
    int32_t  backend;         // BUV_BACKEND_*
    int32_t  num_threads;     // 0 = auto (hardware_concurrency)
    int32_t  num_tiles;       // 1..10 UDIM tiles
    int32_t  rot_steps;       // 1 (locked), 2, 4 (90 deg), 8 (45 deg), 16 (22.5 deg), 36 (10 deg), 72 (5 deg)
    int32_t  grid_res;        // 0 = auto, or 128..512
    int32_t  max_iterations;  // candidate ordering/heuristic search count
    int32_t  max_time_ms;     // 0 = unlimited; >0 = soft time budget in ms
    int32_t  seed;            // deterministic base RNG seed
    int32_t  tex_w;           // texture width (for pixel snap)
    int32_t  tex_h;           // texture height (for pixel snap)
    uint32_t flags;           // bitmask of BUV_FLAG_*
    double   margin;          // UV padding margin in [0.0, 0.25]
    double   tile_offset_u;   // U offset for BY_MATERIAL UDIM
    double   best_scale_hint; // lower-bound scale from previous Smart Pack batches (0.0 if none)
} BuvPackConfig;

typedef struct BuvIslandInput {
    int32_t tri_offset;       // start index in `tris_xy` (each triangle = 6 doubles)
    int32_t tri_count;        // triangle count for this island
    double  width;            // aligned local width (>0)
    double  height;           // aligned local height (>0)
    double  area;             // exact local UV area (>=0)
    int32_t is_fixed;         // 1 = frozen obstacle (TO_FREE mode), 0 = movable
    int32_t _pad0;
    double  fixed_px;         // frozen U origin (if is_fixed)
    double  fixed_py;         // frozen V origin (if is_fixed)
    double  fixed_rot_rad;    // frozen rotation radians (if is_fixed)
    double  fixed_scale;      // frozen scale (if is_fixed)
} BuvIslandInput;

typedef struct BuvIslandOutput {
    double  px;               // placed min-U in UV space (excluding half_m)
    double  py;               // placed min-V in UV space (excluding half_m)
    double  rot_rad;          // rotation angle in radians around local origin, re-anchored to rotated bbox min
    double  eff_scale;        // uniform scale applied to local coords
    int32_t tile_idx;         // tile index 0..num_tiles-1
    int32_t valid;            // 1 if placed, 0 if failed
} BuvIslandOutput;

typedef struct BuvPackStats {
    int32_t success;
    int32_t backend_used;     // BUV_BACKEND_CPU or BUV_BACKEND_VULKAN_GPU
    int32_t threads_used;
    int32_t iterations_done;
    int32_t cancelled;
    int32_t grid_res_used;
    double  best_scale;
    double  coverage_pct;
    double  elapsed_ms;
} BuvPackStats;

typedef struct BuvUnwrapConfig {
    int32_t  abi_version;     // must equal BUV_PACK_ABI_VERSION
    int32_t  variant_id;      // 0..11 Smart Unwrap layout variant
    int32_t  num_threads;     // 0 = auto (hardware_concurrency)
    int32_t  max_time_ms;     // 0 = unlimited; >0 soft timeout guard
    uint32_t flags;           // bitmask of BUV_UFLAG_*
    double   crease_deg;      // hard-surface dihedral split threshold (deg)
    double   seam_side_sign;  // +1.0 or -1.0 preferred seam side
} BuvUnwrapConfig;

typedef struct BuvUnwrapStats {
    int32_t success;
    int32_t is_organic;       // 1 if shell classified organic, 0 if hard-surface
    int32_t creature_type;    // 0=hard_surface, 1=organic_simple, 2=biped, 3=quadruped_or_winged
    int32_t num_charts;
    int32_t num_seams;
    int32_t num_appendages;
    int32_t threads_used;
    int32_t cancelled;
    double  elapsed_ms;
} BuvUnwrapStats;

BUV_API int32_t buv_get_abi_version(void);
BUV_API int32_t buv_get_capabilities(char* out_name, int32_t max_len);

BUV_API void*   buv_create_cancel_token(void);
BUV_API void    buv_request_cancel(void* token);
BUV_API void    buv_destroy_cancel_token(void* token);

BUV_API int32_t buv_pack_run(
    const BuvPackConfig*   cfg,
    const BuvIslandInput*  islands,
    int32_t                num_islands,
    const double*          tris_xy,
    int32_t                num_tris,
    BuvIslandOutput*       out_placements,
    BuvPackStats*          out_stats,
    void*                  cancel_token
);

BUV_API int32_t buv_unwrap_compute_seams(
    const BuvUnwrapConfig* cfg,
    const double*          verts_xyz,
    int32_t                num_verts,
    const int32_t*         face_vert_offsets,
    const int32_t*         face_vert_indices,
    int32_t                num_faces,
    const int32_t*         edge_verts,
    const uint8_t*         edge_sharp,
    int32_t                num_edges,
    const uint8_t*         face_zone,
    uint8_t*               out_edge_seam,
    uint8_t*               out_face_planar,
    double*                out_planar_normals,
    BuvUnwrapStats*        out_stats,
    void*                  cancel_token
);

BUV_API int32_t buv_unwrap_load_seam_model(const char* filepath);
BUV_API int32_t buv_unwrap_has_seam_model(void);

// Extracts the exact 16 pose/scale-invariant intrinsic edge features & Loop+Star edge graph
// used by the C++17 Edge-GNN (guarantees ZERO train/inference feature skew!).
// If `out_star_indices` is NULL or `max_star_indices` is 0, returns required `star_indices` count.
// If `out_edge_probs` is non-NULL and a model is loaded, writes neural seam probabilities in [0, 1].
BUV_API int32_t buv_unwrap_extract_features(
    const double*          verts_xyz,
    int32_t                num_verts,
    const int32_t*         face_vert_offsets,
    const int32_t*         face_vert_indices,
    int32_t                num_faces,
    const int32_t*         edge_verts,
    const uint8_t*         edge_sharp,
    int32_t                num_edges,
    float*                 out_edge_feats,
    uint8_t*               out_edge_manifold,
    int32_t*               out_loop_nbs,
    int32_t*               out_star_offsets,
    int32_t*               out_star_indices,
    int32_t                max_star_indices,
    float*                 out_edge_probs
);

#ifdef __cplusplus
}
#endif

#endif // BETTER_UV_PACK_API_H

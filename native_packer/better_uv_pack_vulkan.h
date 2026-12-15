// Better UV Native Packer — Phase 4 Vulkan Compute GPU Backend Interface
// Copyright (c) 2026 Naho Studio. Licensed under GPL-3.0-or-later.

#ifndef BETTER_UV_PACK_VULKAN_H
#define BETTER_UV_PACK_VULKAN_H

#include <cstdint>
#include <string>
#include <vector>

namespace buv_vk {

struct GpuRotMask {
    int bw = 0;
    int bh = 0;
    int words32 = 0;
    std::vector<uint32_t> rows32; // bh * words32
};

struct GpuPlacementResult {
    bool found = false;
    int rot_idx = -1;
    int gx = 0;
    int gy = 0;
    uint32_t best_key = 0xFFFFFFFFu;
};

struct GpuDeviceInfo {
    bool available = false;    // Any usable Vulkan compute device found
    bool is_hardware = false;  // True for Discrete / Integrated / Virtual GPU; False for software CPU (Lavapipe/SwiftShader)
    int  device_type = 0;      // 1=Integrated, 2=Discrete, 3=Virtual, 4=CPU
    std::string device_name;
};

// Thread-safe lazy probe of Vulkan compute hardware (loads vulkan-1.dll / libMoltenVK.dylib / libvulkan.so.1 dynamically).
GpuDeviceInfo query_device_info();

// Thread-safe GPU placement evaluator: tests ALL (x, y, rot_idx) in parallel on Vulkan Compute!
// `occ64` has `grid_res * ((grid_res + 63) / 64)` uint64_t words; converted to uint32_t internally.
bool eval_island_on_gpu(
    bool allow_software_vk,
    int grid_res,
    int border_cells,
    int heuristic,
    int max_used_x,
    int max_used_y,
    const uint64_t* occ64,
    int occ64_words_per_row,
    const std::vector<GpuRotMask>& rots,
    GpuPlacementResult& out_res
);

} // namespace buv_vk

#endif // BETTER_UV_PACK_VULKAN_H

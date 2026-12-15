// Better UV Native Packer — Phase 4 Vulkan 1.1 Compute GPU Backend (Zero-SDK Dynamic Loader)
// Runs `pack_eval_spv.h` on NVIDIA, AMD, Intel, Apple Silicon (MoltenVK), and Mesa Lavapipe.
// Zero compile-time Vulkan SDK required; zero runtime crash if Vulkan is absent on the host PC.
// Copyright (c) 2026 Naho Studio. Licensed under GPL-3.0-or-later.

#include "better_uv_pack_vulkan.h"
#include "buv_vk_min.h"
#include "pack_eval_spv.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <vector>

#if defined(_WIN32)
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
#else
  #include <dlfcn.h>
#endif

namespace buv_vk {

namespace {

constexpr uint32_t kMaxRots = 72u;
constexpr uint32_t kMaxGrid = 512u;
constexpr uint32_t kMaxW32 = (kMaxGrid + 31u) / 32u; // 16 uint32 words per row
constexpr size_t   kOccBufBytes  = static_cast<size_t>(kMaxGrid) * kMaxW32 * sizeof(uint32_t); // 32 KB
constexpr size_t   kMetaBufBytes = static_cast<size_t>(kMaxRots) * 4u * sizeof(uint32_t);      // 1152 B
constexpr size_t   kOutBufBytes  = static_cast<size_t>(kMaxRots) * sizeof(uint32_t);           // 288 B
constexpr size_t   kInitMaskBufBytes = 2u * 1024u * 1024u;                                     // 2 MB (grows if needed)

struct PushConstants {
    uint32_t grid_res;
    uint32_t w32;
    uint32_t border;
    uint32_t lim_hi;
    uint32_t heuristic;
    uint32_t max_used_x;
    uint32_t max_used_y;
    uint32_t n_rots;
};

struct MappedBuffer {
    BuvVkBuffer       buf = BUV_VK_NULL_HANDLE;
    BuvVkDeviceMemory mem = BUV_VK_NULL_HANDLE;
    void*             mapped = nullptr;
    size_t            capacity = 0;
};

struct VkApi {
#if defined(_WIN32)
    HMODULE lib = nullptr;
#else
    void* lib = nullptr;
#endif
    PFN_buv_vkGetInstanceProcAddr                  getInstanceProcAddr = nullptr;
    PFN_buv_vkGetDeviceProcAddr                    getDeviceProcAddr = nullptr;
    PFN_buv_vkCreateInstance                       createInstance = nullptr;
    PFN_buv_vkDestroyInstance                      destroyInstance = nullptr;
    PFN_buv_vkEnumeratePhysicalDevices             enumeratePhysicalDevices = nullptr;
    PFN_buv_vkGetPhysicalDeviceProperties          getPhysicalDeviceProperties = nullptr;
    PFN_buv_vkGetPhysicalDeviceQueueFamilyProperties getPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_buv_vkGetPhysicalDeviceMemoryProperties    getPhysicalDeviceMemoryProperties = nullptr;
    PFN_buv_vkCreateDevice                         createDevice = nullptr;
    PFN_buv_vkDestroyDevice                        destroyDevice = nullptr;
    PFN_buv_vkGetDeviceQueue                       getDeviceQueue = nullptr;
    PFN_buv_vkDeviceWaitIdle                       deviceWaitIdle = nullptr;
    PFN_buv_vkCreateBuffer                         createBuffer = nullptr;
    PFN_buv_vkDestroyBuffer                        destroyBuffer = nullptr;
    PFN_buv_vkGetBufferMemoryRequirements          getBufferMemoryRequirements = nullptr;
    PFN_buv_vkAllocateMemory                       allocateMemory = nullptr;
    PFN_buv_vkFreeMemory                           freeMemory = nullptr;
    PFN_buv_vkBindBufferMemory                     bindBufferMemory = nullptr;
    PFN_buv_vkMapMemory                            mapMemory = nullptr;
    PFN_buv_vkUnmapMemory                          unmapMemory = nullptr;
    PFN_buv_vkCreateShaderModule                   createShaderModule = nullptr;
    PFN_buv_vkDestroyShaderModule                  destroyShaderModule = nullptr;
    PFN_buv_vkCreateDescriptorSetLayout            createDescriptorSetLayout = nullptr;
    PFN_buv_vkDestroyDescriptorSetLayout           destroyDescriptorSetLayout = nullptr;
    PFN_buv_vkCreatePipelineLayout                 createPipelineLayout = nullptr;
    PFN_buv_vkDestroyPipelineLayout                destroyPipelineLayout = nullptr;
    PFN_buv_vkCreateComputePipelines               createComputePipelines = nullptr;
    PFN_buv_vkDestroyPipeline                      destroyPipeline = nullptr;
    PFN_buv_vkCreateDescriptorPool                 createDescriptorPool = nullptr;
    PFN_buv_vkDestroyDescriptorPool                destroyDescriptorPool = nullptr;
    PFN_buv_vkAllocateDescriptorSets               allocateDescriptorSets = nullptr;
    PFN_buv_vkUpdateDescriptorSets                 updateDescriptorSets = nullptr;
    PFN_buv_vkCreateCommandPool                    createCommandPool = nullptr;
    PFN_buv_vkDestroyCommandPool                   destroyCommandPool = nullptr;
    PFN_buv_vkAllocateCommandBuffers               allocateCommandBuffers = nullptr;
    PFN_buv_vkResetCommandBuffer                   resetCommandBuffer = nullptr;
    PFN_buv_vkBeginCommandBuffer                   beginCommandBuffer = nullptr;
    PFN_buv_vkEndCommandBuffer                     endCommandBuffer = nullptr;
    PFN_buv_vkCmdBindPipeline                      cmdBindPipeline = nullptr;
    PFN_buv_vkCmdBindDescriptorSets                cmdBindDescriptorSets = nullptr;
    PFN_buv_vkCmdPushConstants                     cmdPushConstants = nullptr;
    PFN_buv_vkCmdDispatch                          cmdDispatch = nullptr;
    PFN_buv_vkCreateFence                          createFence = nullptr;
    PFN_buv_vkDestroyFence                         destroyFence = nullptr;
    PFN_buv_vkResetFences                          resetFences = nullptr;
    PFN_buv_vkWaitForFences                        waitForFences = nullptr;
    PFN_buv_vkQueueSubmit                          queueSubmit = nullptr;

    bool load_library() {
        if (lib) return true;
#if defined(_WIN32)
        lib = LoadLibraryA("vulkan-1.dll");
        if (!lib) return false;
        getInstanceProcAddr = reinterpret_cast<PFN_buv_vkGetInstanceProcAddr>(
            GetProcAddress(lib, "vkGetInstanceProcAddr")
        );
#elif defined(__APPLE__)
        const char* cands[] = {
            "libvulkan.1.dylib",
            "libMoltenVK.dylib",
            "/usr/local/lib/libvulkan.1.dylib",
            "/opt/homebrew/lib/libvulkan.1.dylib",
            "/usr/local/lib/libMoltenVK.dylib",
            "/opt/homebrew/lib/libMoltenVK.dylib"
        };
        for (const char* path : cands) {
            lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
            if (lib) break;
        }
        if (!lib) return false;
        getInstanceProcAddr = reinterpret_cast<PFN_buv_vkGetInstanceProcAddr>(dlsym(lib, "vkGetInstanceProcAddr"));
#else
        const char* cands[] = {"libvulkan.so.1", "libvulkan.so"};
        for (const char* path : cands) {
            lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
            if (lib) break;
        }
        if (!lib) return false;
        getInstanceProcAddr = reinterpret_cast<PFN_buv_vkGetInstanceProcAddr>(dlsym(lib, "vkGetInstanceProcAddr"));
#endif
        if (!getInstanceProcAddr) return false;
        createInstance = reinterpret_cast<PFN_buv_vkCreateInstance>(getInstanceProcAddr(nullptr, "vkCreateInstance"));
        return createInstance != nullptr;
    }

    template <typename Fn>
    bool load_inst_fn(BuvVkInstance inst, const char* name, Fn& out) {
        out = reinterpret_cast<Fn>(getInstanceProcAddr(inst, name));
        return out != nullptr;
    }

    template <typename Fn>
    bool load_dev_fn(BuvVkDevice dev, const char* name, Fn& out) {
        out = reinterpret_cast<Fn>(getDeviceProcAddr(dev, name));
        return out != nullptr;
    }

    bool load_instance_procs(BuvVkInstance inst) {
        return load_inst_fn(inst, "vkDestroyInstance", destroyInstance)
            && load_inst_fn(inst, "vkEnumeratePhysicalDevices", enumeratePhysicalDevices)
            && load_inst_fn(inst, "vkGetPhysicalDeviceProperties", getPhysicalDeviceProperties)
            && load_inst_fn(inst, "vkGetPhysicalDeviceQueueFamilyProperties", getPhysicalDeviceQueueFamilyProperties)
            && load_inst_fn(inst, "vkGetPhysicalDeviceMemoryProperties", getPhysicalDeviceMemoryProperties)
            && load_inst_fn(inst, "vkCreateDevice", createDevice)
            && load_inst_fn(inst, "vkGetDeviceProcAddr", getDeviceProcAddr);
    }

    bool load_device_procs(BuvVkDevice dev) {
        return load_dev_fn(dev, "vkDestroyDevice", destroyDevice)
            && load_dev_fn(dev, "vkGetDeviceQueue", getDeviceQueue)
            && load_dev_fn(dev, "vkDeviceWaitIdle", deviceWaitIdle)
            && load_dev_fn(dev, "vkCreateBuffer", createBuffer)
            && load_dev_fn(dev, "vkDestroyBuffer", destroyBuffer)
            && load_dev_fn(dev, "vkGetBufferMemoryRequirements", getBufferMemoryRequirements)
            && load_dev_fn(dev, "vkAllocateMemory", allocateMemory)
            && load_dev_fn(dev, "vkFreeMemory", freeMemory)
            && load_dev_fn(dev, "vkBindBufferMemory", bindBufferMemory)
            && load_dev_fn(dev, "vkMapMemory", mapMemory)
            && load_dev_fn(dev, "vkUnmapMemory", unmapMemory)
            && load_dev_fn(dev, "vkCreateShaderModule", createShaderModule)
            && load_dev_fn(dev, "vkDestroyShaderModule", destroyShaderModule)
            && load_dev_fn(dev, "vkCreateDescriptorSetLayout", createDescriptorSetLayout)
            && load_dev_fn(dev, "vkDestroyDescriptorSetLayout", destroyDescriptorSetLayout)
            && load_dev_fn(dev, "vkCreatePipelineLayout", createPipelineLayout)
            && load_dev_fn(dev, "vkDestroyPipelineLayout", destroyPipelineLayout)
            && load_dev_fn(dev, "vkCreateComputePipelines", createComputePipelines)
            && load_dev_fn(dev, "vkDestroyPipeline", destroyPipeline)
            && load_dev_fn(dev, "vkCreateDescriptorPool", createDescriptorPool)
            && load_dev_fn(dev, "vkDestroyDescriptorPool", destroyDescriptorPool)
            && load_dev_fn(dev, "vkAllocateDescriptorSets", allocateDescriptorSets)
            && load_dev_fn(dev, "vkUpdateDescriptorSets", updateDescriptorSets)
            && load_dev_fn(dev, "vkCreateCommandPool", createCommandPool)
            && load_dev_fn(dev, "vkDestroyCommandPool", destroyCommandPool)
            && load_dev_fn(dev, "vkAllocateCommandBuffers", allocateCommandBuffers)
            && load_dev_fn(dev, "vkResetCommandBuffer", resetCommandBuffer)
            && load_dev_fn(dev, "vkBeginCommandBuffer", beginCommandBuffer)
            && load_dev_fn(dev, "vkEndCommandBuffer", endCommandBuffer)
            && load_dev_fn(dev, "vkCmdBindPipeline", cmdBindPipeline)
            && load_dev_fn(dev, "vkCmdBindDescriptorSets", cmdBindDescriptorSets)
            && load_dev_fn(dev, "vkCmdPushConstants", cmdPushConstants)
            && load_dev_fn(dev, "vkCmdDispatch", cmdDispatch)
            && load_dev_fn(dev, "vkCreateFence", createFence)
            && load_dev_fn(dev, "vkDestroyFence", destroyFence)
            && load_dev_fn(dev, "vkResetFences", resetFences)
            && load_dev_fn(dev, "vkWaitForFences", waitForFences)
            && load_dev_fn(dev, "vkQueueSubmit", queueSubmit);
    }
};

class VulkanPackEngine {
public:
    std::mutex mtx;
    bool initialized = false;
    bool ready = false;
    GpuDeviceInfo info{};

    VkApi vk;
    BuvVkInstance            instance = nullptr;
    BuvVkPhysicalDevice      phys_dev = nullptr;
    BuvVkDevice              device = nullptr;
    BuvVkQueue               queue = nullptr;
    uint32_t                 queue_family = 0;
    BuvVkPhysicalDeviceMemoryProperties mem_props{};

    BuvVkShaderModule        shader = BUV_VK_NULL_HANDLE;
    BuvVkDescriptorSetLayout dsl = BUV_VK_NULL_HANDLE;
    BuvVkPipelineLayout      pipe_layout = BUV_VK_NULL_HANDLE;
    BuvVkPipeline            pipeline = BUV_VK_NULL_HANDLE;
    BuvVkDescriptorPool      desc_pool = BUV_VK_NULL_HANDLE;
    BuvVkDescriptorSet       desc_set = BUV_VK_NULL_HANDLE;
    BuvVkCommandPool         cmd_pool = BUV_VK_NULL_HANDLE;
    BuvVkCommandBuffer       cmd_buf = nullptr;
    BuvVkFence               fence = BUV_VK_NULL_HANDLE;

    MappedBuffer occ_buf{};
    MappedBuffer mask_buf{};
    MappedBuffer meta_buf{};
    MappedBuffer out_buf{};

    ~VulkanPackEngine() {
#if !defined(_WIN32)
        shutdown();
#endif
    }

    void destroy_buffer(MappedBuffer& mb) {
        if (!device) return;
        if (mb.mapped && mb.mem != BUV_VK_NULL_HANDLE) {
            vk.unmapMemory(device, mb.mem);
            mb.mapped = nullptr;
        }
        if (mb.buf != BUV_VK_NULL_HANDLE) {
            vk.destroyBuffer(device, mb.buf, nullptr);
            mb.buf = BUV_VK_NULL_HANDLE;
        }
        if (mb.mem != BUV_VK_NULL_HANDLE) {
            vk.freeMemory(device, mb.mem, nullptr);
            mb.mem = BUV_VK_NULL_HANDLE;
        }
        mb.capacity = 0;
    }

    int32_t find_memory_type(uint32_t type_bits, BuvVkFlags required_flags, BuvVkFlags preferred_flags) const {
        int32_t fallback = -1;
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) == 0u) continue;
            BuvVkFlags f = mem_props.memoryTypes[i].propertyFlags;
            if ((f & required_flags) == required_flags) {
                if ((f & preferred_flags) == preferred_flags) return static_cast<int32_t>(i);
                if (fallback < 0) fallback = static_cast<int32_t>(i);
            }
        }
        return fallback;
    }

    bool create_mapped_storage_buffer(size_t size_bytes, MappedBuffer& out_mb) {
        destroy_buffer(out_mb);
        BuvVkBufferCreateInfo bci{};
        bci.sType = BUV_VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = static_cast<BuvVkDeviceSize>(size_bytes);
        bci.usage = BUV_VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = BUV_VK_SHARING_MODE_EXCLUSIVE;
        if (vk.createBuffer(device, &bci, nullptr, &out_mb.buf) != BUV_VK_SUCCESS) return false;

        BuvVkMemoryRequirements req{};
        vk.getBufferMemoryRequirements(device, out_mb.buf, &req);

        int32_t mt = find_memory_type(
            req.memoryTypeBits,
            BUV_VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | BUV_VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            BUV_VK_MEMORY_PROPERTY_HOST_CACHED_BIT
        );
        if (mt < 0) {
            destroy_buffer(out_mb);
            return false;
        }

        BuvVkMemoryAllocateInfo mai{};
        mai.sType = BUV_VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = static_cast<uint32_t>(mt);
        if (vk.allocateMemory(device, &mai, nullptr, &out_mb.mem) != BUV_VK_SUCCESS) {
            destroy_buffer(out_mb);
            return false;
        }
        if (vk.bindBufferMemory(device, out_mb.buf, out_mb.mem, 0) != BUV_VK_SUCCESS) {
            destroy_buffer(out_mb);
            return false;
        }
        if (vk.mapMemory(device, out_mb.mem, 0, BUV_VK_WHOLE_SIZE, 0, &out_mb.mapped) != BUV_VK_SUCCESS) {
            destroy_buffer(out_mb);
            return false;
        }
        out_mb.capacity = size_bytes;
        return true;
    }

    void update_descriptor_bindings() {
        BuvVkDescriptorBufferInfo infos[4] = {
            {occ_buf.buf, 0, BUV_VK_WHOLE_SIZE},
            {mask_buf.buf, 0, BUV_VK_WHOLE_SIZE},
            {meta_buf.buf, 0, BUV_VK_WHOLE_SIZE},
            {out_buf.buf, 0, BUV_VK_WHOLE_SIZE},
        };
        BuvVkWriteDescriptorSet writes[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            writes[i].sType = BUV_VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = desc_set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = BUV_VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vk.updateDescriptorSets(device, 4, writes, 0, nullptr);
    }

    void shutdown() {
        if (device) {
            vk.deviceWaitIdle(device);
            destroy_buffer(occ_buf);
            destroy_buffer(mask_buf);
            destroy_buffer(meta_buf);
            destroy_buffer(out_buf);
            if (fence != BUV_VK_NULL_HANDLE) { vk.destroyFence(device, fence, nullptr); fence = BUV_VK_NULL_HANDLE; }
            if (cmd_pool != BUV_VK_NULL_HANDLE) { vk.destroyCommandPool(device, cmd_pool, nullptr); cmd_pool = BUV_VK_NULL_HANDLE; }
            if (desc_pool != BUV_VK_NULL_HANDLE) { vk.destroyDescriptorPool(device, desc_pool, nullptr); desc_pool = BUV_VK_NULL_HANDLE; }
            if (pipeline != BUV_VK_NULL_HANDLE) { vk.destroyPipeline(device, pipeline, nullptr); pipeline = BUV_VK_NULL_HANDLE; }
            if (pipe_layout != BUV_VK_NULL_HANDLE) { vk.destroyPipelineLayout(device, pipe_layout, nullptr); pipe_layout = BUV_VK_NULL_HANDLE; }
            if (dsl != BUV_VK_NULL_HANDLE) { vk.destroyDescriptorSetLayout(device, dsl, nullptr); dsl = BUV_VK_NULL_HANDLE; }
            if (shader != BUV_VK_NULL_HANDLE) { vk.destroyShaderModule(device, shader, nullptr); shader = BUV_VK_NULL_HANDLE; }
            vk.destroyDevice(device, nullptr);
            device = nullptr;
        }
        if (instance) {
            vk.destroyInstance(instance, nullptr);
            instance = nullptr;
        }
        ready = false;
    }

    bool ensure_init() {
        if (initialized) return ready;
        initialized = true;
        ready = false;
        info = GpuDeviceInfo{};

        if (!vk.load_library()) return false;

        BuvVkApplicationInfo app{};
        app.sType = BUV_VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "BetterUV";
        app.applicationVersion = 1;
        app.pEngineName = "BetterUVPack";
        app.engineVersion = 1;
        app.apiVersion = BUV_VK_API_VERSION_1_0;

        BuvVkInstanceCreateInfo ici{};
        ici.sType = BUV_VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;

#if defined(__APPLE__)
        // On macOS MoltenVK via Vulkan Loader, try portability enumeration first, then plain instance
        const char* port_ext = "VK_KHR_portability_enumeration";
        ici.flags = BUV_VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        ici.enabledExtensionCount = 1;
        ici.ppEnabledExtensionNames = &port_ext;
        if (vk.createInstance(&ici, nullptr, &instance) != BUV_VK_SUCCESS) {
            ici.flags = 0;
            ici.enabledExtensionCount = 0;
            ici.ppEnabledExtensionNames = nullptr;
            if (vk.createInstance(&ici, nullptr, &instance) != BUV_VK_SUCCESS) return false;
        }
#else
        if (vk.createInstance(&ici, nullptr, &instance) != BUV_VK_SUCCESS) return false;
#endif
        if (!vk.load_instance_procs(instance)) { shutdown(); return false; }

        uint32_t dev_cnt = 0;
        if (vk.enumeratePhysicalDevices(instance, &dev_cnt, nullptr) != BUV_VK_SUCCESS || dev_cnt == 0) {
            shutdown();
            return false;
        }
        std::vector<BuvVkPhysicalDevice> devs(dev_cnt);
        vk.enumeratePhysicalDevices(instance, &dev_cnt, devs.data());

        // Rank physical devices: Discrete GPU (100) > Integrated GPU (80) > Virtual GPU (50) > CPU (10)
        auto score_type = [](int32_t t) -> int {
            if (t == BUV_VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) return 100;
            if (t == BUV_VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) return 80;
            if (t == BUV_VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) return 50;
            if (t == BUV_VK_PHYSICAL_DEVICE_TYPE_CPU) return 10;
            return 20;
        };

        int best_rank = -1;
        BuvVkPhysicalDevice best_pd = nullptr;
        uint32_t best_qf = 0;
        BuvVkPhysicalDeviceProperties best_props{};

        for (BuvVkPhysicalDevice pd : devs) {
            BuvVkPhysicalDeviceProperties props{};
            vk.getPhysicalDeviceProperties(pd, &props);

            uint32_t qf_cnt = 0;
            vk.getPhysicalDeviceQueueFamilyProperties(pd, &qf_cnt, nullptr);
            if (qf_cnt == 0) continue;
            std::vector<BuvVkQueueFamilyProperties> qfs(qf_cnt);
            vk.getPhysicalDeviceQueueFamilyProperties(pd, &qf_cnt, qfs.data());

            int32_t chosen_qf = -1;
            for (uint32_t q = 0; q < qf_cnt; ++q) {
                if ((qfs[q].queueFlags & BUV_VK_QUEUE_COMPUTE_BIT) && qfs[q].queueCount > 0) {
                    chosen_qf = static_cast<int32_t>(q);
                    break;
                }
            }
            if (chosen_qf < 0) continue;

            int rk = score_type(props.deviceType);
            if (rk > best_rank) {
                best_rank = rk;
                best_pd = pd;
                best_qf = static_cast<uint32_t>(chosen_qf);
                best_props = props;
            }
        }

        if (!best_pd) { shutdown(); return false; }
        phys_dev = best_pd;
        queue_family = best_qf;
        vk.getPhysicalDeviceMemoryProperties(phys_dev, &mem_props);

        float prio = 1.0f;
        BuvVkDeviceQueueCreateInfo qci{};
        qci.sType = BUV_VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        BuvVkDeviceCreateInfo dci{};
        dci.sType = BUV_VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;

        if (vk.createDevice(phys_dev, &dci, nullptr, &device) != BUV_VK_SUCCESS) {
            shutdown();
            return false;
        }
        if (!vk.load_device_procs(device)) { shutdown(); return false; }
        vk.getDeviceQueue(device, queue_family, 0, &queue);

        // Create Compute Shader Module from embedded SPIR-V 1.0 bytecode
        BuvVkShaderModuleCreateInfo smci{};
        smci.sType = BUV_VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = sizeof(kBuvPackEvalSpv);
        smci.pCode = kBuvPackEvalSpv;
        if (vk.createShaderModule(device, &smci, nullptr, &shader) != BUV_VK_SUCCESS) {
            shutdown();
            return false;
        }

        // Descriptor Set Layout: 4 Storage Buffers (bindings 0..3)
        BuvVkDescriptorSetLayoutBinding bindings[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = BUV_VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = BUV_VK_SHADER_STAGE_COMPUTE_BIT;
        }
        BuvVkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = BUV_VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 4;
        dslci.pBindings = bindings;
        if (vk.createDescriptorSetLayout(device, &dslci, nullptr, &dsl) != BUV_VK_SUCCESS) {
            shutdown();
            return false;
        }

        // Pipeline Layout with 32-byte PushConstants
        BuvVkPushConstantRange pcr{};
        pcr.stageFlags = BUV_VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = sizeof(PushConstants);
        BuvVkPipelineLayoutCreateInfo plci{};
        plci.sType = BUV_VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (vk.createPipelineLayout(device, &plci, nullptr, &pipe_layout) != BUV_VK_SUCCESS) {
            shutdown();
            return false;
        }

        // Compute Pipeline
        BuvVkComputePipelineCreateInfo cpci{};
        cpci.sType = BUV_VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = BUV_VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = BUV_VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = shader;
        cpci.stage.pName = "main";
        cpci.layout = pipe_layout;
        if (vk.createComputePipelines(device, BUV_VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline) != BUV_VK_SUCCESS) {
            shutdown();
            return false;
        }

        // Descriptor Pool + Set
        BuvVkDescriptorPoolSize dps{};
        dps.type = BUV_VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        dps.descriptorCount = 4;
        BuvVkDescriptorPoolCreateInfo dpci{};
        dpci.sType = BUV_VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &dps;
        if (vk.createDescriptorPool(device, &dpci, nullptr, &desc_pool) != BUV_VK_SUCCESS) {
            shutdown();
            return false;
        }
        BuvVkDescriptorSetAllocateInfo dsai{};
        dsai.sType = BUV_VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        if (vk.allocateDescriptorSets(device, &dsai, &desc_set) != BUV_VK_SUCCESS) {
            shutdown();
            return false;
        }

        // Command Pool, Buffer, Fence
        BuvVkCommandPoolCreateInfo cmdpci{};
        cmdpci.sType = BUV_VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cmdpci.flags = BUV_VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cmdpci.queueFamilyIndex = queue_family;
        if (vk.createCommandPool(device, &cmdpci, nullptr, &cmd_pool) != BUV_VK_SUCCESS) {
            shutdown();
            return false;
        }
        BuvVkCommandBufferAllocateInfo cbai{};
        cbai.sType = BUV_VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool;
        cbai.level = BUV_VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (vk.allocateCommandBuffers(device, &cbai, &cmd_buf) != BUV_VK_SUCCESS) {
            shutdown();
            return false;
        }
        BuvVkFenceCreateInfo fci{};
        fci.sType = BUV_VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vk.createFence(device, &fci, nullptr, &fence) != BUV_VK_SUCCESS) {
            shutdown();
            return false;
        }

        // Persistent mapped host-coherent storage buffers
        if (!create_mapped_storage_buffer(kOccBufBytes, occ_buf) ||
            !create_mapped_storage_buffer(kInitMaskBufBytes, mask_buf) ||
            !create_mapped_storage_buffer(kMetaBufBytes, meta_buf) ||
            !create_mapped_storage_buffer(kOutBufBytes, out_buf)) {
            shutdown();
            return false;
        }
        update_descriptor_bindings();

        info.available = true;
        info.device_type = best_props.deviceType;
        info.is_hardware = (best_props.deviceType == BUV_VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
                            best_props.deviceType == BUV_VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
                            best_props.deviceType == BUV_VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU);
        info.device_name = std::string(best_props.deviceName);
        ready = true;
        return true;
    }

    bool eval_island(
        bool allow_software_vk,
        int grid_res,
        int border_cells,
        int heuristic,
        int max_used_x,
        int max_used_y,
        const uint64_t* occ64,
        int occ64_w,
        const std::vector<GpuRotMask>& rots,
        GpuPlacementResult& out_res
    ) {
        out_res = GpuPlacementResult{};
        if (!ensure_init()) return false;
        if (!allow_software_vk && !info.is_hardware) return false;
        if (grid_res <= 0 || grid_res > static_cast<int>(kMaxGrid)) return false;

        const uint32_t n_rots = static_cast<uint32_t>((std::min<size_t>)(rots.size(), kMaxRots));
        if (n_rots == 0u) return true;

        const uint32_t w32 = static_cast<uint32_t>((grid_res + 31) >> 5);
        const uint32_t lim_hi = static_cast<uint32_t>(grid_res - border_cells);
        const uint32_t span = (lim_hi > static_cast<uint32_t>(border_cells)) ? (lim_hi - static_cast<uint32_t>(border_cells)) : 0u;
        if (span == 0u) return true;

        // 1. Pack 64-bit tile occupancy into 32-bit GPU occupancy buffer
        uint32_t* occ_dst = static_cast<uint32_t*>(occ_buf.mapped);
        for (int y = 0; y < grid_res; ++y) {
            const uint64_t* src_row = occ64 + static_cast<size_t>(y) * occ64_w;
            uint32_t* dst_row = occ_dst + static_cast<size_t>(y) * w32;
            for (uint32_t w = 0; w < w32; ++w) {
                uint64_t word64 = src_row[w >> 1];
                dst_row[w] = (w & 1u) ? static_cast<uint32_t>(word64 >> 32) : static_cast<uint32_t>(word64 & 0xFFFFFFFFULL);
            }
        }

        // 2. Pack all rotation masks + metadata
        size_t total_mask_words = 0;
        for (uint32_t r = 0; r < n_rots; ++r) {
            total_mask_words += rots[r].rows32.size();
        }
        size_t needed_mask_bytes = (std::max<size_t>)(64u, total_mask_words * sizeof(uint32_t));
        if (needed_mask_bytes > mask_buf.capacity) {
            if (!create_mapped_storage_buffer(needed_mask_bytes * 2u, mask_buf)) return false;
            update_descriptor_bindings();
        }

        uint32_t* mask_dst = static_cast<uint32_t*>(mask_buf.mapped);
        uint32_t* meta_dst = static_cast<uint32_t*>(meta_buf.mapped);
        uint32_t* out_dst  = static_cast<uint32_t*>(out_buf.mapped);

        uint32_t cursor = 0;
        bool any_valid = false;
        for (uint32_t r = 0; r < n_rots; ++r) {
            out_dst[r] = 0xFFFFFFFFu;
            const auto& rm = rots[r];
            if (rm.bw > 0 && rm.bh > 0 && !rm.rows32.empty()) {
                meta_dst[r * 4u + 0u] = static_cast<uint32_t>(rm.bw);
                meta_dst[r * 4u + 1u] = static_cast<uint32_t>(rm.bh);
                meta_dst[r * 4u + 2u] = static_cast<uint32_t>(rm.words32);
                meta_dst[r * 4u + 3u] = cursor;
                std::memcpy(mask_dst + cursor, rm.rows32.data(), rm.rows32.size() * sizeof(uint32_t));
                cursor += static_cast<uint32_t>(rm.rows32.size());
                any_valid = true;
            } else {
                meta_dst[r * 4u + 0u] = 0u;
                meta_dst[r * 4u + 1u] = 0u;
                meta_dst[r * 4u + 2u] = 0u;
                meta_dst[r * 4u + 3u] = 0u;
            }
        }
        if (!any_valid) return true;

        // 3. Record & dispatch compute shader!
        vk.resetCommandBuffer(cmd_buf, 0);
        BuvVkCommandBufferBeginInfo bi{};
        bi.sType = BUV_VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = BUV_VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vk.beginCommandBuffer(cmd_buf, &bi) != BUV_VK_SUCCESS) return false;

        vk.cmdBindPipeline(cmd_buf, BUV_VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vk.cmdBindDescriptorSets(cmd_buf, BUV_VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &desc_set, 0, nullptr);

        PushConstants pc{
            static_cast<uint32_t>(grid_res),
            w32,
            static_cast<uint32_t>(border_cells),
            lim_hi,
            static_cast<uint32_t>(heuristic),
            static_cast<uint32_t>((std::max)(0, max_used_x)),
            static_cast<uint32_t>((std::max)(0, max_used_y)),
            n_rots
        };
        vk.cmdPushConstants(cmd_buf, pipe_layout, BUV_VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

        uint32_t gx = (span + 15u) >> 4;
        uint32_t gy = (span + 15u) >> 4;
        vk.cmdDispatch(cmd_buf, gx, gy, n_rots);

        if (vk.endCommandBuffer(cmd_buf) != BUV_VK_SUCCESS) return false;

        vk.resetFences(device, 1, &fence);
        BuvVkSubmitInfo si{};
        si.sType = BUV_VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd_buf;
        if (vk.queueSubmit(queue, 1, &si, fence) != BUV_VK_SUCCESS) return false;
        if (vk.waitForFences(device, 1, &fence, BUV_VK_TRUE, 10000000000ULL) != BUV_VK_SUCCESS) return false;

        // 4. Decode winning (rot_idx, gx, gy) from atomicMin results!
        uint32_t best_key = 0xFFFFFFFFu;
        int best_r = -1;
        for (uint32_t r = 0; r < n_rots; ++r) {
            uint32_t k = out_dst[r];
            if (k < best_key) {
                best_key = k;
                best_r = static_cast<int>(r);
            }
        }
        if (best_r >= 0 && best_key != 0xFFFFFFFFu) {
            int rx = 0, ry = 0;
            if (heuristic == 0) {
                ry = static_cast<int>((best_key >> 9u) & 511u);
                rx = static_cast<int>(best_key & 511u);
            } else if (heuristic == 1) {
                rx = static_cast<int>((best_key >> 9u) & 511u);
                ry = static_cast<int>(best_key & 511u);
            } else if (heuristic == 2) {
                ry = static_cast<int>((best_key >> 9u) & 511u);
                rx = static_cast<int>(best_key & 511u);
            } else {
                int diag = static_cast<int>(best_key >> 18u);
                ry = static_cast<int>(best_key & 511u);
                rx = diag - ry;
            }
            out_res.found = true;
            out_res.rot_idx = best_r;
            out_res.gx = rx;
            out_res.gy = ry;
            out_res.best_key = best_key;
        }
        return true;
    }
};

VulkanPackEngine& global_engine() {
    static VulkanPackEngine eng;
    return eng;
}

} // anonymous namespace

GpuDeviceInfo query_device_info() {
    auto& eng = global_engine();
    std::lock_guard<std::mutex> lk(eng.mtx);
    eng.ensure_init();
    return eng.info;
}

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
) {
    auto& eng = global_engine();
    std::lock_guard<std::mutex> lk(eng.mtx);
    return eng.eval_island(
        allow_software_vk, grid_res, border_cells, heuristic,
        max_used_x, max_used_y, occ64, occ64_words_per_row, rots, out_res
    );
}

} // namespace buv_vk

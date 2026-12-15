// Better UV Native Packer — Zero-SDK Minimal Vulkan 1.1 C ABI Header & Dynamic Runtime Loader
// 100% ABI-compatible with Khronos Vulkan 1.1 on Windows x64, macOS arm64/x64 (MoltenVK), Linux x64/arm64.
// Dynamically loads vulkan-1.dll / libMoltenVK.dylib / libvulkan.so.1 at runtime with zero hard link deps.
// Copyright (c) 2026 Naho Studio. Licensed under GPL-3.0-or-later.

#ifndef BUV_VK_MIN_H
#define BUV_VK_MIN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
  #define BUV_VKAPI_ATTR
  #define BUV_VKAPI_CALL __stdcall
  #define BUV_VKAPI_PTR  BUV_VKAPI_CALL
#else
  #define BUV_VKAPI_ATTR
  #define BUV_VKAPI_CALL
  #define BUV_VKAPI_PTR
#endif

#define BUV_VK_MAKE_API_VERSION(variant, major, minor, patch) \
    ((((uint32_t)(variant)) << 29U) | (((uint32_t)(major)) << 22U) | (((uint32_t)(minor)) << 12U) | ((uint32_t)(patch)))
#define BUV_VK_API_VERSION_1_0 BUV_VK_MAKE_API_VERSION(0, 1, 0, 0)
#define BUV_VK_API_VERSION_1_1 BUV_VK_MAKE_API_VERSION(0, 1, 1, 0)

#define BUV_VK_NULL_HANDLE 0
#define BUV_VK_TRUE  1U
#define BUV_VK_FALSE 0U
#define BUV_VK_WHOLE_SIZE (~0ULL)
#define BUV_VK_MAX_PHYSICAL_DEVICE_NAME_SIZE 256U
#define BUV_VK_UUID_SIZE 16U
#define BUV_VK_MAX_MEMORY_TYPES 32U
#define BUV_VK_MAX_MEMORY_HEAPS 16U

typedef uint32_t BuvVkFlags;
typedef uint32_t BuvVkBool32;
typedef uint64_t BuvVkDeviceSize;

// Dispatchable handles (pointers)
typedef struct VkInstance_T*       BuvVkInstance;
typedef struct VkPhysicalDevice_T* BuvVkPhysicalDevice;
typedef struct VkDevice_T*         BuvVkDevice;
typedef struct VkQueue_T*          BuvVkQueue;
typedef struct VkCommandBuffer_T*  BuvVkCommandBuffer;

// Non-dispatchable handles (always uint64_t on 64-bit & Vulkan spec)
typedef uint64_t BuvVkBuffer;
typedef uint64_t BuvVkDeviceMemory;
typedef uint64_t BuvVkShaderModule;
typedef uint64_t BuvVkDescriptorSetLayout;
typedef uint64_t BuvVkPipelineLayout;
typedef uint64_t BuvVkPipeline;
typedef uint64_t BuvVkPipelineCache;
typedef uint64_t BuvVkDescriptorPool;
typedef uint64_t BuvVkDescriptorSet;
typedef uint64_t BuvVkCommandPool;
typedef uint64_t BuvVkFence;
typedef uint64_t BuvVkSemaphore;

typedef int32_t BuvVkResult;
enum {
    BUV_VK_SUCCESS = 0,
    BUV_VK_TIMEOUT = 2,
    BUV_VK_INCOMPLETE = 5
};

typedef int32_t BuvVkStructureType;
enum {
    BUV_VK_STRUCTURE_TYPE_APPLICATION_INFO                 = 0,
    BUV_VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO             = 1,
    BUV_VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO         = 2,
    BUV_VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO               = 3,
    BUV_VK_STRUCTURE_TYPE_SUBMIT_INFO                      = 4,
    BUV_VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO             = 5,
    BUV_VK_STRUCTURE_TYPE_FENCE_CREATE_INFO                = 8,
    BUV_VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO               = 12,
    BUV_VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO        = 16,
    BUV_VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO= 18,
    BUV_VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO     = 29,
    BUV_VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO      = 30,
    BUV_VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO= 32,
    BUV_VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO      = 33,
    BUV_VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO     = 34,
    BUV_VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET             = 35,
    BUV_VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO         = 39,
    BUV_VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO     = 40,
    BUV_VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO        = 42,
    BUV_VK_STRUCTURE_TYPE_MEMORY_BARRIER                   = 46
};

enum {
    BUV_VK_PHYSICAL_DEVICE_TYPE_OTHER          = 0,
    BUV_VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1,
    BUV_VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU   = 2,
    BUV_VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU    = 3,
    BUV_VK_PHYSICAL_DEVICE_TYPE_CPU            = 4
};

enum {
    BUV_VK_QUEUE_COMPUTE_BIT = 0x00000002U
};

enum {
    BUV_VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT  = 0x00000001U,
    BUV_VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT  = 0x00000002U,
    BUV_VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004U,
    BUV_VK_MEMORY_PROPERTY_HOST_CACHED_BIT   = 0x00000008U
};

enum {
    BUV_VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x00000020U
};

enum {
    BUV_VK_SHARING_MODE_EXCLUSIVE = 0
};

enum {
    BUV_VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7
};

enum {
    BUV_VK_SHADER_STAGE_COMPUTE_BIT = 0x00000020U
};

enum {
    BUV_VK_PIPELINE_BIND_POINT_COMPUTE = 1
};

enum {
    BUV_VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x00000002U
};

enum {
    BUV_VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0
};

enum {
    BUV_VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x00000001U
};

enum {
    BUV_VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR = 0x00000001U
};

typedef struct BuvVkExtent3D {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
} BuvVkExtent3D;

typedef struct BuvVkApplicationInfo {
    BuvVkStructureType sType;
    const void*        pNext;
    const char*        pApplicationName;
    uint32_t           applicationVersion;
    const char*        pEngineName;
    uint32_t           engineVersion;
    uint32_t           apiVersion;
} BuvVkApplicationInfo;

typedef struct BuvVkInstanceCreateInfo {
    BuvVkStructureType          sType;
    const void*                 pNext;
    BuvVkFlags                  flags;
    const BuvVkApplicationInfo* pApplicationInfo;
    uint32_t                    enabledLayerCount;
    const char* const*          ppEnabledLayerNames;
    uint32_t                    enabledExtensionCount;
    const char* const*          ppEnabledExtensionNames;
} BuvVkInstanceCreateInfo;

// Exact 824-byte VkPhysicalDeviceProperties (we read apiVersion, deviceType, deviceName; rest opaque padding)
typedef struct BuvVkPhysicalDeviceProperties {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    int32_t  deviceType;
    char     deviceName[BUV_VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    uint8_t  pipelineCacheUUID[BUV_VK_UUID_SIZE];
    uint64_t _limits_and_sparse[(824 - 20 - 256 - 16) / 8];
} BuvVkPhysicalDeviceProperties;

typedef struct BuvVkQueueFamilyProperties {
    BuvVkFlags    queueFlags;
    uint32_t      queueCount;
    uint32_t      timestampValidBits;
    BuvVkExtent3D minImageTransferGranularity;
} BuvVkQueueFamilyProperties;

typedef struct BuvVkDeviceQueueCreateInfo {
    BuvVkStructureType sType;
    const void*        pNext;
    BuvVkFlags         flags;
    uint32_t           queueFamilyIndex;
    uint32_t           queueCount;
    const float*       pQueuePriorities;
} BuvVkDeviceQueueCreateInfo;

typedef struct BuvVkDeviceCreateInfo {
    BuvVkStructureType                sType;
    const void*                       pNext;
    BuvVkFlags                        flags;
    uint32_t                          queueCreateInfoCount;
    const BuvVkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t                          enabledLayerCount;
    const char* const*                ppEnabledLayerNames;
    uint32_t                          enabledExtensionCount;
    const char* const*                ppEnabledExtensionNames;
    const void*                       pEnabledFeatures;
} BuvVkDeviceCreateInfo;

typedef struct BuvVkMemoryType {
    BuvVkFlags propertyFlags;
    uint32_t   heapIndex;
} BuvVkMemoryType;

typedef struct BuvVkMemoryHeap {
    BuvVkDeviceSize size;
    BuvVkFlags      flags;
} BuvVkMemoryHeap;

typedef struct BuvVkPhysicalDeviceMemoryProperties {
    uint32_t        memoryTypeCount;
    BuvVkMemoryType memoryTypes[BUV_VK_MAX_MEMORY_TYPES];
    uint32_t        memoryHeapCount;
    BuvVkMemoryHeap memoryHeaps[BUV_VK_MAX_MEMORY_HEAPS];
} BuvVkPhysicalDeviceMemoryProperties;

typedef struct BuvVkBufferCreateInfo {
    BuvVkStructureType sType;
    const void*        pNext;
    BuvVkFlags         flags;
    BuvVkDeviceSize    size;
    BuvVkFlags         usage;
    int32_t            sharingMode;
    uint32_t           queueFamilyIndexCount;
    const uint32_t*    pQueueFamilyIndices;
} BuvVkBufferCreateInfo;

typedef struct BuvVkMemoryRequirements {
    BuvVkDeviceSize size;
    BuvVkDeviceSize alignment;
    uint32_t        memoryTypeBits;
} BuvVkMemoryRequirements;

typedef struct BuvVkMemoryAllocateInfo {
    BuvVkStructureType sType;
    const void*        pNext;
    BuvVkDeviceSize    allocationSize;
    uint32_t           memoryTypeIndex;
} BuvVkMemoryAllocateInfo;

typedef struct BuvVkShaderModuleCreateInfo {
    BuvVkStructureType sType;
    const void*        pNext;
    BuvVkFlags         flags;
    size_t             codeSize;
    const uint32_t*    pCode;
} BuvVkShaderModuleCreateInfo;

typedef struct BuvVkDescriptorSetLayoutBinding {
    uint32_t    binding;
    int32_t     descriptorType;
    uint32_t    descriptorCount;
    BuvVkFlags  stageFlags;
    const void* pImmutableSamplers;
} BuvVkDescriptorSetLayoutBinding;

typedef struct BuvVkDescriptorSetLayoutCreateInfo {
    BuvVkStructureType                     sType;
    const void*                            pNext;
    BuvVkFlags                             flags;
    uint32_t                               bindingCount;
    const BuvVkDescriptorSetLayoutBinding* pBindings;
} BuvVkDescriptorSetLayoutCreateInfo;

typedef struct BuvVkPushConstantRange {
    BuvVkFlags stageFlags;
    uint32_t   offset;
    uint32_t   size;
} BuvVkPushConstantRange;

typedef struct BuvVkPipelineLayoutCreateInfo {
    BuvVkStructureType              sType;
    const void*                     pNext;
    BuvVkFlags                      flags;
    uint32_t                        setLayoutCount;
    const BuvVkDescriptorSetLayout* pSetLayouts;
    uint32_t                        pushConstantRangeCount;
    const BuvVkPushConstantRange*   pPushConstantRanges;
} BuvVkPipelineLayoutCreateInfo;

typedef struct BuvVkPipelineShaderStageCreateInfo {
    BuvVkStructureType sType;
    const void*        pNext;
    BuvVkFlags         flags;
    BuvVkFlags         stage;
    BuvVkShaderModule  module;
    const char*        pName;
    const void*        pSpecializationInfo;
} BuvVkPipelineShaderStageCreateInfo;

typedef struct BuvVkComputePipelineCreateInfo {
    BuvVkStructureType                 sType;
    const void*                        pNext;
    BuvVkFlags                         flags;
    BuvVkPipelineShaderStageCreateInfo stage;
    BuvVkPipelineLayout                layout;
    BuvVkPipeline                      basePipelineHandle;
    int32_t                            basePipelineIndex;
} BuvVkComputePipelineCreateInfo;

typedef struct BuvVkDescriptorPoolSize {
    int32_t  type;
    uint32_t descriptorCount;
} BuvVkDescriptorPoolSize;

typedef struct BuvVkDescriptorPoolCreateInfo {
    BuvVkStructureType             sType;
    const void*                    pNext;
    BuvVkFlags                     flags;
    uint32_t                       maxSets;
    uint32_t                       poolSizeCount;
    const BuvVkDescriptorPoolSize* pPoolSizes;
} BuvVkDescriptorPoolCreateInfo;

typedef struct BuvVkDescriptorSetAllocateInfo {
    BuvVkStructureType              sType;
    const void*                     pNext;
    BuvVkDescriptorPool             descriptorPool;
    uint32_t                        descriptorSetCount;
    const BuvVkDescriptorSetLayout* pSetLayouts;
} BuvVkDescriptorSetAllocateInfo;

typedef struct BuvVkDescriptorBufferInfo {
    BuvVkBuffer     buffer;
    BuvVkDeviceSize offset;
    BuvVkDeviceSize range;
} BuvVkDescriptorBufferInfo;

typedef struct BuvVkWriteDescriptorSet {
    BuvVkStructureType               sType;
    const void*                      pNext;
    BuvVkDescriptorSet               dstSet;
    uint32_t                         dstBinding;
    uint32_t                         dstArrayElement;
    uint32_t                         descriptorCount;
    int32_t                          descriptorType;
    const void*                      pImageInfo;
    const BuvVkDescriptorBufferInfo* pBufferInfo;
    const void*                      pTexelBufferView;
} BuvVkWriteDescriptorSet;

typedef struct BuvVkCommandPoolCreateInfo {
    BuvVkStructureType sType;
    const void*        pNext;
    BuvVkFlags         flags;
    uint32_t           queueFamilyIndex;
} BuvVkCommandPoolCreateInfo;

typedef struct BuvVkCommandBufferAllocateInfo {
    BuvVkStructureType sType;
    const void*        pNext;
    BuvVkCommandPool   commandPool;
    int32_t            level;
    uint32_t           commandBufferCount;
} BuvVkCommandBufferAllocateInfo;

typedef struct BuvVkCommandBufferBeginInfo {
    BuvVkStructureType sType;
    const void*        pNext;
    BuvVkFlags         flags;
    const void*        pInheritanceInfo;
} BuvVkCommandBufferBeginInfo;

typedef struct BuvVkSubmitInfo {
    BuvVkStructureType        sType;
    const void*               pNext;
    uint32_t                  waitSemaphoreCount;
    const BuvVkSemaphore*     pWaitSemaphores;
    const BuvVkFlags*         pWaitDstStageMask;
    uint32_t                  commandBufferCount;
    const BuvVkCommandBuffer* pCommandBuffers;
    uint32_t                  signalSemaphoreCount;
    const BuvVkSemaphore*     pSignalSemaphores;
} BuvVkSubmitInfo;

typedef struct BuvVkFenceCreateInfo {
    BuvVkStructureType sType;
    const void*        pNext;
    BuvVkFlags         flags;
} BuvVkFenceCreateInfo;

// Function pointer typedefs
typedef void (BUV_VKAPI_PTR *PFN_buv_vkVoidFunction)(void);
typedef PFN_buv_vkVoidFunction (BUV_VKAPI_PTR *PFN_buv_vkGetInstanceProcAddr)(BuvVkInstance, const char*);
typedef PFN_buv_vkVoidFunction (BUV_VKAPI_PTR *PFN_buv_vkGetDeviceProcAddr)(BuvVkDevice, const char*);

typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkCreateInstance)(const BuvVkInstanceCreateInfo*, const void*, BuvVkInstance*);
typedef void        (BUV_VKAPI_PTR *PFN_buv_vkDestroyInstance)(BuvVkInstance, const void*);
typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkEnumeratePhysicalDevices)(BuvVkInstance, uint32_t*, BuvVkPhysicalDevice*);
typedef void        (BUV_VKAPI_PTR *PFN_buv_vkGetPhysicalDeviceProperties)(BuvVkPhysicalDevice, BuvVkPhysicalDeviceProperties*);
typedef void        (BUV_VKAPI_PTR *PFN_buv_vkGetPhysicalDeviceQueueFamilyProperties)(BuvVkPhysicalDevice, uint32_t*, BuvVkQueueFamilyProperties*);
typedef void        (BUV_VKAPI_PTR *PFN_buv_vkGetPhysicalDeviceMemoryProperties)(BuvVkPhysicalDevice, BuvVkPhysicalDeviceMemoryProperties*);
typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkCreateDevice)(BuvVkPhysicalDevice, const BuvVkDeviceCreateInfo*, const void*, BuvVkDevice*);
typedef void        (BUV_VKAPI_PTR *PFN_buv_vkDestroyDevice)(BuvVkDevice, const void*);
typedef void        (BUV_VKAPI_PTR *PFN_buv_vkGetDeviceQueue)(BuvVkDevice, uint32_t, uint32_t, BuvVkQueue*);
typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkDeviceWaitIdle)(BuvVkDevice);

typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkCreateBuffer)(BuvVkDevice, const BuvVkBufferCreateInfo*, const void*, BuvVkBuffer*);
typedef void        (BUV_VKAPI_PTR *PFN_buv_vkDestroyBuffer)(BuvVkDevice, BuvVkBuffer, const void*);
typedef void        (BUV_VKAPI_PTR *PFN_buv_vkGetBufferMemoryRequirements)(BuvVkDevice, BuvVkBuffer, BuvVkMemoryRequirements*);
typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkAllocateMemory)(BuvVkDevice, const BuvVkMemoryAllocateInfo*, const void*, BuvVkDeviceMemory*);
typedef void        (BUV_VKAPI_PTR *PFN_buv_vkFreeMemory)(BuvVkDevice, BuvVkDeviceMemory, const void*);
typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkBindBufferMemory)(BuvVkDevice, BuvVkBuffer, BuvVkDeviceMemory, BuvVkDeviceSize);
typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkMapMemory)(BuvVkDevice, BuvVkDeviceMemory, BuvVkDeviceSize, BuvVkDeviceSize, BuvVkFlags, void**);
typedef void        (BUV_VKAPI_PTR *PFN_buv_vkUnmapMemory)(BuvVkDevice, BuvVkDeviceMemory);

typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkCreateShaderModule)(BuvVkDevice, const BuvVkShaderModuleCreateInfo*, const void*, BuvVkShaderModule*);
typedef void        (BUV_VKAPI_PTR *PFN_buv_vkDestroyShaderModule)(BuvVkDevice, BuvVkShaderModule, const void*);
typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkCreateDescriptorSetLayout)(BuvVkDevice, const BuvVkDescriptorSetLayoutCreateInfo*, const void*, BuvVkDescriptorSetLayout*);
typedef void        (BUV_VKAPI_PTR *PFN_buv_vkDestroyDescriptorSetLayout)(BuvVkDevice, BuvVkDescriptorSetLayout, const void*);
typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkCreatePipelineLayout)(BuvVkDevice, const BuvVkPipelineLayoutCreateInfo*, const void*, BuvVkPipelineLayout*);
typedef void        (BUV_VKAPI_PTR *PFN_buv_vkDestroyPipelineLayout)(BuvVkDevice, BuvVkPipelineLayout, const void*);
typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkCreateComputePipelines)(BuvVkDevice, BuvVkPipelineCache, uint32_t, const BuvVkComputePipelineCreateInfo*, const void*, BuvVkPipeline*);
typedef void        (BUV_VKAPI_PTR *PFN_buv_vkDestroyPipeline)(BuvVkDevice, BuvVkPipeline, const void*);
typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkCreateDescriptorPool)(BuvVkDevice, const BuvVkDescriptorPoolCreateInfo*, const void*, BuvVkDescriptorPool*);
typedef void        (BUV_VKAPI_PTR *PFN_buv_vkDestroyDescriptorPool)(BuvVkDevice, BuvVkDescriptorPool, const void*);
typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkAllocateDescriptorSets)(BuvVkDevice, const BuvVkDescriptorSetAllocateInfo*, BuvVkDescriptorSet*);
typedef void        (BUV_VKAPI_PTR *PFN_buv_vkUpdateDescriptorSets)(BuvVkDevice, uint32_t, const BuvVkWriteDescriptorSet*, uint32_t, const void*);

typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkCreateCommandPool)(BuvVkDevice, const BuvVkCommandPoolCreateInfo*, const void*, BuvVkCommandPool*);
typedef void        (BUV_VKAPI_PTR *PFN_buv_vkDestroyCommandPool)(BuvVkDevice, BuvVkCommandPool, const void*);
typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkAllocateCommandBuffers)(BuvVkDevice, const BuvVkCommandBufferAllocateInfo*, BuvVkCommandBuffer*);
typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkResetCommandBuffer)(BuvVkCommandBuffer, BuvVkFlags);
typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkBeginCommandBuffer)(BuvVkCommandBuffer, const BuvVkCommandBufferBeginInfo*);
typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkEndCommandBuffer)(BuvVkCommandBuffer);
typedef void        (BUV_VKAPI_PTR *PFN_buv_vkCmdBindPipeline)(BuvVkCommandBuffer, int32_t, BuvVkPipeline);
typedef void        (BUV_VKAPI_PTR *PFN_buv_vkCmdBindDescriptorSets)(BuvVkCommandBuffer, int32_t, BuvVkPipelineLayout, uint32_t, uint32_t, const BuvVkDescriptorSet*, uint32_t, const uint32_t*);
typedef void        (BUV_VKAPI_PTR *PFN_buv_vkCmdPushConstants)(BuvVkCommandBuffer, BuvVkPipelineLayout, BuvVkFlags, uint32_t, uint32_t, const void*);
typedef void        (BUV_VKAPI_PTR *PFN_buv_vkCmdDispatch)(BuvVkCommandBuffer, uint32_t, uint32_t, uint32_t);
typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkCreateFence)(BuvVkDevice, const BuvVkFenceCreateInfo*, const void*, BuvVkFence*);
typedef void        (BUV_VKAPI_PTR *PFN_buv_vkDestroyFence)(BuvVkDevice, BuvVkFence, const void*);
typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkResetFences)(BuvVkDevice, uint32_t, const BuvVkFence*);
typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkWaitForFences)(BuvVkDevice, uint32_t, const BuvVkFence*, BuvVkBool32, uint64_t);
typedef BuvVkResult (BUV_VKAPI_PTR *PFN_buv_vkQueueSubmit)(BuvVkQueue, uint32_t, const BuvVkSubmitInfo*, BuvVkFence);

#ifdef __cplusplus
}
#endif

#endif // BUV_VK_MIN_H

// Standalone Vulkan loader mock test for libally_fg_vk.so spec compliance and
// coexistence with strict downstream implicit layers (e.g., lsfg-vk 2.x, openfg).

#define VK_NO_PROTOTYPES
#include "../common/config.hpp"
#include "../common/ipc.hpp"
#include "../third_party/include/vulkan/vk_layer.h"
#include "../third_party/include/vulkan/vulkan.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

struct FakeDispatchable {
    void* loader_magic;
    int id;
};

int g_dispatch_token_inst = 1;
int g_dispatch_token_dev1 = 2;
int g_dispatch_token_dev2 = 3;

FakeDispatchable g_inst_obj{&g_dispatch_token_inst, 1};
FakeDispatchable g_phys_obj{&g_dispatch_token_inst, 2};
FakeDispatchable g_dev_sc_obj{&g_dispatch_token_dev1, 3};   // swapchain-enabled device
FakeDispatchable g_dev_comp_obj{&g_dispatch_token_dev2, 4}; // compute-only probe device
FakeDispatchable g_queue_gfx_obj{&g_dispatch_token_dev1, 5};
FakeDispatchable g_queue_comp_obj{&g_dispatch_token_dev1, 6};

const VkInstance g_inst = reinterpret_cast<VkInstance>(&g_inst_obj);
const VkPhysicalDevice g_phys = reinterpret_cast<VkPhysicalDevice>(&g_phys_obj);
const VkDevice g_dev_sc = reinterpret_cast<VkDevice>(&g_dev_sc_obj);
const VkDevice g_dev_comp = reinterpret_cast<VkDevice>(&g_dev_comp_obj);
const VkQueue g_queue_gfx = reinterpret_cast<VkQueue>(&g_queue_gfx_obj);
const VkQueue g_queue_comp = reinterpret_cast<VkQueue>(&g_queue_comp_obj);

bool g_create_device_for_compute = false;
int g_strict_null_gipa_violations = 0;
int g_create_device_calls = 0;
int g_destroy_device_calls = 0;
int g_destroy_instance_calls = 0;
int g_get_sc_images_calls = 0;
int g_create_sc_calls = 0;
bool g_fail_first_sc_create = false;
VkSwapchainCreateInfoKHR g_last_sc_ci{};
std::vector<VkSwapchainCreateInfoKHR> g_all_sc_cis;
uint64_t g_next_sc_handle = 100;
uint64_t g_next_vk_handle = 2000;
VkExtent2D g_mock_current_extent = {1280, 720};
VkExtent2D g_mock_max_extent = {3840, 2160};
VkResult g_mock_acquire_result = VK_SUCCESS;
VkResult g_mock_present_result = VK_SUCCESS;
std::atomic<int> g_present_calls{0};
int g_queue_wait_idle_calls = 0;
int g_device_wait_idle_calls = 0;
int g_destroyed_sems = 0;
int g_destroy_surface_calls = 0;
FakeDispatchable g_cmd_bufs[128];
size_t g_cmd_buf_cursor = 0;
std::vector<uint8_t> g_mock_map_buf(64 * 1024 * 1024, 0);
int g_created_images = 0;
int g_destroyed_images = 0;
int g_created_views = 0;
int g_destroyed_views = 0;
int g_alloc_mem = 0;
int g_free_mem = 0;
VkImageViewUsageCreateInfo g_last_view_usage{};
bool g_saw_view_usage = false;

VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateInstance(
        const VkInstanceCreateInfo*, const VkAllocationCallbacks*, VkInstance* pInstance) {
    *pInstance = g_inst;
    return VK_SUCCESS;
}

struct MockVkXcbSurfaceCreateInfoKHR {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    void*           connection;
    uint32_t        window;
};
typedef VkResult (VKAPI_PTR *PFN_mock_vkCreateXcbSurfaceKHR)(
    VkInstance, const MockVkXcbSurfaceCreateInfoKHR*, const VkAllocationCallbacks*, VkSurfaceKHR*);

uint64_t g_next_surf_handle = 50;
int g_create_xcb_surf_calls = 0;

VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateXcbSurfaceKHR(
        VkInstance, const MockVkXcbSurfaceCreateInfoKHR*, const VkAllocationCallbacks*, VkSurfaceKHR* pSurface) {
    g_create_xcb_surf_calls++;
    *pSurface = reinterpret_cast<VkSurfaceKHR>(g_next_surf_handle++);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL mock_vkDestroyInstance(VkInstance, const VkAllocationCallbacks*) {
    g_destroy_instance_calls++;
}

VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateDevice(
        VkPhysicalDevice, const VkDeviceCreateInfo*, const VkAllocationCallbacks*, VkDevice* pDevice) {
    g_create_device_calls++;
    *pDevice = g_create_device_for_compute ? g_dev_comp : g_dev_sc;
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL mock_vkDestroyDevice(VkDevice, const VkAllocationCallbacks*) {
    g_destroy_device_calls++;
}

VKAPI_ATTR void VKAPI_CALL mock_vkGetPhysicalDeviceMemoryProperties(
        VkPhysicalDevice, VkPhysicalDeviceMemoryProperties* pProps) {
    std::memset(pProps, 0, sizeof(*pProps));
    pProps->memoryTypeCount = 2;
    pProps->memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    pProps->memoryTypes[1].propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
}

VKAPI_ATTR void VKAPI_CALL mock_vkGetPhysicalDeviceQueueFamilyProperties(
        VkPhysicalDevice, uint32_t* pCount, VkQueueFamilyProperties* pProps) {
    if (!pProps) {
        *pCount = 2;
        return;
    }
    if (*pCount > 0) {
        pProps[0] = {};
        pProps[0].queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
        pProps[0].queueCount = 1;
    }
    if (*pCount > 1) {
        pProps[1] = {};
        pProps[1].queueFlags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT; // NO graphics!
        pProps[1].queueCount = 1;
    }
}

VKAPI_ATTR VkResult VKAPI_CALL mock_vkGetPhysicalDeviceSurfaceCapabilitiesKHR(
        VkPhysicalDevice, VkSurfaceKHR, VkSurfaceCapabilitiesKHR* pCaps) {
    std::memset(pCaps, 0, sizeof(*pCaps));
    pCaps->minImageCount = 2;
    pCaps->maxImageCount = 0; // unlimited (like Gamescope / Xwayland)
    pCaps->currentExtent = g_mock_current_extent;
    pCaps->minImageExtent = {1, 1};
    pCaps->maxImageExtent = g_mock_max_extent;
    pCaps->supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                               | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                               | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mock_vkAcquireNextImageKHR(
        VkDevice, VkSwapchainKHR, uint64_t, VkSemaphore, VkFence, uint32_t* pImageIndex) {
    if (pImageIndex) *pImageIndex = 0;
    return g_mock_acquire_result;
}

VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateImage(
        VkDevice, const VkImageCreateInfo*, const VkAllocationCallbacks*, VkImage* pImage) {
    g_created_images++;
    *pImage = reinterpret_cast<VkImage>(g_next_vk_handle++);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL mock_vkDestroyImage(VkDevice, VkImage, const VkAllocationCallbacks*) {
    g_destroyed_images++;
}

VKAPI_ATTR void VKAPI_CALL mock_vkGetImageMemoryRequirements(VkDevice, VkImage, VkMemoryRequirements* pReq) {
    pReq->size = 4096;
    pReq->alignment = 256;
    pReq->memoryTypeBits = 0x3;
}

VKAPI_ATTR VkResult VKAPI_CALL mock_vkAllocateMemory(
        VkDevice, const VkMemoryAllocateInfo*, const VkAllocationCallbacks*, VkDeviceMemory* pMem) {
    g_alloc_mem++;
    *pMem = reinterpret_cast<VkDeviceMemory>(g_next_vk_handle++);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL mock_vkFreeMemory(VkDevice, VkDeviceMemory, const VkAllocationCallbacks*) {
    g_free_mem++;
}

VKAPI_ATTR VkResult VKAPI_CALL mock_vkBindImageMemory(VkDevice, VkImage, VkDeviceMemory, VkDeviceSize) {
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateImageView(
        VkDevice, const VkImageViewCreateInfo* pCI, const VkAllocationCallbacks*, VkImageView* pView) {
    g_created_views++;
    g_saw_view_usage = false;
    for (auto* p = reinterpret_cast<const VkBaseInStructure*>(pCI ? pCI->pNext : nullptr); p; p = p->pNext) {
        if (p->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO) {
            g_last_view_usage = *reinterpret_cast<const VkImageViewUsageCreateInfo*>(p);
            g_saw_view_usage = true;
        }
    }
    *pView = reinterpret_cast<VkImageView>(g_next_vk_handle++);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL mock_vkDestroyImageView(VkDevice, VkImageView, const VkAllocationCallbacks*) {
    g_destroyed_views++;
}

VKAPI_ATTR void VKAPI_CALL mock_vkGetDeviceQueue(
        VkDevice, uint32_t queueFamilyIndex, uint32_t, VkQueue* pQueue) {
    *pQueue = (queueFamilyIndex == 0) ? g_queue_gfx : g_queue_comp;
}

VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateSwapchainKHR(
        VkDevice, const VkSwapchainCreateInfoKHR* pCreateInfo, const VkAllocationCallbacks*, VkSwapchainKHR* pSwapchain) {
    g_create_sc_calls++;
    g_last_sc_ci = *pCreateInfo;
    g_all_sc_cis.push_back(*pCreateInfo);
    if (g_fail_first_sc_create) {
        g_fail_first_sc_create = false;
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    *pSwapchain = reinterpret_cast<VkSwapchainKHR>(g_next_sc_handle++);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL mock_vkDestroySwapchainKHR(VkDevice, VkSwapchainKHR, const VkAllocationCallbacks*) {}

VKAPI_ATTR VkResult VKAPI_CALL mock_vkGetSwapchainImagesKHR(
        VkDevice, VkSwapchainKHR, uint32_t* pCount, VkImage* pImages) {
    g_get_sc_images_calls++;
    const uint32_t n = std::max(3u, g_last_sc_ci.minImageCount);
    if (!pImages) {
        *pCount = n;
        return VK_SUCCESS;
    }
    for (uint32_t i = 0; i < std::min(*pCount, n); ++i) {
        pImages[i] = reinterpret_cast<VkImage>(static_cast<uintptr_t>(1000 + i));
    }
    *pCount = std::min(*pCount, n);
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mock_vkQueuePresentKHR(VkQueue, const VkPresentInfoKHR* pPI) {
    g_present_calls.fetch_add(1, std::memory_order_relaxed);
    if (pPI && pPI->pResults) {
        for (uint32_t i = 0; i < pPI->swapchainCount; ++i) {
            pPI->pResults[i] = g_mock_present_result;
        }
    }
    return g_mock_present_result;
}

VKAPI_ATTR void VKAPI_CALL mock_vkDestroySurfaceKHR(VkInstance, VkSurfaceKHR, const VkAllocationCallbacks*) {
    g_destroy_surface_calls++;
}

VKAPI_ATTR VkResult VKAPI_CALL mock_vkDeviceWaitIdle(VkDevice) {
    g_device_wait_idle_calls++;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mock_vkQueueWaitIdle(VkQueue) {
    g_queue_wait_idle_calls++;
    return VK_SUCCESS;
}

static std::vector<VkFence> g_signaled_fences;

VKAPI_ATTR VkResult VKAPI_CALL mock_vkQueueSubmit(VkQueue, uint32_t, const VkSubmitInfo*, VkFence fence) {
    if (fence != VK_NULL_HANDLE) {
        g_signaled_fences.push_back(fence);
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateBuffer(
        VkDevice, const VkBufferCreateInfo*, const VkAllocationCallbacks*, VkBuffer* pBuf) {
    *pBuf = reinterpret_cast<VkBuffer>(g_next_vk_handle++);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL mock_vkDestroyBuffer(VkDevice, VkBuffer, const VkAllocationCallbacks*) {}
VKAPI_ATTR void VKAPI_CALL mock_vkGetBufferMemoryRequirements(VkDevice, VkBuffer, VkMemoryRequirements* pReq) {
    pReq->size = 4096;
    pReq->alignment = 256;
    pReq->memoryTypeBits = 0x3;
}
VKAPI_ATTR VkResult VKAPI_CALL mock_vkBindBufferMemory(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) { return VK_SUCCESS; }
VKAPI_ATTR VkResult VKAPI_CALL mock_vkMapMemory(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkMemoryMapFlags, void** ppData) {
    *ppData = g_mock_map_buf.data();
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL mock_vkUnmapMemory(VkDevice, VkDeviceMemory) {}
VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateSampler(VkDevice, const VkSamplerCreateInfo*, const VkAllocationCallbacks*, VkSampler* pOut) {
    *pOut = reinterpret_cast<VkSampler>(g_next_vk_handle++);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL mock_vkDestroySampler(VkDevice, VkSampler, const VkAllocationCallbacks*) {}
VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateDescriptorSetLayout(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const VkAllocationCallbacks*, VkDescriptorSetLayout* pOut) {
    *pOut = reinterpret_cast<VkDescriptorSetLayout>(g_next_vk_handle++);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL mock_vkDestroyDescriptorSetLayout(VkDevice, VkDescriptorSetLayout, const VkAllocationCallbacks*) {}
VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateDescriptorPool(VkDevice, const VkDescriptorPoolCreateInfo*, const VkAllocationCallbacks*, VkDescriptorPool* pOut) {
    *pOut = reinterpret_cast<VkDescriptorPool>(g_next_vk_handle++);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL mock_vkDestroyDescriptorPool(VkDevice, VkDescriptorPool, const VkAllocationCallbacks*) {}
VKAPI_ATTR VkResult VKAPI_CALL mock_vkAllocateDescriptorSets(VkDevice, const VkDescriptorSetAllocateInfo* pAI, VkDescriptorSet* pOut) {
    for (uint32_t i = 0; i < pAI->descriptorSetCount; ++i) pOut[i] = reinterpret_cast<VkDescriptorSet>(g_next_vk_handle++);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL mock_vkUpdateDescriptorSets(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const VkCopyDescriptorSet*) {}
VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreatePipelineLayout(VkDevice, const VkPipelineLayoutCreateInfo*, const VkAllocationCallbacks*, VkPipelineLayout* pOut) {
    *pOut = reinterpret_cast<VkPipelineLayout>(g_next_vk_handle++);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL mock_vkDestroyPipelineLayout(VkDevice, VkPipelineLayout, const VkAllocationCallbacks*) {}
VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateShaderModule(VkDevice, const VkShaderModuleCreateInfo*, const VkAllocationCallbacks*, VkShaderModule* pOut) {
    *pOut = reinterpret_cast<VkShaderModule>(g_next_vk_handle++);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL mock_vkDestroyShaderModule(VkDevice, VkShaderModule, const VkAllocationCallbacks*) {}
VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateComputePipelines(VkDevice, VkPipelineCache, uint32_t n, const VkComputePipelineCreateInfo*, const VkAllocationCallbacks*, VkPipeline* pOut) {
    for (uint32_t i = 0; i < n; ++i) pOut[i] = reinterpret_cast<VkPipeline>(g_next_vk_handle++);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL mock_vkDestroyPipeline(VkDevice, VkPipeline, const VkAllocationCallbacks*) {}
VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateCommandPool(VkDevice, const VkCommandPoolCreateInfo*, const VkAllocationCallbacks*, VkCommandPool* pOut) {
    *pOut = reinterpret_cast<VkCommandPool>(g_next_vk_handle++);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL mock_vkDestroyCommandPool(VkDevice, VkCommandPool, const VkAllocationCallbacks*) {}
VKAPI_ATTR VkResult VKAPI_CALL mock_vkAllocateCommandBuffers(VkDevice, const VkCommandBufferAllocateInfo* pAI, VkCommandBuffer* pOut) {
    for (uint32_t i = 0; i < pAI->commandBufferCount; ++i) {
        size_t idx = (g_cmd_buf_cursor++) % 128;
        g_cmd_bufs[idx] = {&g_dispatch_token_dev1, static_cast<int>(idx)};
        pOut[i] = reinterpret_cast<VkCommandBuffer>(&g_cmd_bufs[idx]);
    }
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL mock_vkResetCommandBuffer(VkCommandBuffer, VkCommandBufferResetFlags) { return VK_SUCCESS; }
VKAPI_ATTR VkResult VKAPI_CALL mock_vkBeginCommandBuffer(VkCommandBuffer, const VkCommandBufferBeginInfo*) { return VK_SUCCESS; }
VKAPI_ATTR VkResult VKAPI_CALL mock_vkEndCommandBuffer(VkCommandBuffer) { return VK_SUCCESS; }
VKAPI_ATTR void VKAPI_CALL mock_vkCmdPipelineBarrier(VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags, VkDependencyFlags, uint32_t, const VkMemoryBarrier*, uint32_t, const VkBufferMemoryBarrier*, uint32_t, const VkImageMemoryBarrier*) {}
VKAPI_ATTR void VKAPI_CALL mock_vkCmdBlitImage(VkCommandBuffer, VkImage, VkImageLayout, VkImage, VkImageLayout, uint32_t, const VkImageBlit*, VkFilter) {}
VKAPI_ATTR void VKAPI_CALL mock_vkCmdCopyImageToBuffer(VkCommandBuffer, VkImage, VkImageLayout, VkBuffer, uint32_t, const VkBufferImageCopy*) {}
VKAPI_ATTR void VKAPI_CALL mock_vkCmdCopyBufferToImage(VkCommandBuffer, VkBuffer, VkImage, VkImageLayout, uint32_t, const VkBufferImageCopy*) {}
VKAPI_ATTR void VKAPI_CALL mock_vkCmdBindPipeline(VkCommandBuffer, VkPipelineBindPoint, VkPipeline) {}
VKAPI_ATTR void VKAPI_CALL mock_vkCmdBindDescriptorSets(VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*) {}
VKAPI_ATTR void VKAPI_CALL mock_vkCmdPushConstants(VkCommandBuffer, VkPipelineLayout, VkShaderStageFlags, uint32_t, uint32_t, const void*) {}
VKAPI_ATTR void VKAPI_CALL mock_vkCmdDispatch(VkCommandBuffer, uint32_t, uint32_t, uint32_t) {}
VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateSemaphore(VkDevice, const VkSemaphoreCreateInfo*, const VkAllocationCallbacks*, VkSemaphore* pOut) {
    *pOut = reinterpret_cast<VkSemaphore>(g_next_vk_handle++);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL mock_vkDestroySemaphore(VkDevice, VkSemaphore, const VkAllocationCallbacks*) {
    g_destroyed_sems++;
}
VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateFence(VkDevice, const VkFenceCreateInfo*, const VkAllocationCallbacks*, VkFence* pOut) {
    *pOut = reinterpret_cast<VkFence>(g_next_vk_handle++);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL mock_vkDestroyFence(VkDevice, VkFence, const VkAllocationCallbacks*) {}
VKAPI_ATTR VkResult VKAPI_CALL mock_vkGetFenceStatus(VkDevice, VkFence fence) {
    for (VkFence f : g_signaled_fences) {
        if (f == fence) return VK_SUCCESS;
    }
    return VK_NOT_READY;
}
VKAPI_ATTR VkResult VKAPI_CALL mock_vkWaitForFences(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) { return VK_SUCCESS; }
VKAPI_ATTR VkResult VKAPI_CALL mock_vkResetFences(VkDevice, uint32_t n, const VkFence* pFences) {
    for (uint32_t i = 0; i < n; ++i) {
        g_signaled_fences.erase(
            std::remove(g_signaled_fences.begin(), g_signaled_fences.end(), pFences[i]),
            g_signaled_fences.end());
    }
    return VK_SUCCESS;
}

// Strict downstream GIPA simulating lsfg-vk 2.x & openfg:
// MUST return nullptr for non-global commands when instance == VK_NULL_HANDLE!
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL strict_next_gipa(VkInstance instance, const char* name) {
    if (!name) return nullptr;
    if (std::strcmp(name, "vkCreateInstance") == 0) {
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCreateInstance);
    }
    if (instance == VK_NULL_HANDLE) {
        g_strict_null_gipa_violations++;
        return nullptr;
    }
    if (std::strcmp(name, "vkDestroyInstance") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkDestroyInstance);
    if (std::strcmp(name, "vkCreateDevice") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCreateDevice);
    if (std::strcmp(name, "vkGetPhysicalDeviceMemoryProperties") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkGetPhysicalDeviceMemoryProperties);
    if (std::strcmp(name, "vkGetPhysicalDeviceQueueFamilyProperties") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkGetPhysicalDeviceQueueFamilyProperties);
    if (std::strcmp(name, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkGetPhysicalDeviceSurfaceCapabilitiesKHR);
    if (std::strcmp(name, "vkCreateXcbSurfaceKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCreateXcbSurfaceKHR);
    if (std::strcmp(name, "vkDestroySurfaceKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkDestroySurfaceKHR);
    if (std::strcmp(name, "vkCreateSwapchainKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCreateSwapchainKHR);
    if (std::strcmp(name, "vkQueuePresentKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkQueuePresentKHR);
    return nullptr;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL strict_next_gdpa(VkDevice device, const char* name) {
    if (!device || !name) return nullptr;
    if (std::strcmp(name, "vkDestroyDevice") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkDestroyDevice);
    if (std::strcmp(name, "vkGetDeviceQueue") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkGetDeviceQueue);
    if (std::strcmp(name, "vkDeviceWaitIdle") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkDeviceWaitIdle);
    // Compute-only device does NOT expose VK_KHR_swapchain!
    if (device == g_dev_comp) {
        return nullptr;
    }
    if (std::strcmp(name, "vkCreateSwapchainKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCreateSwapchainKHR);
    if (std::strcmp(name, "vkDestroySwapchainKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkDestroySwapchainKHR);
    if (std::strcmp(name, "vkGetSwapchainImagesKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkGetSwapchainImagesKHR);
    if (std::strcmp(name, "vkAcquireNextImageKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkAcquireNextImageKHR);
    if (std::strcmp(name, "vkQueuePresentKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkQueuePresentKHR);
    if (std::strcmp(name, "vkCreateImage") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCreateImage);
    if (std::strcmp(name, "vkDestroyImage") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkDestroyImage);
    if (std::strcmp(name, "vkGetImageMemoryRequirements") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkGetImageMemoryRequirements);
    if (std::strcmp(name, "vkAllocateMemory") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkAllocateMemory);
    if (std::strcmp(name, "vkFreeMemory") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkFreeMemory);
    if (std::strcmp(name, "vkBindImageMemory") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkBindImageMemory);
    if (std::strcmp(name, "vkCreateImageView") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCreateImageView);
    if (std::strcmp(name, "vkDestroyImageView") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkDestroyImageView);
    if (std::strcmp(name, "vkQueueWaitIdle") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkQueueWaitIdle);
    if (std::strcmp(name, "vkQueueSubmit") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkQueueSubmit);
    if (std::strcmp(name, "vkCreateBuffer") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCreateBuffer);
    if (std::strcmp(name, "vkDestroyBuffer") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkDestroyBuffer);
    if (std::strcmp(name, "vkGetBufferMemoryRequirements") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkGetBufferMemoryRequirements);
    if (std::strcmp(name, "vkBindBufferMemory") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkBindBufferMemory);
    if (std::strcmp(name, "vkMapMemory") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkMapMemory);
    if (std::strcmp(name, "vkUnmapMemory") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkUnmapMemory);
    if (std::strcmp(name, "vkCreateSampler") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCreateSampler);
    if (std::strcmp(name, "vkDestroySampler") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkDestroySampler);
    if (std::strcmp(name, "vkCreateDescriptorSetLayout") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCreateDescriptorSetLayout);
    if (std::strcmp(name, "vkDestroyDescriptorSetLayout") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkDestroyDescriptorSetLayout);
    if (std::strcmp(name, "vkCreateDescriptorPool") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCreateDescriptorPool);
    if (std::strcmp(name, "vkDestroyDescriptorPool") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkDestroyDescriptorPool);
    if (std::strcmp(name, "vkAllocateDescriptorSets") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkAllocateDescriptorSets);
    if (std::strcmp(name, "vkUpdateDescriptorSets") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkUpdateDescriptorSets);
    if (std::strcmp(name, "vkCreatePipelineLayout") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCreatePipelineLayout);
    if (std::strcmp(name, "vkDestroyPipelineLayout") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkDestroyPipelineLayout);
    if (std::strcmp(name, "vkCreateShaderModule") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCreateShaderModule);
    if (std::strcmp(name, "vkDestroyShaderModule") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkDestroyShaderModule);
    if (std::strcmp(name, "vkCreateComputePipelines") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCreateComputePipelines);
    if (std::strcmp(name, "vkDestroyPipeline") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkDestroyPipeline);
    if (std::strcmp(name, "vkCreateCommandPool") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCreateCommandPool);
    if (std::strcmp(name, "vkDestroyCommandPool") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkDestroyCommandPool);
    if (std::strcmp(name, "vkAllocateCommandBuffers") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkAllocateCommandBuffers);
    if (std::strcmp(name, "vkResetCommandBuffer") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkResetCommandBuffer);
    if (std::strcmp(name, "vkBeginCommandBuffer") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkBeginCommandBuffer);
    if (std::strcmp(name, "vkEndCommandBuffer") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkEndCommandBuffer);
    if (std::strcmp(name, "vkCmdPipelineBarrier") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCmdPipelineBarrier);
    if (std::strcmp(name, "vkCmdBlitImage") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCmdBlitImage);
    if (std::strcmp(name, "vkCmdCopyImageToBuffer") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCmdCopyImageToBuffer);
    if (std::strcmp(name, "vkCmdCopyBufferToImage") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCmdCopyBufferToImage);
    if (std::strcmp(name, "vkCmdBindPipeline") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCmdBindPipeline);
    if (std::strcmp(name, "vkCmdBindDescriptorSets") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCmdBindDescriptorSets);
    if (std::strcmp(name, "vkCmdPushConstants") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCmdPushConstants);
    if (std::strcmp(name, "vkCmdDispatch") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCmdDispatch);
    if (std::strcmp(name, "vkCreateSemaphore") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCreateSemaphore);
    if (std::strcmp(name, "vkDestroySemaphore") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkDestroySemaphore);
    if (std::strcmp(name, "vkCreateFence") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkCreateFence);
    if (std::strcmp(name, "vkDestroyFence") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkDestroyFence);
    if (std::strcmp(name, "vkGetFenceStatus") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkGetFenceStatus);
    if (std::strcmp(name, "vkWaitForFences") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkWaitForFences);
    if (std::strcmp(name, "vkResetFences") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkResetFences);
    return nullptr;
}

VKAPI_ATTR VkResult VKAPI_CALL mock_set_loader_data(VkDevice, void*) {
    return VK_SUCCESS;
}

void write_cfg(const std::string& path, bool enabled, bool upscale) {
    std::ofstream f(path);
    f << "[global]\n"
      << "enabled = " << (enabled ? 1 : 0) << "\n"
      << "upscale_enabled = " << (upscale ? 1 : 0) << "\n"
      << "present_mode = fifo\n";
    f.close();
}

} // namespace

int main(int argc, char** argv) {
    const char* so_path = (argc > 1) ? argv[1] : "plugin/bin/libally_fg_vk.so";
    std::string cfg_path = "/tmp/ally_fg_test_" + std::to_string(getpid()) + ".ini";
    write_cfg(cfg_path, false, false);

    setenv("SteamAppId", "2246340", 1); // Monster Hunter Wilds
    setenv("ALLY_FG_CONFIG", cfg_path.c_str(), 1);
    unsetenv("ALLY_FG");
    unsetenv("ALLY_SR");
    unsetenv("DISABLE_ALLY_FG");

    void* dl = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", so_path, dlerror());
        unlink(cfg_path.c_str());
        return 1;
    }

    auto negotiate = reinterpret_cast<PFN_vkNegotiateLoaderLayerInterfaceVersion>(
        dlsym(dl, "vkNegotiateLoaderLayerInterfaceVersion"));
    assert(negotiate != nullptr);

    VkNegotiateLayerInterface ni{};
    ni.sType = LAYER_NEGOTIATE_INTERFACE_STRUCT;
    ni.loaderLayerInterfaceVersion = 2;
    assert(negotiate(&ni) == VK_SUCCESS);
    assert(ni.pfnGetInstanceProcAddr != nullptr);
    assert(ni.pfnGetDeviceProcAddr != nullptr);

    auto gipa = ni.pfnGetInstanceProcAddr;
    auto gdpa = ni.pfnGetDeviceProcAddr;

    // 1. Pre-instance & NULL handle safety (Vulkan 1.2+ VUID-vkGetInstanceProcAddr-instance-09007)
    assert(gipa(VK_NULL_HANDLE, "vkCreateInstance") != nullptr);
    assert(gipa(VK_NULL_HANDLE, "vkCreateDevice") == nullptr);
    assert(gipa(VK_NULL_HANDLE, "vkGetDeviceProcAddr") == nullptr);
    assert(gipa(VK_NULL_HANDLE, "vkCreateSwapchainKHR") == nullptr);
    assert(gipa(VK_NULL_HANDLE, "vkQueuePresentKHR") == nullptr);
    assert(gdpa(VK_NULL_HANDLE, "vkCreateSwapchainKHR") == nullptr);
    assert(gdpa(VK_NULL_HANDLE, "vkDestroyDevice") == nullptr);

    // 2. CreateInstance
    auto fnCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(gipa(VK_NULL_HANDLE, "vkCreateInstance"));
    VkLayerInstanceLink inst_link{};
    inst_link.pfnNextGetInstanceProcAddr = strict_next_gipa;
    VkLayerInstanceCreateInfo inst_lci{};
    inst_lci.sType = VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO;
    inst_lci.function = VK_LAYER_LINK_INFO;
    inst_lci.u.pLayerInfo = &inst_link;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pNext = &inst_lci;
    VkInstance inst = VK_NULL_HANDLE;
    assert(fnCreateInstance(&ici, nullptr, &inst) == VK_SUCCESS);
    assert(inst == g_inst);

    // 3. CreateDevice against STRICT downstream layer (lsfg-vk 2.x / openfg):
    //    Must pass valid VkInstance to nextGIPA, NEVER VK_NULL_HANDLE!
    auto fnCreateDevice = reinterpret_cast<PFN_vkCreateDevice>(gipa(inst, "vkCreateDevice"));
    assert(fnCreateDevice != nullptr);

    auto make_device = [&](bool compute_only) -> VkDevice {
        g_create_device_for_compute = compute_only;
        VkLayerDeviceLink dev_link{};
        dev_link.pfnNextGetInstanceProcAddr = strict_next_gipa;
        dev_link.pfnNextGetDeviceProcAddr = strict_next_gdpa;
        VkLayerDeviceCreateInfo dev_cb{};
        dev_cb.sType = VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO;
        dev_cb.function = VK_LOADER_DATA_CALLBACK;
        dev_cb.u.pfnSetDeviceLoaderData = mock_set_loader_data;
        VkLayerDeviceCreateInfo dev_lci{};
        dev_lci.sType = VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO;
        dev_lci.pNext = &dev_cb;
        dev_lci.function = VK_LAYER_LINK_INFO;
        dev_lci.u.pLayerInfo = &dev_link;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &dev_lci;
        VkDevice dev = VK_NULL_HANDLE;
        assert(fnCreateDevice(g_phys, &dci, nullptr, &dev) == VK_SUCCESS);
        return dev;
    };

    VkDevice dev_sc = make_device(false);
    assert(dev_sc == g_dev_sc);
    assert(g_strict_null_gipa_violations == 0);

    // 4. Compute-only device without VK_KHR_swapchain: GDPA MUST return nullptr for swapchain fns
    VkDevice dev_comp = make_device(true);
    assert(dev_comp == g_dev_comp);
    assert(gdpa(dev_comp, "vkCreateSwapchainKHR") == nullptr);
    assert(gdpa(dev_comp, "vkAcquireNextImage2KHR") == nullptr);
    assert(gdpa(dev_comp, "vkQueuePresentKHR") == nullptr);
    assert(gdpa(dev_comp, "vkDestroyDevice") != nullptr);

    // Swapchain device without vkAcquireNextImage2KHR in mock: MUST return nullptr for missing fn
    assert(gdpa(dev_sc, "vkCreateSwapchainKHR") != nullptr);
    assert(gdpa(dev_sc, "vkQueuePresentKHR") != nullptr);
    assert(gdpa(dev_sc, "vkAcquireNextImage2KHR") == nullptr);

    auto fnGetQueue = reinterpret_cast<PFN_vkGetDeviceQueue>(gdpa(dev_sc, "vkGetDeviceQueue"));
    auto fnCreateSC = reinterpret_cast<PFN_vkCreateSwapchainKHR>(gdpa(dev_sc, "vkCreateSwapchainKHR"));
    auto fnGetSCImgs = reinterpret_cast<PFN_vkGetSwapchainImagesKHR>(gdpa(dev_sc, "vkGetSwapchainImagesKHR"));
    auto fnAcquire = reinterpret_cast<PFN_vkAcquireNextImageKHR>(gdpa(dev_sc, "vkAcquireNextImageKHR"));
    auto fnDestroySC = reinterpret_cast<PFN_vkDestroySwapchainKHR>(gdpa(dev_sc, "vkDestroySwapchainKHR"));
    auto fnPresent = reinterpret_cast<PFN_vkQueuePresentKHR>(gdpa(dev_sc, "vkQueuePresentKHR"));
    auto fnDestroyDev = reinterpret_cast<PFN_vkDestroyDevice>(gdpa(dev_sc, "vkDestroyDevice"));
    auto fnDestroyInst = reinterpret_cast<PFN_vkDestroyInstance>(gipa(inst, "vkDestroyInstance"));

    // NULL destroy calls must be safe no-ops
    fnDestroyDev(VK_NULL_HANDLE, nullptr);
    fnDestroyInst(VK_NULL_HANDLE, nullptr);
    assert(g_destroy_device_calls == 0);
    assert(g_destroy_instance_calls == 0);

    VkQueue q_gfx = VK_NULL_HANDLE;
    VkQueue q_comp = VK_NULL_HANDLE;
    fnGetQueue(dev_sc, 0, 0, &q_gfx);
    fnGetQueue(dev_sc, 1, 0, &q_comp);

    // 5. Passive passthrough when FG=0 & SR=0: ZERO mutations, ZERO GetSwapchainImagesKHR calls
    VkSwapchainCreateInfoKHR sc_ci{};
    sc_ci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sc_ci.surface = reinterpret_cast<VkSurfaceKHR>(1);
    sc_ci.minImageCount = 3;
    sc_ci.imageFormat = VK_FORMAT_B8G8R8A8_UNORM;
    sc_ci.imageExtent = {1280, 720};
    sc_ci.imageArrayLayers = 1;
    sc_ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    sc_ci.presentMode = VK_PRESENT_MODE_IMMEDIATE_KHR;

    VkSwapchainKHR sc1 = VK_NULL_HANDLE;
    assert(fnCreateSC(dev_sc, &sc_ci, nullptr, &sc1) == VK_SUCCESS);
    assert(g_last_sc_ci.minImageCount == 3);
    assert(g_last_sc_ci.imageUsage == sc_ci.imageUsage);
    assert(g_last_sc_ci.presentMode == VK_PRESENT_MODE_IMMEDIATE_KHR);
    assert(g_get_sc_images_calls == 0);

    uint32_t img_idx = 0;
    VkResult pres_res = VK_ERROR_UNKNOWN;
    VkPresentInfoKHR pi{};
    pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    pi.swapchainCount = 1;
    pi.pSwapchains = &sc1;
    pi.pImageIndices = &img_idx;
    pi.pResults = &pres_res;
    assert(fnPresent(q_gfx, &pi) == VK_SUCCESS);
    assert(pres_res == VK_SUCCESS);

    // 6. Non-graphics compute-only queue MUST NOT trigger FG recreate even after toggling FG ON
    sleep(1); // ensure mtime advances
    write_cfg(cfg_path, true, false);
    assert(fnPresent(q_comp, &pi) == VK_SUCCESS);

    // 7. Graphics+compute queue toggling FG ON triggers a single clean VK_ERROR_OUT_OF_DATE_KHR recreate
    sleep(1);
    write_cfg(cfg_path, true, false);
    assert(fnPresent(q_gfx, &pi) == VK_ERROR_OUT_OF_DATE_KHR);
    assert(pres_res == VK_ERROR_OUT_OF_DATE_KHR);
    // Second present without config change must NOT loop OUT_OF_DATE
    assert(fnPresent(q_gfx, &pi) == VK_SUCCESS);

    // 8. Recreate with FG=1: respects VkSwapchainPresentModesCreateInfoEXT (no FIFO if excluded) & caps minImageCount at 8
    VkPresentModeKHR no_fifo_modes[2] = {VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR};
    VkSwapchainPresentModesCreateInfoEXT pm_ci{};
    pm_ci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODES_CREATE_INFO_EXT;
    pm_ci.presentModeCount = 2;
    pm_ci.pPresentModes = no_fifo_modes;

    VkSwapchainCreateInfoKHR sc_ci2 = sc_ci;
    sc_ci2.pNext = &pm_ci;
    sc_ci2.minImageCount = 6; // 6 + 3 = 9 -> must cap at 8!
    sc_ci2.oldSwapchain = sc1;
    VkSwapchainKHR sc2 = VK_NULL_HANDLE;
    assert(fnCreateSC(dev_sc, &sc_ci2, nullptr, &sc2) == VK_SUCCESS);
    assert(g_last_sc_ci.minImageCount == 8);
    assert((g_last_sc_ci.imageUsage & (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT))
           == (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT));
    assert(g_last_sc_ci.presentMode == VK_PRESENT_MODE_IMMEDIATE_KHR); // did NOT violate pNext present modes!
    assert(g_get_sc_images_calls >= 2);

    // 9. Failed create fallback MUST clear oldSwapchain on retry
    g_all_sc_cis.clear();
    g_fail_first_sc_create = true;
    VkSwapchainCreateInfoKHR sc_ci3 = sc_ci;
    sc_ci3.oldSwapchain = sc2;
    VkSwapchainKHR sc3 = VK_NULL_HANDLE;
    assert(fnCreateSC(dev_sc, &sc_ci3, nullptr, &sc3) == VK_SUCCESS);
    assert(g_all_sc_cis.size() == 2);
    assert(g_all_sc_cis[0].oldSwapchain == sc2);
    assert(g_all_sc_cis[1].oldSwapchain == VK_NULL_HANDLE);

    // 10. VK_EXT_swapchain_maintenance1 present fence: live recreate MUST return VK_SUBOPTIMAL_KHR
    //     for both VK_SUCCESS and VK_SUBOPTIMAL_KHR from driver, and MUST preserve VK_ERROR_DEVICE_LOST!
    write_cfg(cfg_path, false, false);
    VkSwapchainKHR sc_pf = VK_NULL_HANDLE;
    assert(fnCreateSC(dev_sc, &sc_ci, nullptr, &sc_pf) == VK_SUCCESS);
    // Toggle FG ON via atomic rename (same second, new inode & different size!)
    {
        std::string tmp_cfg = cfg_path + ".new";
        write_cfg(tmp_cfg, true, false);
        assert(std::rename(tmp_cfg.c_str(), cfg_path.c_str()) == 0);
    }
    VkFence dummy_fence = reinterpret_cast<VkFence>(0x5555);
    VkSwapchainPresentFenceInfoEXT pf_info{};
    pf_info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT;
    pf_info.swapchainCount = 1;
    pf_info.pFences = &dummy_fence;
    VkPresentInfoKHR pi_pf{};
    pi_pf.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    pi_pf.pNext = &pf_info;
    pi_pf.swapchainCount = 1;
    pi_pf.pSwapchains = &sc_pf;
    pi_pf.pImageIndices = &img_idx;
    g_mock_present_result = VK_SUBOPTIMAL_KHR;
    assert(fnPresent(q_gfx, &pi_pf) == VK_SUBOPTIMAL_KHR);

    // Next swapchain: force_recreate MUST NOT overwrite negative errors (DEVICE_LOST / SURFACE_LOST_KHR)
    write_cfg(cfg_path, false, false);
    VkSwapchainKHR sc_dl = VK_NULL_HANDLE;
    assert(fnCreateSC(dev_sc, &sc_ci, nullptr, &sc_dl) == VK_SUCCESS);
    {
        std::string tmp_cfg = cfg_path + ".dl";
        write_cfg(tmp_cfg, true, false);
        assert(std::rename(tmp_cfg.c_str(), cfg_path.c_str()) == 0);
    }
    VkPresentInfoKHR pi_dl = pi_pf;
    pi_dl.pSwapchains = &sc_dl;
    g_mock_present_result = VK_ERROR_DEVICE_LOST;
    assert(fnPresent(q_gfx, &pi_dl) == VK_ERROR_DEVICE_LOST);
    g_mock_present_result = VK_ERROR_SURFACE_LOST_KHR;
    assert(fnPresent(q_gfx, &pi_dl) == VK_ERROR_SURFACE_LOST_KHR);
    g_mock_present_result = VK_SUCCESS;
    fnDestroySC(dev_sc, sc_dl, nullptr);
    fnDestroySC(dev_sc, sc_pf, nullptr);

    // 11. Stereo (imageArrayLayers > 1) and PROTECTED swapchains MUST pass through unmodified
    write_cfg(cfg_path, true, true);
    VkSwapchainCreateInfoKHR sc_stereo = sc_ci;
    sc_stereo.imageArrayLayers = 2;
    VkSwapchainKHR sc4 = VK_NULL_HANDLE;
    assert(fnCreateSC(dev_sc, &sc_stereo, nullptr, &sc4) == VK_SUCCESS);
    assert(g_last_sc_ci.minImageCount == 3);
    assert(g_last_sc_ci.imageExtent.width == 1280 && g_last_sc_ci.imageExtent.height == 720);
    fnDestroySC(dev_sc, sc4, nullptr);

    VkSwapchainCreateInfoKHR sc_prot = sc_ci;
    sc_prot.flags = VK_SWAPCHAIN_CREATE_PROTECTED_BIT_KHR;
    VkSwapchainKHR sc5 = VK_NULL_HANDLE;
    assert(fnCreateSC(dev_sc, &sc_prot, nullptr, &sc5) == VK_SUCCESS);
    assert(g_last_sc_ci.minImageCount == 3);
    assert(g_last_sc_ci.imageExtent.width == 1280 && g_last_sc_ci.imageExtent.height == 720);
    fnDestroySC(dev_sc, sc5, nullptr);

    // 12. Virtual SR swapchain (mutable format + Wayland 0xFFFFFFFF resize guard + clean teardown):
    write_cfg(cfg_path, false, true);
    g_created_images = g_destroyed_images = g_created_views = g_destroyed_views = g_alloc_mem = g_free_mem = 0;
    g_saw_view_usage = false;
    VkSwapchainCreateInfoKHR sc_sr_ci = sc_ci;
    sc_sr_ci.flags = VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR;
    sc_sr_ci.imageFormat = VK_FORMAT_B8G8R8A8_SRGB;
    VkSwapchainKHR sc_sr = VK_NULL_HANDLE;
    assert(fnCreateSC(dev_sc, &sc_sr_ci, nullptr, &sc_sr) == VK_SUCCESS);
    assert(g_last_sc_ci.imageExtent.width == 1920 && g_last_sc_ci.imageExtent.height == 1080);
    // 3 virtual LR images + 6 views (3 SRGB + 3 paired UNORM views for perceptual shader sampling)
    assert(g_created_images == 3 && g_created_views == 6 && g_alloc_mem == 3);
    assert(g_saw_view_usage && g_last_view_usage.usage == VK_IMAGE_USAGE_SAMPLED_BIT);

    // GetSwapchainImagesKHR returns virtual LR handles (>= 2000), not real HR handles (1000..1002)
    uint32_t sc_cnt = 0;
    assert(fnGetSCImgs(dev_sc, sc_sr, &sc_cnt, nullptr) == VK_SUCCESS && sc_cnt == 3);
    std::vector<VkImage> lr_handles(sc_cnt);
    assert(fnGetSCImgs(dev_sc, sc_sr, &sc_cnt, lr_handles.data()) == VK_SUCCESS);
    assert(reinterpret_cast<uintptr_t>(lr_handles[0]) >= 2000u);

    // AcquireNextImageKHR: suppresses synthetic Gamescope X11 SUBOPTIMAL when currentExtent == lr_extent (1280x720)
    g_mock_acquire_result = VK_SUBOPTIMAL_KHR;
    g_mock_current_extent = {1280, 720};
    uint32_t aq_idx = 0;
    assert(fnAcquire(dev_sc, sc_sr, UINT64_MAX, VK_NULL_HANDLE, VK_NULL_HANDLE, &aq_idx) == VK_SUCCESS);

    // AcquireNextImageKHR: MUST NOT mask Wayland dynamic extent (0xFFFFFFFF, 0xFFFFFFFF) SUBOPTIMAL!
    g_mock_current_extent = {0xFFFFFFFFu, 0xFFFFFFFFu};
    assert(fnAcquire(dev_sc, sc_sr, UINT64_MAX, VK_NULL_HANDLE, VK_NULL_HANDLE, &aq_idx) == VK_SUBOPTIMAL_KHR);
    g_mock_acquire_result = VK_SUCCESS;
    g_mock_current_extent = {1280, 720};

    // Destroying virtual SR swapchain must synchronously free all virtual LR images/views/memory
    fnDestroySC(dev_sc, sc_sr, nullptr);
    assert(g_destroyed_images == 3 && g_destroyed_views == 6 && g_free_mem == 3);

    // 12b. Per-surface SR disable isolation + NEVER present UNDEFINED sc_images on failed virtual_sr init
    {
        auto fnDestroySurf = reinterpret_cast<PFN_vkDestroySurfaceKHR>(gipa(inst, "vkDestroySurfaceKHR"));
        assert(fnDestroySurf != nullptr);
        VkSwapchainCreateInfoKHR sc_bad_ci = sc_sr_ci;
        sc_bad_ci.surface = reinterpret_cast<VkSurfaceKHR>(2);
        VkSwapchainKHR sc_bad = VK_NULL_HANDLE;
        assert(fnCreateSC(dev_sc, &sc_bad_ci, nullptr, &sc_bad) == VK_SUCCESS);
        assert(g_last_sc_ci.imageExtent.width == 1920 && g_last_sc_ci.imageExtent.height == 1080);

        // Present on compute-only queue q_comp: init_sr_gpu fails -> MUST return OUT_OF_DATE WITHOUT calling QueuePresentKHR!
        int pres_before = g_present_calls;
        VkPresentInfoKHR pi_bad{};
        pi_bad.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi_bad.swapchainCount = 1;
        pi_bad.pSwapchains = &sc_bad;
        pi_bad.pImageIndices = &img_idx;
        assert(fnPresent(q_comp, &pi_bad) == VK_ERROR_OUT_OF_DATE_KHR);
        assert(g_present_calls == pres_before);
        // Second in-flight frame before recreate MUST ALSO NOT present UNDEFINED sc_images!
        assert(fnPresent(q_comp, &pi_bad) == VK_ERROR_OUT_OF_DATE_KHR);
        assert(g_present_calls == pres_before);

        // Primary surface (1) MUST NOT be poisoned by secondary surface (2)!
        VkSwapchainKHR sc_good = VK_NULL_HANDLE;
        assert(fnCreateSC(dev_sc, &sc_sr_ci, nullptr, &sc_good) == VK_SUCCESS);
        assert(g_last_sc_ci.imageExtent.width == 1920 && g_last_sc_ci.imageExtent.height == 1080);

        // Recreate on failing surface (2) cleanly falls back to LR 1280x720 (no infinite recreate loop)
        VkSwapchainKHR sc_bad2 = VK_NULL_HANDLE;
        assert(fnCreateSC(dev_sc, &sc_bad_ci, nullptr, &sc_bad2) == VK_SUCCESS);
        assert(g_last_sc_ci.imageExtent.width == 1280 && g_last_sc_ci.imageExtent.height == 720);

        fnDestroySC(dev_sc, sc_bad, nullptr);
        fnDestroySC(dev_sc, sc_bad2, nullptr);
        fnDestroySC(dev_sc, sc_good, nullptr);

        // Destroying surface (2) clears the per-surface disable latch so future surface handle reuse works!
        fnDestroySurf(inst, reinterpret_cast<VkSurfaceKHR>(2), nullptr);
        assert(g_destroy_surface_calls == 1);
        VkSwapchainKHR sc_reused = VK_NULL_HANDLE;
        assert(fnCreateSC(dev_sc, &sc_bad_ci, nullptr, &sc_reused) == VK_SUCCESS);
        assert(g_last_sc_ci.imageExtent.width == 1920 && g_last_sc_ci.imageExtent.height == 1080);
        fnDestroySC(dev_sc, sc_reused, nullptr);
    }

    // 12c. Gamescope WSI Virtual SR synthetic VK_ERROR_OUT_OF_DATE_KHR suppression regression test:
    //      Gamescope XWayland WSI presents our 1920x1080 HR swapchain cleanly and then synthetically
    //      returns VK_ERROR_OUT_OF_DATE_KHR because cachedWindowRect (1280x720) != swapchain.extent (1920x1080).
    {
        write_cfg(cfg_path, false, true);
        VkSwapchainCreateInfoKHR sc_gs_ci = sc_sr_ci;
        sc_gs_ci.surface = reinterpret_cast<VkSurfaceKHR>(1);
        VkSwapchainKHR sc_gs = VK_NULL_HANDLE;
        assert(fnCreateSC(dev_sc, &sc_gs_ci, nullptr, &sc_gs) == VK_SUCCESS);
        assert(g_last_sc_ci.imageExtent.width == 1920 && g_last_sc_ci.imageExtent.height == 1080);

        uint32_t gs_idx = 0;
        VkResult gs_res = VK_SUCCESS;
        VkPresentInfoKHR pi_gs{};
        pi_gs.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi_gs.swapchainCount = 1;
        pi_gs.pSwapchains = &sc_gs;
        pi_gs.pImageIndices = &gs_idx;
        pi_gs.pResults = &gs_res;

        // Synthetic Gamescope OUT_OF_DATE when currentExtent == lr_extent (1280x720):
        // MUST return VK_SUCCESS without calling QueueWaitIdle or recreating semaphores!
        g_mock_current_extent = {1280, 720};
        g_mock_present_result = VK_ERROR_OUT_OF_DATE_KHR;
        int qwi_before = g_queue_wait_idle_calls;
        int sem_before = g_destroyed_sems;
        assert(fnPresent(q_gfx, &pi_gs) == VK_SUCCESS);
        assert(gs_res == VK_SUCCESS);
        assert(g_queue_wait_idle_calls == qwi_before);
        assert(g_destroyed_sems == sem_before);

        // Live toggle OFF with VK_EXT_swapchain_maintenance1 present fence while Gamescope returns synthetic OUT_OF_DATE:
        // MUST return VK_SUBOPTIMAL_KHR so caller still waits on the signaled present fence before recreating.
        sleep(1);
        write_cfg(cfg_path, false, false);
        VkFence pfence = reinterpret_cast<VkFence>(9999);
        VkSwapchainPresentFenceInfoEXT pf_info{};
        pf_info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT;
        pf_info.swapchainCount = 1;
        pf_info.pFences = &pfence;
        pi_gs.pNext = &pf_info;
        assert(fnPresent(q_gfx, &pi_gs) == VK_SUBOPTIMAL_KHR);
        assert(gs_res == VK_SUBOPTIMAL_KHR);
        pi_gs.pNext = nullptr;

        // Genuine resize (currentExtent changed to 1920x1080 != lr_extent 1280x720):
        // MUST pass OUT_OF_DATE through WITHOUT illegally double-submitting ood_fence (VUID-vkQueueSubmit-fence-00064)
        // and WITHOUT destroying the WSI wait semaphore before vkDestroySwapchainKHR (VUID-vkDestroySemaphore-semaphore-05149)!
        g_mock_current_extent = {1920, 1080};
        VkFence ood_fence = reinterpret_cast<VkFence>(10001);
        VkSwapchainPresentFenceInfoEXT ood_pf{};
        ood_pf.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT;
        ood_pf.swapchainCount = 1;
        ood_pf.pFences = &ood_fence;
        pi_gs.pNext = &ood_pf;
        g_signaled_fences.clear();
        int sem_dest_before = g_destroyed_sems;
        assert(fnPresent(q_gfx, &pi_gs) == VK_ERROR_OUT_OF_DATE_KHR);
        assert(mock_vkGetFenceStatus(dev_sc, ood_fence) == VK_NOT_READY);
        assert(g_destroyed_sems == sem_dest_before);
        pi_gs.pNext = nullptr;

        // Wayland dynamic extent (0xFFFFFFFF, 0xFFFFFFFF): MUST NOT mask OUT_OF_DATE!
        g_mock_current_extent = {0xFFFFFFFFu, 0xFFFFFFFFu};
        assert(fnPresent(q_gfx, &pi_gs) == VK_ERROR_OUT_OF_DATE_KHR);

        // Genuine fatal errors (DEVICE_LOST / SURFACE_LOST_KHR): MUST NEVER be masked!
        g_mock_current_extent = {1280, 720};
        g_mock_present_result = VK_ERROR_SURFACE_LOST_KHR;
        assert(fnPresent(q_gfx, &pi_gs) == VK_ERROR_SURFACE_LOST_KHR);
        g_mock_present_result = VK_ERROR_DEVICE_LOST;
        assert(fnPresent(q_gfx, &pi_gs) == VK_ERROR_DEVICE_LOST);

        g_mock_present_result = VK_SUCCESS;
        g_mock_current_extent = {1280, 720};
        fnDestroySC(dev_sc, sc_gs, nullptr);
    }

    // 12d. Virtual SR 540p/576p->1080p (XDNA-Omni Performance) swapchain + Gamescope WSI + clean teardown:
    for (VkExtent2D test_lr : std::vector<VkExtent2D>{{960, 540}, {1024, 576}, {1600, 900}}) {
        write_cfg(cfg_path, false, true);
        g_created_images = g_destroyed_images = g_created_views = g_destroyed_views = g_alloc_mem = g_free_mem = 0;
        VkSwapchainCreateInfoKHR sc_540_ci = sc_sr_ci;
        sc_540_ci.surface = reinterpret_cast<VkSurfaceKHR>(1);
        sc_540_ci.imageExtent = test_lr;
        VkSwapchainKHR sc_540 = VK_NULL_HANDLE;
        assert(fnCreateSC(dev_sc, &sc_540_ci, nullptr, &sc_540) == VK_SUCCESS);
        assert(g_last_sc_ci.imageExtent.width == 1920 && g_last_sc_ci.imageExtent.height == 1080);
        assert(g_created_images == 3 && g_created_views == 6 && g_alloc_mem == 3);

        uint32_t idx540 = 0;
        VkResult res540 = VK_SUCCESS;
        VkPresentInfoKHR pi_540{};
        pi_540.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi_540.swapchainCount = 1;
        pi_540.pSwapchains = &sc_540;
        pi_540.pImageIndices = &idx540;
        pi_540.pResults = &res540;

        // Synthetic Gamescope OUT_OF_DATE when currentExtent == lr_extent: MUST suppress to VK_SUCCESS!
        g_mock_current_extent = test_lr;
        g_mock_present_result = VK_ERROR_OUT_OF_DATE_KHR;
        assert(fnPresent(q_gfx, &pi_540) == VK_SUCCESS);
        assert(res540 == VK_SUCCESS);

        // Genuine resize to 1280x720 != test_lr: MUST pass OUT_OF_DATE through!
        g_mock_current_extent = {1280, 720};
        assert(fnPresent(q_gfx, &pi_540) == VK_ERROR_OUT_OF_DATE_KHR);

        g_mock_present_result = VK_SUCCESS;
        g_mock_current_extent = {1280, 720};
        fnDestroySC(dev_sc, sc_540, nullptr);
        // Every SR image/view/allocation created must be cleanly released on destroy!
        assert(g_created_images == g_destroyed_images);
        assert(g_created_views == g_destroyed_views);
        assert(g_alloc_mem == g_free_mem);
    }

    // 12e. Gamescope X11 non-bypass (flip:false) escape & cooldown regression test:
    //      Under Gamescope, Mesa X11 fallback returns VK_SUBOPTIMAL_KHR from AcquireNextImageKHR
    //      when 1920x1080 > 1280x720 X11 window. Layer MUST NOT suppress it (allowing immediate
    //      recreate back to flip:true), and after 3 consecutive bursts within 2s MUST enter a
    //      2s cooldown creating uncropped native 1280x720 instead of thrashing.
    {
        auto fnCreateXcb = reinterpret_cast<PFN_mock_vkCreateXcbSurfaceKHR>(gipa(inst, "vkCreateXcbSurfaceKHR"));
        auto fnDestroySurf = reinterpret_cast<PFN_vkDestroySurfaceKHR>(gipa(inst, "vkDestroySurfaceKHR"));
        assert(fnCreateXcb != nullptr && fnDestroySurf != nullptr);

        const char* orig_disp_env = std::getenv("DISPLAY");
        std::string saved_disp = orig_disp_env ? orig_disp_env : "";
        unsetenv("DISPLAY");
        setenv("GAMESCOPE_WAYLAND_DISPLAY", "gamescope-0", 1);
        setenv("ENABLE_GAMESCOPE_WSI", "1", 1);
        write_cfg(cfg_path, false, true);

        MockVkXcbSurfaceCreateInfoKHR xcb_ci{};
        xcb_ci.window = 0x2200060u;
        VkSurfaceKHR xcb_surf = VK_NULL_HANDLE;
        assert(fnCreateXcb(inst, &xcb_ci, nullptr, &xcb_surf) == VK_SUCCESS);
        assert(xcb_surf != VK_NULL_HANDLE && g_create_xcb_surf_calls == 1);

        VkSwapchainCreateInfoKHR sc_nb_ci = sc_sr_ci;
        sc_nb_ci.surface = xcb_surf;
        sc_nb_ci.imageExtent = {1280, 720};
        g_mock_current_extent = {1280, 720};

        // 3 consecutive flip:false AcquireNextImage SUBOPTIMAL bursts:
        // MUST pass SUBOPTIMAL through (never suppressed!) and also mark present non-bypass recreate.
        for (int attempt = 0; attempt < 3; ++attempt) {
            VkSwapchainKHR sc_nb = VK_NULL_HANDLE;
            assert(fnCreateSC(dev_sc, &sc_nb_ci, nullptr, &sc_nb) == VK_SUCCESS);
            assert(g_last_sc_ci.imageExtent.width == 1920 && g_last_sc_ci.imageExtent.height == 1080);
            g_mock_acquire_result = VK_SUBOPTIMAL_KHR;
            uint32_t nb_idx = 0;
            assert(fnAcquire(dev_sc, sc_nb, UINT64_MAX, VK_NULL_HANDLE, VK_NULL_HANDLE, &nb_idx) == VK_SUBOPTIMAL_KHR);
            g_mock_acquire_result = VK_SUCCESS;
            fnDestroySC(dev_sc, sc_nb, nullptr);
        }

        // 4th create inside 2s cooldown: MUST defer Virtual SR and keep native uncropped 1280x720!
        VkSwapchainKHR sc_cd = VK_NULL_HANDLE;
        assert(fnCreateSC(dev_sc, &sc_nb_ci, nullptr, &sc_cd) == VK_SUCCESS);
        assert(g_last_sc_ci.imageExtent.width == 1280 && g_last_sc_ci.imageExtent.height == 720);
        fnDestroySC(dev_sc, sc_cd, nullptr);

        // Destroying surface clears non-bypass cooldown & x11 surface map cleanly
        fnDestroySurf(inst, xcb_surf, nullptr);
        unsetenv("GAMESCOPE_WAYLAND_DISPLAY");
        unsetenv("ENABLE_GAMESCOPE_WSI");
        if (!saved_disp.empty()) setenv("DISPLAY", saved_disp.c_str(), 1);
    }

    // 12f. Native 1440p Virtual SR (720p/900p/1080p -> 2560x1440, XDNA-Omni 1440p) + clean teardown:
    for (VkExtent2D test_lr : std::vector<VkExtent2D>{{1280, 720}, {1600, 900}, {1920, 1080}}) {
        {
            std::ofstream f(cfg_path);
            f << "[global]\n"
              << "enabled = 0\n"
              << "upscale_enabled = 1\n"
              << "upscale_target = 1440p\n";
        }
        g_created_images = g_destroyed_images = g_created_views = g_destroyed_views = g_alloc_mem = g_free_mem = 0;
        VkSwapchainCreateInfoKHR sc_1440_ci = sc_sr_ci;
        sc_1440_ci.surface = reinterpret_cast<VkSurfaceKHR>(1);
        sc_1440_ci.imageExtent = test_lr;
        VkSwapchainKHR sc_1440 = VK_NULL_HANDLE;
        assert(fnCreateSC(dev_sc, &sc_1440_ci, nullptr, &sc_1440) == VK_SUCCESS);
        assert(g_last_sc_ci.imageExtent.width == 2560 && g_last_sc_ci.imageExtent.height == 1440);
        assert(g_created_images == 3 && g_created_views == 6 && g_alloc_mem == 3);

        uint32_t idx1440 = 0;
        VkResult res1440 = VK_SUCCESS;
        VkPresentInfoKHR pi_1440{};
        pi_1440.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi_1440.swapchainCount = 1;
        pi_1440.pSwapchains = &sc_1440;
        pi_1440.pImageIndices = &idx1440;
        pi_1440.pResults = &res1440;

        g_mock_current_extent = test_lr;
        g_mock_present_result = VK_ERROR_OUT_OF_DATE_KHR;
        assert(fnPresent(q_gfx, &pi_1440) == VK_SUCCESS);
        assert(res1440 == VK_SUCCESS);

        g_mock_current_extent = {2560, 1440};
        assert(fnPresent(q_gfx, &pi_1440) == VK_ERROR_OUT_OF_DATE_KHR);

        g_mock_present_result = VK_SUCCESS;
        g_mock_current_extent = {1280, 720};
        fnDestroySC(dev_sc, sc_1440, nullptr);
        assert(g_created_images == g_destroyed_images);
        assert(g_created_views == g_destroyed_views);
        assert(g_alloc_mem == g_free_mem);
    }

    // 12g. 1366x768 / 1360x768 / 854x480 snap to 1920x1080 + 16:10 1280x800->1920x1200 + tiny <512x288 untouched:
    {
        write_cfg(cfg_path, false, true);
        for (VkExtent2D snap_lr : std::vector<VkExtent2D>{{1366, 768}, {1360, 768}, {854, 480}}) {
            VkSwapchainCreateInfoKHR ci_s = sc_sr_ci;
            ci_s.surface = reinterpret_cast<VkSurfaceKHR>(1);
            ci_s.imageExtent = snap_lr;
            VkSwapchainKHR sc_s = VK_NULL_HANDLE;
            assert(fnCreateSC(dev_sc, &ci_s, nullptr, &sc_s) == VK_SUCCESS);
            assert(g_last_sc_ci.imageExtent.width == 1920 && g_last_sc_ci.imageExtent.height == 1080);
            fnDestroySC(dev_sc, sc_s, nullptr);
        }
        // 16:10 1280x800: fits 1728x1080 on 16:9 cap, or 1920x1200 on 16:10 (1920x1200) panel cap!
        {
            VkSwapchainCreateInfoKHR ci_1610 = sc_sr_ci;
            ci_1610.surface = reinterpret_cast<VkSurfaceKHR>(1);
            ci_1610.imageExtent = {1280, 800};
            VkSwapchainKHR sc_1610 = VK_NULL_HANDLE;
            assert(fnCreateSC(dev_sc, &ci_1610, nullptr, &sc_1610) == VK_SUCCESS);
            assert(g_last_sc_ci.imageExtent.width == 1728 && g_last_sc_ci.imageExtent.height == 1080);
            fnDestroySC(dev_sc, sc_1610, nullptr);

            g_mock_max_extent = {1920, 1200};
            assert(fnCreateSC(dev_sc, &ci_1610, nullptr, &sc_1610) == VK_SUCCESS);
            assert(g_last_sc_ci.imageExtent.width == 1920 && g_last_sc_ci.imageExtent.height == 1200);
            fnDestroySC(dev_sc, sc_1610, nullptr);
            g_mock_max_extent = {3840, 2160};
        }
        // Tiny splash/launcher swapchain (< 512x288) with FG=1 MUST NOT mutate minImageCount/presentMode!
        write_cfg(cfg_path, true, false);
        VkSwapchainCreateInfoKHR ci_tiny = sc_ci;
        ci_tiny.imageExtent = {320, 240};
        ci_tiny.minImageCount = 3;
        ci_tiny.presentMode = VK_PRESENT_MODE_IMMEDIATE_KHR;
        VkSwapchainKHR sc_tiny = VK_NULL_HANDLE;
        assert(fnCreateSC(dev_sc, &ci_tiny, nullptr, &sc_tiny) == VK_SUCCESS);
        assert(g_last_sc_ci.minImageCount == 3);
        assert(g_last_sc_ci.presentMode == VK_PRESENT_MODE_IMMEDIATE_KHR);
        fnDestroySC(dev_sc, sc_tiny, nullptr);
    }

    // 12h. Multi-swapchain VkPresentInfoKHR fanout (2 virtual SR swapchains, ZERO vkDeviceWaitIdle!)
    {
        write_cfg(cfg_path, false, true);
        VkSwapchainCreateInfoKHR ci_a = sc_sr_ci;
        ci_a.surface = reinterpret_cast<VkSurfaceKHR>(1);
        ci_a.imageExtent = {1280, 720};
        VkSwapchainCreateInfoKHR ci_b = sc_sr_ci;
        ci_b.surface = reinterpret_cast<VkSurfaceKHR>(3);
        ci_b.imageExtent = {1280, 720};
        VkSwapchainKHR sc_a = VK_NULL_HANDLE, sc_b = VK_NULL_HANDLE;
        assert(fnCreateSC(dev_sc, &ci_a, nullptr, &sc_a) == VK_SUCCESS);
        assert(fnCreateSC(dev_sc, &ci_b, nullptr, &sc_b) == VK_SUCCESS);

        VkSwapchainKHR scs[2] = {sc_a, sc_b};
        uint32_t idxs[2] = {0, 0};
        VkResult ress[2] = {VK_ERROR_UNKNOWN, VK_ERROR_UNKNOWN};
        VkPresentInfoKHR pi_multi{};
        pi_multi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi_multi.swapchainCount = 2;
        pi_multi.pSwapchains = scs;
        pi_multi.pImageIndices = idxs;
        pi_multi.pResults = ress;
        int dwi_before = g_device_wait_idle_calls;
        int pres_before = g_present_calls.load();
        assert(fnPresent(q_gfx, &pi_multi) == VK_SUCCESS);
        assert(ress[0] == VK_SUCCESS && ress[1] == VK_SUCCESS);
        assert(g_present_calls.load() == pres_before + 2);
        assert(g_device_wait_idle_calls == dwi_before);

        fnDestroySC(dev_sc, sc_a, nullptr);
        fnDestroySC(dev_sc, sc_b, nullptr);
    }

    // 13. Config parser hardening: NaN/inf sharpness, locale-independent ASCII float parsing,
    //     ';' comments in app profile, same-second inode change
    {
        float f_out = -1.0f;
        assert(allyfg::parse_float_ascii("0.35", f_out) && f_out > 0.34f && f_out < 0.36f);
        assert(allyfg::parse_float_ascii("75", f_out) && f_out > 74.9f && f_out < 75.1f);
        assert(allyfg::parse_float_ascii("0.5e0", f_out) && f_out > 0.49f && f_out < 0.51f);
        assert(!allyfg::parse_float_ascii("0,35", f_out));
        assert(!allyfg::parse_float_ascii("NaN", f_out));
        assert(!allyfg::parse_float_ascii("inf", f_out));
    }
    {
        std::ofstream f(cfg_path);
        f << "[global]\n"
          << "upscale_sharpness = NaN\n"
          << "[app:mygame.exe] ; inline comment\n"
          << "enabled = 1\n";
    }
    {
        allyfg::Config c = allyfg::load_config({"mygame.exe"});
        assert(std::isfinite(c.upscale_sharpness));
        assert(c.upscale_sharpness > 0.34f && c.upscale_sharpness < 0.36f);
        assert(c.enabled == true);
        assert(allyfg::has_explicit_app_profile({"mygame.exe"}));
        assert(!allyfg::has_explicit_app_profile({"other.exe"}));

        allyfg::ConfigWatcher cw({"mygame.exe"});
        assert(cw.get().enabled == true);
        std::string tmp2 = cfg_path + ".atomic";
        {
            std::ofstream f(tmp2);
            f << "[global]\n"
              << "upscale_sharpness = inf\n"
              << "[app:mygame.exe]\n"
              << "enabled = 0\n";
        }
        assert(std::rename(tmp2.c_str(), cfg_path.c_str()) == 0);
        assert(cw.poll_reload() == true);
        assert(cw.get().enabled == false);
        assert(std::isfinite(cw.get().upscale_sharpness));
    }

    // 13b. Config specificity: SteamAppId ALWAYS beats exe_name regardless of INI section order!
    {
        std::ofstream f(cfg_path);
        f << "[global]\n"
          << "enabled = 0\n"
          << "multiplier = 2\n"
          << "[app:2246340]\n"
          << "enabled = 1\n"
          << "multiplier = 3\n"
          << "[app:game.exe]\n"
          << "enabled = 0\n"
          << "multiplier = 4\n";
    }
    {
        // Note: load_config takes most-specific first (SteamAppId before exe_name)
        allyfg::Config c = allyfg::load_config({"2246340", "game.exe"});
        assert(c.enabled == true);
        assert(c.multiplier == 3);
    }

    // 14. In-process mock IPC v5 daemon ('V' NAK + 'K' ACK) + Paced Presenter Thread teardown test!
    {
        std::string sock_path = "/tmp/ally_fg_test_sock_" + std::to_string(getpid()) + ".sock";
        unlink(sock_path.c_str());
        int lfd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        assert(lfd >= 0);
        struct sockaddr_un sa{};
        sa.sun_family = AF_UNIX;
        std::strncpy(sa.sun_path, sock_path.c_str(), sizeof(sa.sun_path) - 1);
        assert(bind(lfd, reinterpret_cast<struct sockaddr*>(&sa), sizeof(sa)) == 0);
        assert(listen(lfd, 4) == 0);

        std::atomic<bool> srv_stop{false};
        std::atomic<int> srv_handshakes{0};
        std::atomic<int> srv_reqs{0};
        std::thread srv([&]() {
            auto recv_fd = [](int fd) -> int {
                char b = 0;
                struct iovec iov{&b, 1};
                alignas(struct cmsghdr) char cbuf[CMSG_SPACE(sizeof(int))] = {};
                struct msghdr msg{};
                msg.msg_iov = &iov;
                msg.msg_iovlen = 1;
                msg.msg_control = cbuf;
                msg.msg_controllen = sizeof(cbuf);
                if (recvmsg(fd, &msg, MSG_CMSG_CLOEXEC) <= 0 || b != 'H') return -1;
                for (auto* c = CMSG_FIRSTHDR(&msg); c; c = CMSG_NXTHDR(&msg, c)) {
                    if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS) {
                        int mfd = -1;
                        std::memcpy(&mfd, CMSG_DATA(c), sizeof(int));
                        return mfd;
                    }
                }
                return -1;
            };
            while (!srv_stop.load()) {
                struct timeval tv{0, 100000};
                fd_set rfds;
                FD_ZERO(&rfds);
                FD_SET(lfd, &rfds);
                if (select(lfd + 1, &rfds, nullptr, nullptr, &tv) <= 0) continue;
                int cfd = accept4(lfd, nullptr, nullptr, SOCK_CLOEXEC);
                if (cfd < 0) continue;
                setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
                int mfd = recv_fd(cfd);
                int hs = srv_handshakes.fetch_add(1);
                if (mfd < 0) { close(cfd); continue; }
                struct stat st{};
                assert(fstat(mfd, &st) == 0 && st.st_size >= static_cast<off_t>(sizeof(allyfg::ShmRegion)));
                int seals = fcntl(mfd, F_GET_SEALS);
                assert(seals >= 0 && (seals & F_SEAL_SHRINK) != 0);
                auto* reg = static_cast<allyfg::ShmRegion*>(
                    mmap(nullptr, sizeof(allyfg::ShmRegion), PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0));
                assert(reg != MAP_FAILED && reg->magic == allyfg::IPC_MAGIC && reg->version == allyfg::IPC_VERSION);
                if (hs == 0) {
                    // First connection: send 'V' version NAK to verify clean disconnect without hang!
                    char nak = 'V';
                    (void)send(cfd, &nak, 1, MSG_NOSIGNAL);
                    munmap(reg, sizeof(allyfg::ShmRegion));
                    close(mfd);
                    close(cfd);
                    continue;
                }
                reg->has_sr_model = allyfg::CAP_SR_OMNI;
                __atomic_store_n(&reg->loaded_models, allyfg::LOADED_VFI | allyfg::LOADED_OMNI, __ATOMIC_RELEASE);
                char ack = 'K';
                assert(send(cfd, &ack, 1, MSG_NOSIGNAL) == 1);
                while (!srv_stop.load()) {
                    allyfg::IpcReq req{};
                    ssize_t r = recv(cfd, &req, sizeof(req), MSG_WAITALL);
                    if (r != static_cast<ssize_t>(sizeof(req))) {
                        if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) continue;
                        break;
                    }
                    srv_reqs.fetch_add(1);
                    allyfg::IpcResp resp{0, req.slot};
                    if (req.op == allyfg::OP_PROCESS && req.slot < allyfg::SHM_SLOTS) {
                        auto& slot = reg->slots[req.slot];
                        slot.status = 0;
                        slot.ready = 1;
                        slot.scene_cut = 0;
                        slot.is_static = 0;
                        slot.resp_seq = slot.seq;
                        slot.out_model_id = allyfg::MODEL_XDNA_VFI;
                        slot.out_w = allyfg::XV_OUT_W;
                        slot.out_h = allyfg::XV_OUT_H;
                        slot.out_planes = allyfg::XV_PLANES;
                        slot.npu_ms = 5.0f;
                    }
                    if (send(cfd, &resp, sizeof(resp), MSG_NOSIGNAL) != static_cast<ssize_t>(sizeof(resp))) break;
                }
                munmap(reg, sizeof(allyfg::ShmRegion));
                close(mfd);
                close(cfd);
            }
        });

        setenv("ALLY_FG_SOCKET", sock_path.c_str(), 1);
        {
            std::ofstream f(cfg_path);
            f << "[global]\n"
              << "enabled = 1\n"
              << "multiplier = 2\n"
              << "async_npu = 0\n"
              << "upscale_enabled = 0\n"
              << "present_mode = fifo\n";
        }

        VkSwapchainCreateInfoKHR sc_ipc_ci = sc_ci;
        sc_ipc_ci.surface = reinterpret_cast<VkSurfaceKHR>(4);
        sc_ipc_ci.imageExtent = {1280, 720};
        // 14a. First swapchain hits 'V' NAK -> layer gracefully falls back to passthrough without hanging!
        VkSwapchainKHR sc_ipc_nak = VK_NULL_HANDLE;
        assert(fnCreateSC(dev_sc, &sc_ipc_ci, nullptr, &sc_ipc_nak) == VK_SUCCESS);
        uint32_t ipc_idx = 0;
        VkResult ipc_res = VK_ERROR_UNKNOWN;
        VkPresentInfoKHR pi_ipc{};
        pi_ipc.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi_ipc.swapchainCount = 1;
        pi_ipc.pSwapchains = &sc_ipc_nak;
        pi_ipc.pImageIndices = &ipc_idx;
        pi_ipc.pResults = &ipc_res;
        assert(fnPresent(q_gfx, &pi_ipc) == VK_SUCCESS);
        assert(srv_handshakes.load() >= 1);
        fnDestroySC(dev_sc, sc_ipc_nak, nullptr);

        // 14b. Second swapchain connects cleanly ('K' ACK), runs OP_PROCESS + compute composite + Paced Presenter Thread!
        VkSwapchainKHR sc_ipc = VK_NULL_HANDLE;
        assert(fnCreateSC(dev_sc, &sc_ipc_ci, nullptr, &sc_ipc) == VK_SUCCESS);
        pi_ipc.pSwapchains = &sc_ipc;
        int pres_before = g_present_calls.load();
        for (int f = 0; f < 4; ++f) {
            usleep(16000); // ~60 FPS real cadence so pacer computes realistic T_real
            assert(fnPresent(q_gfx, &pi_ipc) == VK_SUCCESS);
        }
        // Destroy swapchain drains & joins Paced Presenter Thread cleanly!
        fnDestroySC(dev_sc, sc_ipc, nullptr);
        assert(srv_handshakes.load() >= 2);
        assert(srv_reqs.load() >= 3);
        // At 2x multiplier over 4 frames (frame 0..1 primes, frames 2..3 interpolate -> >= 6 presents total!)
        assert(g_present_calls.load() >= pres_before + 6);

        srv_stop.store(true);
        srv.join();
        close(lfd);
        unlink(sock_path.c_str());
        unsetenv("ALLY_FG_SOCKET");
    }

    fnDestroySC(dev_sc, sc1, nullptr);
    fnDestroySC(dev_sc, sc2, nullptr);
    fnDestroySC(dev_sc, sc3, nullptr);
    fnDestroyDev(dev_comp, nullptr);
    fnDestroyDev(dev_sc, nullptr);
    fnDestroyInst(inst, nullptr);
    assert(g_destroy_device_calls == 2);
    assert(g_destroy_instance_calls == 1);
    assert(g_strict_null_gipa_violations == 0);

    dlclose(dl);
    unlink(cfg_path.c_str());
    std::printf("PASS: all 26 Vulkan layer spec, WSI, Gamescope-SR (720p+540p+1440p+snap+16:10+non-bypass), multi-swapchain, IPC v5 NAK/ACK, Paced Presenter, config specificity & coexistence tests succeeded!\n");
    return 0;
}

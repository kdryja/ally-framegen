// Standalone Vulkan loader mock test for libally_fg_vk.so spec compliance and
// coexistence with strict downstream implicit layers (e.g., lsfg-vk 2.x, openfg).

#define VK_NO_PROTOTYPES
#include "../third_party/include/vulkan/vk_layer.h"
#include "../third_party/include/vulkan/vulkan.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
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

VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateInstance(
        const VkInstanceCreateInfo*, const VkAllocationCallbacks*, VkInstance* pInstance) {
    *pInstance = g_inst;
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
    pCaps->currentExtent = {1280, 720};
    pCaps->minImageExtent = {1, 1};
    pCaps->maxImageExtent = {3840, 2160};
    pCaps->supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                               | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                               | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    return VK_SUCCESS;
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

VKAPI_ATTR VkResult VKAPI_CALL mock_vkQueuePresentKHR(VkQueue, const VkPresentInfoKHR*) {
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mock_vkDeviceWaitIdle(VkDevice) {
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
    if (std::strcmp(name, "vkQueuePresentKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(mock_vkQueuePresentKHR);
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

    // 1. Pre-instance & NULL handle safety
    assert(gipa(VK_NULL_HANDLE, "vkCreateInstance") != nullptr);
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
    std::printf("PASS: all 9 Vulkan layer spec & coexistence tests succeeded!\n");
    return 0;
}

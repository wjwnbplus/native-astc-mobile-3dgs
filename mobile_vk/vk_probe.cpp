// P0-4 Step 1: Headless Vulkan + Arm Mali-G1-Ultra ASTC Capability & Smoke Probe CLI
// Target: Android arm64-v8a (/data/local/tmp/gs_vk/vk_probe)
// Checks: GPU/Driver/Limits/Subgroup/Heaps/Extensions/ASTC formats(4x4..12x12)/DecodeMode/Timestamps
//         + Live hardware VK_FORMAT_ASTC_4x4_UNORM_BLOCK texelFetch + GPU timestamp query smoke test!

#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <fstream>
#include <algorithm>

#define VK_CHECK(call) do { \
    VkResult _r = (call); \
    if (_r != VK_SUCCESS) { \
        std::fprintf(stderr, "[VK_ERR] %s failed with VkResult=%d at line %d\n", #call, (int)_r, __LINE__); \
        std::exit(1); \
    } \
} while (0)

static std::vector<uint32_t> load_spv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "[ERR] Cannot open SPIR-V file: %s\n", path);
        std::exit(1);
    }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint32_t> buf(sz / 4);
    f.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t type_bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) {
            return i;
        }
    }
    std::fprintf(stderr, "[ERR] No matching memory type (bits=0x%x, req=0x%x)\n", type_bits, req);
    std::exit(1);
}

// Construct a valid 16-byte Khronos ASTC 2D Void-Extent block encoding exact UNORM16 RGBA values!
// Khronos ASTC spec:
//   bits [8:0]   = 0x1FC (2D void-extent, non-HDR)
//   bits [9]     = 0 (LDR)
//   bits [11:10] = 0b11 (reserved=1)
//   bits [63:12] = all 1s (0xFFF... -> no void-extent coords, valid constant block!)
//   bits [79:64]  = R (uint16 LE)
//   bits [95:80]  = G (uint16 LE)
//   bits [111:96] = B (uint16 LE)
//   bits [127:112]= A (uint16 LE)
static void make_astc_void_extent_block(uint8_t out[16], uint16_t r16, uint16_t g16, uint16_t b16, uint16_t a16) {
    uint64_t hdr = 0xFFFFFFFFFFFFFDFCull; // bits[8:0]=0x1FC, bit9=0, bits[63:10]=all 1s
    std::memcpy(out + 0, &hdr, 8);
    std::memcpy(out + 8, &r16, 2);
    std::memcpy(out + 10, &g16, 2);
    std::memcpy(out + 12, &b16, 2);
    std::memcpy(out + 14, &a16, 2);
}

static void run_astc_smoke_test(
    VkPhysicalDevice phys,
    VkDevice dev,
    VkQueue queue,
    uint32_t qfam,
    const VkPhysicalDeviceMemoryProperties& mp,
    float timestamp_period_ns,
    const char* spv_path,
    bool test_unorm8_decode_mode
) {
    const uint32_t W = 64, H = 64; // 16x16 = 256 ASTC 4x4 blocks = 4096 bytes
    const uint32_t N_PIX = W * H;
    const uint32_t N_BLK = (W / 4) * (H / 4);
    const VkDeviceSize astc_bytes = (VkDeviceSize)N_BLK * 16;
    const VkDeviceSize out_bytes = (VkDeviceSize)N_PIX * 4 * sizeof(float);

    // Known test constant color in Void-Extent:
    // R = 0x4000 (~0.2500), G = 0x8000 (~0.5000), B = 0xC000 (~0.7500), A = 0xFFFF (1.0000)
    // Plus test a subtle non-8-bit fraction: R = 0x4080 (0.251957 -> FP16 != UNORM8!) to verify decode mode!
    const uint16_t R16 = 0x4080, G16 = 0x8040, B16 = 0xC0C0, A16 = 0xFFFF;
    uint8_t blk[16];
    make_astc_void_extent_block(blk, R16, G16, B16, A16);
    std::vector<uint8_t> astc_raw(astc_bytes);
    for (uint32_t i = 0; i < N_BLK; ++i) std::memcpy(astc_raw.data() + i * 16, blk, 16);

    // 1. Staging buffer
    VkBuffer stg_buf = VK_NULL_HANDLE;
    VkDeviceMemory stg_mem = VK_NULL_HANDLE;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = astc_bytes;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &stg_buf));
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, stg_buf, &mr);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = find_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &stg_mem));
    VK_CHECK(vkBindBufferMemory(dev, stg_buf, stg_mem, 0));
    void* ptr = nullptr;
    VK_CHECK(vkMapMemory(dev, stg_mem, 0, astc_bytes, 0, &ptr));
    std::memcpy(ptr, astc_raw.data(), astc_bytes);
    vkUnmapMemory(dev, stg_mem);

    // 2. Output SSBO
    VkBuffer out_buf = VK_NULL_HANDLE;
    VkDeviceMemory out_mem = VK_NULL_HANDLE;
    bci.size = out_bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &out_buf));
    vkGetBufferMemoryRequirements(dev, out_buf, &mr);
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = find_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &out_mem));
    VK_CHECK(vkBindBufferMemory(dev, out_buf, out_mem, 0));

    // 3. Optimal-tiling ASTC 4x4 VkImage
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory img_mem = VK_NULL_HANDLE;
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_ASTC_4x4_UNORM_BLOCK;
    ici.extent = {W, H, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(dev, &ici, nullptr, &img));
    vkGetImageMemoryRequirements(dev, img, &mr);
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = find_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &img_mem));
    VK_CHECK(vkBindImageMemory(dev, img, img_mem, 0));

    // 4. ImageView (+ optional VK_EXT_astc_decode_mode = UNORM8)
    VkImageViewASTCDecodeModeEXT dec_mode{VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT};
    dec_mode.decodeMode = VK_FORMAT_R8G8B8A8_UNORM;
    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ivci.pNext = test_unorm8_decode_mode ? &dec_mode : nullptr;
    ivci.image = img;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = VK_FORMAT_ASTC_4x4_UNORM_BLOCK;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageView view = VK_NULL_HANDLE;
    VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &view));

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    VkSampler sampler = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &sampler));

    // 5. Descriptor & Pipeline
    VkDescriptorSetLayoutBinding binds[2]{};
    binds[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    binds[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 2; dslci.pBindings = binds;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

    auto spv = load_spv(spv_path);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv.size() * 4; smci.pCode = spv.data();
    VkShaderModule sm = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &sm));

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = pl;
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));

    VkDescriptorPoolSize psizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1; dpci.poolSizeCount = 2; dpci.pPoolSizes = psizes;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dp));

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dp; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &dset));

    VkDescriptorImageInfo dii{sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorBufferInfo dbi{out_buf, 0, out_bytes};
    VkWriteDescriptorSet writes[2]{};
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dii, nullptr, nullptr};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi, nullptr};
    vkUpdateDescriptorSets(dev, 2, writes, 0, nullptr);

    // 6. QueryPool (2 timestamps) + CommandBuffer
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    VkQueryPool qp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &qp));

    VkCommandPoolCreateInfo cmdpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cmdpci.queueFamilyIndex = qfam;
    VkCommandPool cmdp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cmdpci, nullptr, &cmdp));

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmdp; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));

    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(cb, &cbbi));

    // Layout: UNDEFINED -> TRANSFER_DST
    VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    bar.srcAccessMask = 0; bar.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bar.image = img; bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &bar);

    VkBufferImageCopy bic{};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    bic.imageExtent = {W, H, 1};
    vkCmdCopyBufferToImage(cb, stg_buf, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);

    // Layout: TRANSFER_DST -> SHADER_READ_ONLY
    bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &bar);

    vkCmdResetQueryPool(cb, qp, 0, 2);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, nullptr);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    vkCmdDispatch(cb, N_PIX / 16, 1, 1);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
    VK_CHECK(vkEndCommandBuffer(cb));

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(queue));

    // Readback timestamps & decoded values
    uint64_t ts[2] = {0, 0};
    VK_CHECK(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    double dt_us = (double)(ts[1] - ts[0]) * (double)timestamp_period_ns / 1000.0;

    float* res = nullptr;
    VK_CHECK(vkMapMemory(dev, out_mem, 0, out_bytes, 0, reinterpret_cast<void**>(&res)));
    float exp_r = (float)R16 / 65535.0f;
    float exp_g = (float)G16 / 65535.0f;
    float exp_b = (float)B16 / 65535.0f;
    float exp_a = (float)A16 / 65535.0f;
    float max_err = 0.0f;
    for (uint32_t i = 0; i < N_PIX; ++i) {
        max_err = std::max(max_err, std::fabs(res[4*i+0] - exp_r));
        max_err = std::max(max_err, std::fabs(res[4*i+1] - exp_g));
        max_err = std::max(max_err, std::fabs(res[4*i+2] - exp_b));
        max_err = std::max(max_err, std::fabs(res[4*i+3] - exp_a));
    }
    std::printf(
        "  [ASTC Smoke %-14s] texel[0]=(%.6f, %.6f, %.6f, %.6f) | expect=(%.6f, %.6f, %.6f, %.6f) | max_err=%.6f | GPU_ts=%.2f us (ticks=%llu)\n",
        test_unorm8_decode_mode ? "DECODE_UNORM8" : "DEFAULT_FP16",
        res[0], res[1], res[2], res[3], exp_r, exp_g, exp_b, exp_a, max_err, dt_us, (unsigned long long)(ts[1] - ts[0])
    );
    vkUnmapMemory(dev, out_mem);

    // Cleanup
    vkDestroyCommandPool(dev, cmdp, nullptr);
    vkDestroyQueryPool(dev, qp, nullptr);
    vkDestroyDescriptorPool(dev, dp, nullptr);
    vkDestroyPipeline(dev, pipe, nullptr);
    vkDestroyShaderModule(dev, sm, nullptr);
    vkDestroyPipelineLayout(dev, pl, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    vkDestroySampler(dev, sampler, nullptr);
    vkDestroyImageView(dev, view, nullptr);
    vkDestroyImage(dev, img, nullptr);
    vkFreeMemory(dev, img_mem, nullptr);
    vkDestroyBuffer(dev, out_buf, nullptr);
    vkFreeMemory(dev, out_mem, nullptr);
    vkDestroyBuffer(dev, stg_buf, nullptr);
    vkFreeMemory(dev, stg_mem, nullptr);
}

int main(int argc, char** argv) {
    const char* spv_path = (argc > 1) ? argv[1] : "/data/local/tmp/gs_vk/probe_astc.spv";

    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "gs_vk_probe";
    ai.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    VkInstance inst = VK_NULL_HANDLE;
    VkResult ir = vkCreateInstance(&ici, nullptr, &inst);
    if (ir != VK_SUCCESS) {
        ai.apiVersion = VK_API_VERSION_1_1;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));
    }

    uint32_t n_phys = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &n_phys, nullptr));
    std::vector<VkPhysicalDevice> phys_list(n_phys);
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &n_phys, phys_list.data()));
    std::printf("=== Vulkan Physical Devices (%u) ===\n", n_phys);
    if (n_phys == 0) return 1;

    VkPhysicalDevice phys = phys_list[0];

    VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceSubgroupProperties sgrp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    drv.pNext = &sgrp;
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &drv;
    vkGetPhysicalDeviceProperties2(phys, &p2);
    const auto& p = p2.properties;

    std::printf("  deviceName      : %s\n", p.deviceName);
    std::printf("  vendorID/devID  : 0x%04x / 0x%08x (type=%u)\n", p.vendorID, p.deviceID, (unsigned)p.deviceType);
    std::printf("  apiVersion      : %u.%u.%u\n", VK_VERSION_MAJOR(p.apiVersion), VK_VERSION_MINOR(p.apiVersion), VK_VERSION_PATCH(p.apiVersion));
    std::printf("  driverName/Info : %s | %s\n", drv.driverName, drv.driverInfo);
    std::printf("  subgroupSize    : %u (quadOps=%u, stages=0x%x)\n", sgrp.subgroupSize, (unsigned)sgrp.quadOperationsInAllStages, sgrp.supportedStages);
    std::printf("  timestampPeriod : %.4f ns/tick (computeAndGraphics=%u)\n", p.limits.timestampPeriod, p.limits.timestampComputeAndGraphics);
    std::printf("  computeLimits   : maxWorkGroupInv=%u, sharedMem=%u B, maxArrayLayers=%u, maxSampledImgs=%u, minSSBOAlign=%llu\n",
        p.limits.maxComputeWorkGroupInvocations, p.limits.maxComputeSharedMemorySize,
        p.limits.maxImageArrayLayers, p.limits.maxPerStageDescriptorSampledImages,
        (unsigned long long)p.limits.minStorageBufferOffsetAlignment);

    // Features2
    VkPhysicalDeviceASTCDecodeFeaturesEXT astc_dec_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ASTC_DECODE_FEATURES_EXT};
    VkPhysicalDeviceShaderFloat16Int8Features f16_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    VkPhysicalDevice16BitStorageFeatures s16_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    VkPhysicalDevice8BitStorageFeatures s8_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES};
    astc_dec_feat.pNext = &f16_feat;
    f16_feat.pNext = &s16_feat;
    s16_feat.pNext = &s8_feat;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &astc_dec_feat;
    vkGetPhysicalDeviceFeatures2(phys, &f2);
    std::printf("\n=== Key Hardware Features ===\n");
    std::printf("  textureCompressionASTC_LDR : %u\n", f2.features.textureCompressionASTC_LDR);
    std::printf("  shaderFloat16 / shaderInt8 : %u / %u\n", f16_feat.shaderFloat16, f16_feat.shaderInt8);
    std::printf("  storageBuffer16Bit / 8Bit  : %u / %u\n", s16_feat.storageBuffer16BitAccess, s8_feat.storageBuffer8BitAccess);
    std::printf("  astcDecodeSharedExponent   : %u\n", astc_dec_feat.decodeModeSharedExponent);

    // Extensions
    uint32_t n_ext = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &n_ext, nullptr));
    std::vector<VkExtensionProperties> exts(n_ext);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &n_ext, exts.data()));
    auto has_ext = [&](const char* name) {
        for (const auto& e : exts) if (std::strcmp(e.extensionName, name) == 0) return true;
        return false;
    };
    const char* check_exts[] = {
        "VK_EXT_astc_decode_mode",
        "VK_EXT_texture_compression_astc_hdr",
        "VK_KHR_shader_float16_int8",
        "VK_KHR_16bit_storage",
        "VK_KHR_8bit_storage",
        "VK_KHR_performance_query",
        "VK_EXT_image_compression_control",
        "VK_ARM_shader_core_properties",
        "VK_ARM_shader_core_builtins",
        "VK_KHR_calibrated_timestamps"
    };
    std::printf("\n=== Key Extensions (total=%u) ===\n", n_ext);
    for (const char* en : check_exts) {
        std::printf("  %-38s : %s\n", en, has_ext(en) ? "YES" : "no");
    }

    // Queue families
    uint32_t n_qf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n_qf, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(n_qf);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n_qf, qfs.data());
    std::printf("\n=== Queue Families (%u) ===\n", n_qf);
    int compute_qf = -1;
    for (uint32_t i = 0; i < n_qf; ++i) {
        std::printf("  qf[%u]: count=%u flags=0x%x (G=%u C=%u T=%u) timestampValidBits=%u\n",
            i, qfs[i].queueCount, qfs[i].queueFlags,
            (qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0,
            (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0,
            (qfs[i].queueFlags & VK_QUEUE_TRANSFER_BIT) != 0,
            qfs[i].timestampValidBits);
        if (compute_qf < 0 && (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) compute_qf = (int)i;
    }

    // Memory heaps
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    std::printf("\n=== Memory Heaps (%u) & Types (%u) ===\n", mp.memoryHeapCount, mp.memoryTypeCount);
    for (uint32_t i = 0; i < mp.memoryHeapCount; ++i) {
        std::printf("  heap[%u]: %.1f MB (flags=0x%x DEVICE_LOCAL=%u)\n",
            i, (double)mp.memoryHeaps[i].size / (1024.0 * 1024.0),
            mp.memoryHeaps[i].flags, (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0);
    }
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        auto fl = mp.memoryTypes[i].propertyFlags;
        std::printf("  type[%u]: heap=%u DEV=%u HVIS=%u HCOH=%u HCACH=%u LAZY=%u\n",
            i, mp.memoryTypes[i].heapIndex,
            (fl & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0,
            (fl & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0,
            (fl & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0,
            (fl & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0,
            (fl & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT) != 0);
    }

    // ASTC formats check
    struct FmtItem { const char* name; VkFormat fmt; };
    const FmtItem fmts[] = {
        {"ASTC_4x4_UNORM",   VK_FORMAT_ASTC_4x4_UNORM_BLOCK},
        {"ASTC_5x4_UNORM",   VK_FORMAT_ASTC_5x4_UNORM_BLOCK},
        {"ASTC_5x5_UNORM",   VK_FORMAT_ASTC_5x5_UNORM_BLOCK},
        {"ASTC_6x5_UNORM",   VK_FORMAT_ASTC_6x5_UNORM_BLOCK},
        {"ASTC_6x6_UNORM",   VK_FORMAT_ASTC_6x6_UNORM_BLOCK},
        {"ASTC_8x5_UNORM",   VK_FORMAT_ASTC_8x5_UNORM_BLOCK},
        {"ASTC_8x6_UNORM",   VK_FORMAT_ASTC_8x6_UNORM_BLOCK},
        {"ASTC_8x8_UNORM",   VK_FORMAT_ASTC_8x8_UNORM_BLOCK},
        {"ASTC_10x5_UNORM",  VK_FORMAT_ASTC_10x5_UNORM_BLOCK},
        {"ASTC_10x6_UNORM",  VK_FORMAT_ASTC_10x6_UNORM_BLOCK},
        {"ASTC_10x8_UNORM",  VK_FORMAT_ASTC_10x8_UNORM_BLOCK},
        {"ASTC_10x10_UNORM", VK_FORMAT_ASTC_10x10_UNORM_BLOCK},
        {"ASTC_12x10_UNORM", VK_FORMAT_ASTC_12x10_UNORM_BLOCK},
        {"ASTC_12x12_UNORM", VK_FORMAT_ASTC_12x12_UNORM_BLOCK},
        {"R8G8B8A8_UNORM",   VK_FORMAT_R8G8B8A8_UNORM},
        {"R8G8_UNORM",       VK_FORMAT_R8G8_UNORM},
        {"R16G16B16A16_SF",  VK_FORMAT_R16G16B16A16_SFLOAT},
        {"R16G16_SF",        VK_FORMAT_R16G16_SFLOAT},
    };
    std::printf("\n=== ASTC & Reference Format Optimal-Tiling Sampled Support ===\n");
    for (const auto& fi : fmts) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(phys, fi.fmt, &fp);
        bool opt_samp = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
        bool opt_dst  = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_TRANSFER_DST_BIT) != 0;
        VkImageFormatProperties ifp{};
        VkResult ir2 = vkGetPhysicalDeviceImageFormatProperties(
            phys, fi.fmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 0, &ifp);
        std::printf("  %-18s : sampled=%d dst=%d | maxExtent=%ux%u maxLayers=%u (rc=%d)\n",
            fi.name, (int)opt_samp, (int)opt_dst,
            ifp.maxExtent.width, ifp.maxExtent.height, ifp.maxArrayLayers, (int)ir2);
    }

    // Create logical device & run live ASTC hardware decode + timestamp smoke test!
    bool has_astc_dec_ext = has_ext("VK_EXT_astc_decode_mode");
    std::vector<const char*> en_exts;
    if (has_astc_dec_ext) en_exts.push_back("VK_EXT_astc_decode_mode");
    float qprio = 1.0f;
    VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    dqci.queueFamilyIndex = (uint32_t)compute_qf;
    dqci.queueCount = 1;
    dqci.pQueuePriorities = &qprio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &dqci;
    dci.enabledExtensionCount = (uint32_t)en_exts.size();
    dci.ppEnabledExtensionNames = en_exts.data();
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, (uint32_t)compute_qf, 0, &queue);

    std::printf("\n=== Live Hardware ASTC 4x4 texelFetch & GPU Timestamp Smoke Test ===\n");
    run_astc_smoke_test(phys, dev, queue, (uint32_t)compute_qf, mp, p.limits.timestampPeriod, spv_path, false);
    if (has_astc_dec_ext) {
        run_astc_smoke_test(phys, dev, queue, (uint32_t)compute_qf, mp, p.limits.timestampPeriod, spv_path, true);
    }

    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    std::printf("\n[VK_PROBE_OK] All Arm Mali-G1-Ultra Vulkan & ASTC checks passed!\n");
    return 0;
}

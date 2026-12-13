// P0-4 Headless Vulkan Arm Mali-G1-Ultra 3DGS Benchmark & Accuracy Verifier CLI
// Supports:
//   - All 5 frozen layouts (P0 FP16, P1 Hybrid-U8, P2 Col4+GeomU8, P3 Scl4+QU8, P4 FullASTC4)
//   - Same-codeword A/B mode:
//       --mode native          (Native hardware ASTC, default FP16 decode)
//       --mode native_u8       (Native hardware ASTC with VK_EXT_astc_decode_mode = UNORM8)
//       --mode expanded_fp16   (Offline GPU-expanded RGBA16F ordinary textures from exact same ASTC codewords!)
//       --mode expanded_u8     (Offline GPU-expanded RGBA8 ordinary textures from exact same ASTC codewords under UNORM8!)
//   - Strict 64-sentinel per-splat decode verification (corners, last splat, 10x10/12x12 edge blocks, conic, deg-3 SH RGB!)
//   - Exact Vulkan memory audit via vkGetBufferMemoryRequirements / vkGetImageMemoryRequirements
//   - 4 GPU timestamp microbenchmarks (seq_all, seq_defsh, vis_gather, no_sh) with warmup + P50/P95/min ms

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
#include <numeric>
#include <functional>
#include <chrono>
#include "gs_format.h"

#define VK_CHECK(call) do { \
    VkResult _r = (call); \
    if (_r != VK_SUCCESS) { \
        std::fprintf(stderr, "[VK_ERR] %s failed with VkResult=%d at line %d\n", #call, (int)_r, __LINE__); \
        std::exit(1); \
    } \
} while (0)

struct GpuBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize logical_bytes = 0;
    VkDeviceSize alloc_bytes = 0;
    VkDeviceSize alignment = 0;
};

struct GpuTex {
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkDeviceSize logical_bytes = 0;
    VkDeviceSize alloc_bytes = 0;
    VkDeviceSize alignment = 0;
    uint32_t w = 0, h = 0, layers = 0;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
};

struct UniformsUBO {
    uint32_t dims[4];
    uint32_t img_wh[4];
    float cam_intr[4];
    float R_row0[4];
    float R_row1[4];
    float R_row2[4];
    float cam_center[4];
    float dc_lo[4];
    float dc_hi[4];
    float sc_lo[4];
    float sc_hi[4];
    float q_lo[4];
    float q_hi[4];
    float sh_lo[15][4];
    float sh_hi[15][4];
};

struct GoldenOutGPU {
    uint32_t idx_vis_pad[4];
    float pos_opa[4];
    float scale_pad[4];
    float rot[4];
    float rgb_pad[4];
    float m2d_conic[4];
    float conic_z_pad[4];
};

static std::vector<uint32_t> load_spv(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::fprintf(stderr, "[ERR] Cannot open SPIR-V: %s\n", path.c_str()); std::exit(1); }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint32_t> buf(sz / 4);
    f.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    }
    // Fallback: drop HOST_COHERENT if needed
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & (req & ~VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) == (req & ~VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) return i;
    }
    std::fprintf(stderr, "[ERR] No matching memory type bits=0x%x req=0x%x\n", bits, req);
    std::exit(1);
}

static GpuBuf create_buf(VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp, VkDeviceSize sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags mem_flags, const void* init_data = nullptr) {
    GpuBuf gb{};
    gb.logical_bytes = sz;
    VkDeviceSize create_sz = std::max<VkDeviceSize>(sz, 64);
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = create_sz;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &gb.buf));
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, gb.buf, &mr);
    gb.alloc_bytes = mr.size;
    gb.alignment = mr.alignment;
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = find_mem_type(mp, mr.memoryTypeBits, mem_flags);
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &gb.mem));
    VK_CHECK(vkBindBufferMemory(dev, gb.buf, gb.mem, 0));
    if (init_data && sz > 0) {
        void* p = nullptr;
        VK_CHECK(vkMapMemory(dev, gb.mem, 0, sz, 0, &p));
        std::memcpy(p, init_data, (size_t)sz);
        vkUnmapMemory(dev, gb.mem);
    }
    return gb;
}

static void destroy_buf(VkDevice dev, GpuBuf& gb) {
    if (gb.buf) vkDestroyBuffer(dev, gb.buf, nullptr);
    if (gb.mem) vkFreeMemory(dev, gb.mem, nullptr);
    gb = {};
}

static void destroy_tex(VkDevice dev, GpuTex& gt) {
    if (gt.view) vkDestroyImageView(dev, gt.view, nullptr);
    if (gt.img) vkDestroyImage(dev, gt.img, nullptr);
    if (gt.mem) vkFreeMemory(dev, gt.mem, nullptr);
    gt = {};
}

static void run_oneshot_cmd(VkDevice dev, VkQueue queue, VkCommandPool cmdp, const std::function<void(VkCommandBuffer)>& fn) {
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmdp; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cb, &cbbi));
    fn(cb);
    VK_CHECK(vkEndCommandBuffer(cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(queue));
    vkFreeCommandBuffers(dev, cmdp, 1, &cb);
}

static GpuTex create_dummy_tex(VkDevice dev, VkQueue queue, VkCommandPool cmdp, const VkPhysicalDeviceMemoryProperties& mp) {
    GpuTex gt{};
    gt.w = 1; gt.h = 1; gt.layers = 1; gt.fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D; ici.format = gt.fmt; ici.extent = {1, 1, 1};
    ici.mipLevels = 1; ici.arrayLayers = 1; ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VK_CHECK(vkCreateImage(dev, &ici, nullptr, &gt.img));
    VkMemoryRequirements mr{};
    vkGetImageMemoryRequirements(dev, gt.img, &mr);
    gt.alloc_bytes = 0; // dummy excluded from asset memory
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = find_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &gt.mem));
    VK_CHECK(vkBindImageMemory(dev, gt.img, gt.mem, 0));
    run_oneshot_cmd(dev, queue, cmdp, [&](VkCommandBuffer cb) {
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = gt.img; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    });
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = gt.img; ivci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY; ivci.format = gt.fmt;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &gt.view));
    return gt;
}

static GpuTex upload_astc_array(
    VkDevice dev, VkQueue queue, VkCommandPool cmdp, const VkPhysicalDeviceMemoryProperties& mp,
    VkFormat fmt, uint32_t S, uint32_t layers, uint32_t layer_bytes, const uint8_t* raw_data, bool decode_unorm8
) {
    GpuTex gt{};
    gt.w = S; gt.h = S; gt.layers = layers; gt.fmt = fmt;
    gt.logical_bytes = (VkDeviceSize)layers * (VkDeviceSize)layer_bytes;

    GpuBuf stg = create_buf(dev, mp, gt.logical_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, raw_data);

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D; ici.format = fmt; ici.extent = {S, S, 1};
    ici.mipLevels = 1; ici.arrayLayers = layers; ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    VK_CHECK(vkCreateImage(dev, &ici, nullptr, &gt.img));
    VkMemoryRequirements mr{};
    vkGetImageMemoryRequirements(dev, gt.img, &mr);
    gt.alloc_bytes = mr.size;
    gt.alignment = mr.alignment;

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = find_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &gt.mem));
    VK_CHECK(vkBindImageMemory(dev, gt.img, gt.mem, 0));

    run_oneshot_cmd(dev, queue, cmdp, [&](VkCommandBuffer cb) {
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = gt.img; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);

        std::vector<VkBufferImageCopy> copies(layers);
        for (uint32_t l = 0; l < layers; ++l) {
            copies[l] = {};
            copies[l].bufferOffset = (VkDeviceSize)l * (VkDeviceSize)layer_bytes;
            copies[l].bufferRowLength = 0;
            copies[l].bufferImageHeight = 0;
            copies[l].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, l, 1};
            copies[l].imageExtent = {S, S, 1};
        }
        vkCmdCopyBufferToImage(cb, stg.buf, gt.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, layers, copies.data());

        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    });
    destroy_buf(dev, stg);

    VkImageViewASTCDecodeModeEXT dm{};
    dm.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT;
    dm.decodeMode = VK_FORMAT_R8G8B8A8_UNORM;
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.pNext = decode_unorm8 ? &dm : nullptr;
    ivci.image = gt.img; ivci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY; ivci.format = fmt;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
    VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &gt.view));
    return gt;
}

// Offline exact same-codeword GPU expansion: samples native ASTC mip 0 -> writes matched-precision ordinary texture!
static GpuTex expand_astc_on_gpu(
    VkDevice dev, VkQueue queue, VkCommandPool cmdp, const VkPhysicalDeviceMemoryProperties& mp,
    VkSampler sampler, const GpuTex& src_astc, VkFormat dst_fmt, const std::string& exp_spv_path, bool pack_ra_to_rg
) {
    GpuTex dst{};
    dst.w = src_astc.w; dst.h = src_astc.h; dst.layers = src_astc.layers; dst.fmt = dst_fmt;
    uint32_t bpp = (dst_fmt == VK_FORMAT_R16G16B16A16_SFLOAT) ? 8u :
                   (dst_fmt == VK_FORMAT_R16G16_SFLOAT || dst_fmt == VK_FORMAT_R8G8B8A8_UNORM) ? 4u : 2u;
    dst.logical_bytes = (VkDeviceSize)dst.w * dst.h * dst.layers * bpp;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D; ici.format = dst_fmt; ici.extent = {dst.w, dst.h, 1};
    ici.mipLevels = 1; ici.arrayLayers = dst.layers; ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    VK_CHECK(vkCreateImage(dev, &ici, nullptr, &dst.img));
    VkMemoryRequirements mr{};
    vkGetImageMemoryRequirements(dev, dst.img, &mr);
    dst.alloc_bytes = mr.size;
    dst.alignment = mr.alignment;

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = find_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &dst.mem));
    VK_CHECK(vkBindImageMemory(dev, dst.img, dst.mem, 0));

    // Storage view (identity swizzle) for writing
    VkImageViewCreateInfo wvci{};
    wvci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    wvci.image = dst.img; wvci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY; wvci.format = dst_fmt;
    wvci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, dst.layers};
    VkImageView storage_view = VK_NULL_HANDLE;
    VK_CHECK(vkCreateImageView(dev, &wvci, nullptr, &storage_view));

    // Sampled view (if compact RG, swizzle {R, ZERO, ZERO, G} so shader reads .r & .a identically!)
    VkImageViewCreateInfo svci = wvci;
    if (pack_ra_to_rg) {
        svci.components = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_G};
    }
    VK_CHECK(vkCreateImageView(dev, &svci, nullptr, &dst.view));

    // One-shot expand compute dispatch
    VkDescriptorSetLayoutBinding binds[2]{};
    binds[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    binds[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 2; dslci.pBindings = binds;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

    auto spv = load_spv(exp_spv_path);
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv.size() * 4; smci.pCode = spv.data();
    VkShaderModule sm = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &sm));

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpci.stage.module = sm; cpci.stage.pName = "main";
    cpci.layout = pl;
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));

    VkDescriptorPoolSize psz[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1; dpci.poolSizeCount = 2; dpci.pPoolSizes = psz;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dp));

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = dp; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &dset));

    VkDescriptorImageInfo di_src{sampler, src_astc.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo di_dst{VK_NULL_HANDLE, storage_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet ws[2]{};
    ws[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &di_src, nullptr, nullptr};
    ws[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &di_dst, nullptr, nullptr};
    vkUpdateDescriptorSets(dev, 2, ws, 0, nullptr);

    uint32_t pc[4] = {dst.w, dst.h, dst.layers, pack_ra_to_rg ? 1u : 0u};
    run_oneshot_cmd(dev, queue, cmdp, [&](VkCommandBuffer cb) {
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = dst.img; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, dst.layers};
        b.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, nullptr);
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
        vkCmdDispatch(cb, (dst.w + 15) / 16, (dst.h + 15) / 16, dst.layers);

        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL; b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    });

    vkDestroyDescriptorPool(dev, dp, nullptr);
    vkDestroyPipeline(dev, pipe, nullptr);
    vkDestroyShaderModule(dev, sm, nullptr);
    vkDestroyPipelineLayout(dev, pl, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    vkDestroyImageView(dev, storage_view, nullptr);
    return dst;
}

struct BenchStats {
    double min_ms, p50_ms, mean_ms, p95_ms;
};

static BenchStats calc_stats(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    double mean = std::accumulate(v.begin(), v.end(), 0.0) / (double)v.size();
    size_t i50 = v.size() / 2;
    size_t i95 = std::min(v.size() - 1, (size_t)std::ceil(v.size() * 0.95) - 1);
    return {v.front(), v[i50], mean, v[i95]};
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <pack.gspk> <spv_dir> [--mode native|native_u8|expanded_fp16|expanded_u8] [--preheat-ms 1200] [--batch 8] [--warmup 16] [--iters 48] [--json out.json]\n", argv[0]);
        return 1;
    }
    std::string pack_path = argv[1];
    std::string spv_dir   = argv[2];
    std::string mode      = "native";
    int n_warmup = 16, n_iters = 48, batch_sz = 8, preheat_ms = 1200;
    std::string json_out;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--warmup" && i + 1 < argc) n_warmup = std::atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) n_iters = std::atoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) batch_sz = std::max(1, std::atoi(argv[++i]));
        else if (a == "--preheat-ms" && i + 1 < argc) preheat_ms = std::max(0, std::atoi(argv[++i]));
        else if (a == "--json" && i + 1 < argc) json_out = argv[++i];
    }

    // 1. Load .gspk file
    std::ifstream f(pack_path, std::ios::binary | std::ios::ate);
    if (!f) { std::fprintf(stderr, "[ERR] Cannot open pack: %s\n", pack_path.c_str()); return 1; }
    size_t fsz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint8_t> blob(fsz);
    f.read(reinterpret_cast<char*>(blob.data()), fsz);
    GSHeader hdr{};
    std::memcpy(&hdr, blob.data(), sizeof(GSHeader));
    if (std::memcmp(hdr.magic, "GSVKPK01", 8) != 0) {
        std::fprintf(stderr, "[ERR] Invalid .gspk magic!\n");
        return 1;
    }

    bool use_unorm8 = (mode == "native_u8" || mode == "expanded_u8");
    bool do_expand  = (mode == "expanded_fp16" || mode == "expanded_u8");

    // 2. Vulkan Init
    VkApplicationInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    ai.pApplicationName = "gs_vk_bench";
    ai.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &ai;
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t n_phys = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &n_phys, nullptr));
    std::vector<VkPhysicalDevice> phys_list(n_phys);
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &n_phys, phys_list.data()));
    VkPhysicalDevice phys = phys_list[0];
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(phys, &props);
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);

    uint32_t n_qf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n_qf, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(n_qf);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n_qf, qfs.data());
    uint32_t qfam = 0;
    for (uint32_t i = 0; i < n_qf; ++i) if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }

    std::vector<const char*> exts;
    if (use_unorm8) exts.push_back("VK_EXT_astc_decode_mode");
    float qprio = 1.0f;
    VkDeviceQueueCreateInfo dqci{};
    dqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    dqci.queueFamilyIndex = qfam; dqci.queueCount = 1; dqci.pQueuePriorities = &qprio;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &dqci;
    dci.enabledExtensionCount = (uint32_t)exts.size();
    dci.ppEnabledExtensionNames = exts.data();
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qfam, 0, &queue);

    VkCommandPoolCreateInfo cmdpci{};
    cmdpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cmdpci.queueFamilyIndex = qfam;
    cmdpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cmdp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cmdpci, nullptr, &cmdp));

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_NEAREST; sci.minFilter = VK_FILTER_NEAREST;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    VkSampler sampler = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &sampler));

    // 3. Upload SSBOs (DEVICE_LOCAL | HOST_VISIBLE on UMA Mali-G1-Ultra -> zero extra staging needed!)
    VkMemoryPropertyFlags ssbo_mem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    GpuBuf b_ssbo0 = create_buf(dev, mp, hdr.ssbo0_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, ssbo_mem, hdr.ssbo0_bytes ? blob.data() + hdr.ssbo0_off : nullptr);
    GpuBuf b_ssbo1 = create_buf(dev, mp, hdr.ssbo1_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, ssbo_mem, hdr.ssbo1_bytes ? blob.data() + hdr.ssbo1_off : nullptr);
    GpuBuf b_ssbo2 = create_buf(dev, mp, hdr.ssbo2_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, ssbo_mem, hdr.ssbo2_bytes ? blob.data() + hdr.ssbo2_off : nullptr);
    GpuBuf b_vis   = create_buf(dev, mp, hdr.vis_bytes,   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, ssbo_mem, hdr.vis_bytes   ? blob.data() + hdr.vis_off   : nullptr);

    // Observable 48B/splat output buffer + golden buffers
    VkDeviceSize out_bytes = (VkDeviceSize)hdr.N * 48ull;
    GpuBuf b_out = create_buf(dev, mp, out_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    std::vector<GoldenSplat> g_refs(hdr.n_golden);
    std::memcpy(g_refs.data(), blob.data() + hdr.gold_off, hdr.n_golden * sizeof(GoldenSplat));
    std::vector<uint32_t> g_idxs(hdr.n_golden);
    for (uint32_t i = 0; i < hdr.n_golden; ++i) g_idxs[i] = g_refs[i].idx;
    GpuBuf b_gidx = create_buf(dev, mp, g_idxs.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, ssbo_mem, g_idxs.data());
    GpuBuf b_gout = create_buf(dev, mp, hdr.n_golden * sizeof(GoldenOutGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, ssbo_mem);

    // 4. Upload ASTC Texture Arrays (+ optional exact same-codeword GPU expansion, freeing ASTC immediately after!)
    GpuTex t_core{}, t_sh1{}, t_sh2{}, t_sh3{};
    if (hdr.n_core_layers > 0) {
        t_core = upload_astc_array(dev, queue, cmdp, mp, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, hdr.S, hdr.n_core_layers, hdr.core_layer_bytes, blob.data() + hdr.core_off, use_unorm8);
    } else {
        t_core = create_dummy_tex(dev, queue, cmdp, mp);
    }
    if (hdr.sh1_bytes > 0) {
        t_sh1 = upload_astc_array(dev, queue, cmdp, mp, VK_FORMAT_ASTC_8x8_UNORM_BLOCK,   hdr.S, hdr.n_sh1_layers, hdr.sh1_layer_bytes, blob.data() + hdr.sh1_off, use_unorm8);
        t_sh2 = upload_astc_array(dev, queue, cmdp, mp, VK_FORMAT_ASTC_10x10_UNORM_BLOCK, hdr.S, hdr.n_sh2_layers, hdr.sh2_layer_bytes, blob.data() + hdr.sh2_off, use_unorm8);
        t_sh3 = upload_astc_array(dev, queue, cmdp, mp, VK_FORMAT_ASTC_12x12_UNORM_BLOCK, hdr.S, hdr.n_sh3_layers, hdr.sh3_layer_bytes, blob.data() + hdr.sh3_off, use_unorm8);
    } else {
        t_sh1 = create_dummy_tex(dev, queue, cmdp, mp);
        t_sh2 = create_dummy_tex(dev, queue, cmdp, mp);
        t_sh3 = create_dummy_tex(dev, queue, cmdp, mp);
    }

    if (do_expand) {
        VkFormat dst_rgba = use_unorm8 ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_R16G16B16A16_SFLOAT;
        VkFormat dst_rg   = use_unorm8 ? VK_FORMAT_R8G8_UNORM     : VK_FORMAT_R16G16_SFLOAT;
        std::string spv_rgba = spv_dir + (use_unorm8 ? "/expand_rgba8.spv" : "/expand_rgba16f.spv");
        std::string spv_rg   = spv_dir + (use_unorm8 ? "/expand_rg8.spv"   : "/expand_rg16f.spv");

        // For pure 2-channel DP core arrays (Layout 2 & 4), expand to compact RG16F/RG8 so we NEVER bloat expanded A/B!
        // For Layout 3 (layer 0 = RGB dc, layers 1,2 = DP), keep RGBA16F/RGBA8 (exact 3-layer array) — note both in log!
        if (hdr.n_core_layers > 0) {
            bool all_dp = (hdr.layout_id == 2 || hdr.layout_id == 4);
            GpuTex e_core = expand_astc_on_gpu(dev, queue, cmdp, mp, sampler, t_core, all_dp ? dst_rg : dst_rgba, all_dp ? spv_rg : spv_rgba, all_dp);
            destroy_tex(dev, t_core);
            t_core = e_core;
        }
        if (hdr.sh1_bytes > 0) {
            GpuTex e1 = expand_astc_on_gpu(dev, queue, cmdp, mp, sampler, t_sh1, dst_rgba, spv_rgba, false);
            destroy_tex(dev, t_sh1); t_sh1 = e1;
            GpuTex e2 = expand_astc_on_gpu(dev, queue, cmdp, mp, sampler, t_sh2, dst_rgba, spv_rgba, false);
            destroy_tex(dev, t_sh2); t_sh2 = e2;
            GpuTex e3 = expand_astc_on_gpu(dev, queue, cmdp, mp, sampler, t_sh3, dst_rgba, spv_rgba, false);
            destroy_tex(dev, t_sh3); t_sh3 = e3;
        }
    }

    // Release host file blob before benchmarking
    blob.clear(); blob.shrink_to_fit();

    // Compute exact memory accounting (Asset Logical Payload vs Vulkan Device Allocation vs Peak with 48B output)
    VkDeviceSize ssbo_log = b_ssbo0.logical_bytes + b_ssbo1.logical_bytes + b_ssbo2.logical_bytes;
    VkDeviceSize ssbo_alc = (hdr.ssbo0_bytes ? b_ssbo0.alloc_bytes : 0) + (hdr.ssbo1_bytes ? b_ssbo1.alloc_bytes : 0) + (hdr.ssbo2_bytes ? b_ssbo2.alloc_bytes : 0);
    VkDeviceSize tex_log  = t_core.logical_bytes + t_sh1.logical_bytes + t_sh2.logical_bytes + t_sh3.logical_bytes;
    VkDeviceSize tex_alc  = t_core.alloc_bytes   + t_sh1.alloc_bytes   + t_sh2.alloc_bytes   + t_sh3.alloc_bytes;
    VkDeviceSize asset_log = ssbo_log + tex_log;
    VkDeviceSize asset_alc = ssbo_alc + tex_alc;
    VkDeviceSize peak_alc  = asset_alc + b_out.alloc_bytes + b_vis.alloc_bytes;

    // 5. Uniform Buffer (cam 0)
    UniformsUBO ubo{};
    const CamInfo& c0 = hdr.cams[0];
    ubo.dims[0] = hdr.S; ubo.dims[1] = hdr.N; ubo.dims[2] = hdr.N; ubo.dims[3] = 8u;
    ubo.img_wh[0] = hdr.out_w; ubo.img_wh[1] = hdr.out_h; ubo.img_wh[2] = hdr.n_golden; ubo.img_wh[3] = 0u;
    ubo.cam_intr[0] = c0.fx; ubo.cam_intr[1] = c0.fy; ubo.cam_intr[2] = c0.cx; ubo.cam_intr[3] = c0.cy;
    ubo.R_row0[0] = c0.R_w2c[0]; ubo.R_row0[1] = c0.R_w2c[1]; ubo.R_row0[2] = c0.R_w2c[2]; ubo.R_row0[3] = c0.t_w2c[0];
    ubo.R_row1[0] = c0.R_w2c[3]; ubo.R_row1[1] = c0.R_w2c[4]; ubo.R_row1[2] = c0.R_w2c[5]; ubo.R_row1[3] = c0.t_w2c[1];
    ubo.R_row2[0] = c0.R_w2c[6]; ubo.R_row2[1] = c0.R_w2c[7]; ubo.R_row2[2] = c0.R_w2c[8]; ubo.R_row2[3] = c0.t_w2c[2];
    ubo.cam_center[0] = c0.cam_center[0]; ubo.cam_center[1] = c0.cam_center[1]; ubo.cam_center[2] = c0.cam_center[2];
    for (int k = 0; k < 3; ++k) {
        ubo.dc_lo[k] = hdr.dc_lo[k]; ubo.dc_hi[k] = hdr.dc_hi[k];
        ubo.sc_lo[k] = hdr.sc_lo[k]; ubo.sc_hi[k] = hdr.sc_hi[k];
        ubo.q_lo[k]  = hdr.q_lo[k];  ubo.q_hi[k]  = hdr.q_hi[k];
    }
    ubo.dc_lo[3] = hdr.op_lo; ubo.dc_hi[3] = hdr.op_hi;
    for (int b = 0; b < 15; ++b) {
        for (int k = 0; k < 3; ++k) {
            ubo.sh_lo[b][k] = hdr.sh_lo[b][k];
            ubo.sh_hi[b][k] = hdr.sh_hi[b][k];
        }
    }
    GpuBuf b_ubo = create_buf(dev, mp, sizeof(UniformsUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, ssbo_mem, &ubo);

    // 6. Pipeline & Descriptors
    VkDescriptorSetLayoutBinding binds[12]{};
    binds[0]  = {0,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    for (uint32_t i = 1; i <= 7; ++i)
        binds[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,       1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    for (uint32_t i = 8; i <= 11; ++i)
        binds[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 12; dslci.pBindings = binds;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

    std::string prep_spv_path = spv_dir + "/gs_preprocess_L" + std::to_string(hdr.layout_id) + ".spv";
    auto spv = load_spv(prep_spv_path);
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv.size() * 4; smci.pCode = spv.data();
    VkShaderModule sm = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &sm));

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpci.stage.module = sm; cpci.stage.pName = "main";
    cpci.layout = pl;
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));

    VkDescriptorPoolSize psz[3] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 7},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4}
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1; dpci.poolSizeCount = 3; dpci.pPoolSizes = psz;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dp));

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = dp; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &dset));

    VkDescriptorBufferInfo dbis[8] = {
        {b_ubo.buf,   0, VK_WHOLE_SIZE},
        {b_ssbo0.buf, 0, VK_WHOLE_SIZE},
        {b_ssbo1.buf, 0, VK_WHOLE_SIZE},
        {b_ssbo2.buf, 0, VK_WHOLE_SIZE},
        {b_vis.buf,   0, VK_WHOLE_SIZE},
        {b_out.buf,   0, VK_WHOLE_SIZE},
        {b_gidx.buf,  0, VK_WHOLE_SIZE},
        {b_gout.buf,  0, VK_WHOLE_SIZE},
    };
    VkDescriptorImageInfo diis[4] = {
        {sampler, t_core.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler, t_sh1.view,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler, t_sh2.view,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler, t_sh3.view,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
    };
    VkWriteDescriptorSet ws[12]{};
    ws[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &dbis[0], nullptr};
    for (uint32_t i = 1; i <= 7; ++i)
        ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[i], nullptr};
    for (uint32_t i = 8; i <= 11; ++i)
        ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, i, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diis[i - 8], nullptr, nullptr};
    vkUpdateDescriptorSets(dev, 12, ws, 0, nullptr);

    auto update_ubo_flags = [&](uint32_t count, uint32_t flags) {
        ubo.dims[2] = count;
        ubo.dims[3] = flags;
        void* p = nullptr;
        VK_CHECK(vkMapMemory(dev, b_ubo.mem, 0, sizeof(UniformsUBO), 0, &p));
        std::memcpy(p, &ubo, sizeof(UniformsUBO));
        vkUnmapMemory(dev, b_ubo.mem);
    };

    // =========================================================================
    // 7. Strict 64-Sentinel Golden Decode Accuracy Verification!
    // =========================================================================
    update_ubo_flags(hdr.n_golden, 4u | 8u); // is_golden=1, eval_sh=1
    run_oneshot_cmd(dev, queue, cmdp, [&](VkCommandBuffer cb) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, nullptr);
        vkCmdDispatch(cb, (hdr.n_golden + 127) / 128, 1, 1);
    });

    GoldenOutGPU* gout = nullptr;
    VK_CHECK(vkMapMemory(dev, b_gout.mem, 0, hdr.n_golden * sizeof(GoldenOutGPU), 0, reinterpret_cast<void**>(&gout)));
    float max_pos = 0, max_scl = 0, max_rot = 0, max_opa = 0, max_rgb = 0, max_m2d = 0, max_con = 0;
    double mean_rgb = 0.0;
    uint32_t vis_match = 0;
    for (uint32_t i = 0; i < hdr.n_golden; ++i) {
        const auto& ref = g_refs[i];
        const auto& got = gout[i];
        if (got.idx_vis_pad[1] == ref.visible) ++vis_match;
        for (int k = 0; k < 3; ++k) {
            max_pos = std::max(max_pos, std::fabs(got.pos_opa[k] - ref.pos[k]));
            max_scl = std::max(max_scl, std::fabs(got.scale_pad[k] - ref.scale[k]));
            float de = std::fabs(got.rgb_pad[k] - ref.sh_rgb[k]);
            max_rgb = std::max(max_rgb, de);
            mean_rgb += de;
        }
        // rot sign-invariant check
        float dp_pos = 0, dp_neg = 0;
        for (int k = 0; k < 4; ++k) {
            dp_pos = std::max(dp_pos, std::fabs(got.rot[k] - ref.rot[k]));
            dp_neg = std::max(dp_neg, std::fabs(got.rot[k] + ref.rot[k]));
        }
        max_rot = std::max(max_rot, std::min(dp_pos, dp_neg));
        max_opa = std::max(max_opa, std::fabs(got.pos_opa[3] - ref.opa));
        if (ref.visible && got.idx_vis_pad[1]) {
            max_m2d = std::max(max_m2d, std::fabs(got.m2d_conic[0] - ref.mean2d[0]));
            max_m2d = std::max(max_m2d, std::fabs(got.m2d_conic[1] - ref.mean2d[1]));
            max_con = std::max(max_con, std::fabs(got.m2d_conic[2] - ref.conic[0]));
            max_con = std::max(max_con, std::fabs(got.m2d_conic[3] - ref.conic[1]));
            max_con = std::max(max_con, std::fabs(got.conic_z_pad[0] - ref.conic[2]));
        }
    }
    mean_rgb /= (double)(hdr.n_golden * 3);
    vkUnmapMemory(dev, b_gout.mem);

    // =========================================================================
    // 8. DVFS-Locked Batched GPU Timestamp Microbenchmarks (4 access patterns)
    // =========================================================================
    // Back-to-back dispatches inside each command buffer eliminate host idle bubbles,
    // locking MediaTek GED DVFS cleanly to steady boost OPP just like sustained rendering.
    uint32_t max_q = (uint32_t)(batch_sz + 1);
    VkQueryPoolCreateInfo qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = max_q;
    VkQueryPool qp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &qp));

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmdp; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));

    auto run_batch = [&](uint32_t groups, int bcnt, std::vector<double>* out_ms) {
        VK_CHECK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(cb, &cbbi));
        if (out_ms) vkCmdResetQueryPool(cb, qp, 0, (uint32_t)(bcnt + 1));
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, nullptr);
        if (out_ms) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        for (int j = 0; j < bcnt; ++j) {
            vkCmdDispatch(cb, groups, 1, 1);
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            if (out_ms) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, (uint32_t)(j + 1));
        }
        VK_CHECK(vkEndCommandBuffer(cb));

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));

        if (out_ms) {
            std::vector<uint64_t> ts(bcnt + 1, 0);
            VK_CHECK(vkGetQueryPoolResults(dev, qp, 0, (uint32_t)(bcnt + 1), ts.size() * sizeof(uint64_t), ts.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            for (int j = 0; j < bcnt; ++j) {
                double ms = (double)(ts[j + 1] - ts[j]) * (double)props.limits.timestampPeriod * 1e-6;
                out_ms->push_back(ms);
            }
        }
    };

    // Sustained GPU DVFS preheat (no host idle gaps!)
    if (preheat_ms > 0) {
        update_ubo_flags(hdr.N, 8u);
        uint32_t pg = (hdr.N + 127) / 128;
        auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() < preheat_ms) {
            run_batch(pg, batch_sz, nullptr);
        }
    }

    auto bench_mode = [&](uint32_t count, uint32_t flags) -> BenchStats {
        update_ubo_flags(count, flags);
        uint32_t groups = (count + 127) / 128;
        int w_done = 0;
        while (w_done < n_warmup) {
            int bc = std::min(batch_sz, n_warmup - w_done);
            run_batch(groups, bc, nullptr);
            w_done += bc;
        }
        std::vector<double> times_ms;
        times_ms.reserve(n_iters);
        int i_done = 0;
        while (i_done < n_iters) {
            int bc = std::min(batch_sz, n_iters - i_done);
            run_batch(groups, bc, &times_ms);
            i_done += bc;
        }
        return calc_stats(times_ms);
    };

    BenchStats st_seq_all   = bench_mode(hdr.N,         8u);          // Sequential all N, full 15-layer SH
    BenchStats st_seq_defsh = bench_mode(hdr.N,         2u | 8u);     // Sequential all N, frustum-cull + deferred SH!
    BenchStats st_vis_gath  = bench_mode(hdr.n_vis_ids, 1u | 8u);     // Real visible-ID gather (depth sorted)
    BenchStats st_no_sh     = bench_mode(hdr.N,         0u);          // Sequential all N, DC+geom only (0 SH fetch)

    // Print crisp summary
    std::printf("================================================================================\n");
    std::printf("[GS_VK_BENCH] %s | mode=%s | GPU=%s\n", layout_name(hdr.layout_id), mode.c_str(), props.deviceName);
    std::printf("  Grid: %ux%u (N=%u, cam0_vis=%u [%.1f%%])\n", hdr.S, hdr.S, hdr.N, hdr.n_vis_ids, 100.0 * hdr.n_vis_ids / hdr.N);
    std::printf("  Memory (MB): logical_asset=%.2f (SSBO=%.2f + Tex=%.2f) | vk_alloc_asset=%.2f (SSBO=%.2f + Tex=%.2f) | peak_with_48B_out=%.2f\n",
        asset_log / 1e6, ssbo_log / 1e6, tex_log / 1e6,
        asset_alc / 1e6, ssbo_alc / 1e6, tex_alc / 1e6, peak_alc / 1e6);
    std::printf("  Golden-64 Verify: vis=%u/%u | max_pos=%.2e max_scl=%.4f max_rot=%.4f max_opa=%.4f | rgb(mean=%.4f, max=%.4f) | m2d=%.4f conic=%.4f\n",
        vis_match, hdr.n_golden, max_pos, max_scl, max_rot, max_opa, mean_rgb, max_rgb, max_m2d, max_con);
    std::printf("  Timing (ms, warmup=%d, iters=%d):\n", n_warmup, n_iters);
    std::printf("    seq_all   (100%% SH) : P50=%6.3f | P95=%6.3f | min=%6.3f | mean=%6.3f\n", st_seq_all.p50_ms,   st_seq_all.p95_ms,   st_seq_all.min_ms,   st_seq_all.mean_ms);
    std::printf("    seq_defsh (Cull+SH) : P50=%6.3f | P95=%6.3f | min=%6.3f | mean=%6.3f\n", st_seq_defsh.p50_ms, st_seq_defsh.p95_ms, st_seq_defsh.min_ms, st_seq_defsh.mean_ms);
    std::printf("    vis_gather(SortedID): P50=%6.3f | P95=%6.3f | min=%6.3f | mean=%6.3f\n", st_vis_gath.p50_ms,  st_vis_gath.p95_ms,  st_vis_gath.min_ms,  st_vis_gath.mean_ms);
    std::printf("    no_sh     (CoreOnly): P50=%6.3f | P95=%6.3f | min=%6.3f | mean=%6.3f\n", st_no_sh.p50_ms,     st_no_sh.p95_ms,     st_no_sh.min_ms,     st_no_sh.mean_ms);

    if (!json_out.empty()) {
        std::ofstream jf(json_out);
        jf << "{\n"
           << "  \"layout_id\": " << hdr.layout_id << ",\n"
           << "  \"layout_name\": \"" << layout_name(hdr.layout_id) << "\",\n"
           << "  \"mode\": \"" << mode << "\",\n"
           << "  \"gpu\": \"" << props.deviceName << "\",\n"
           << "  \"S\": " << hdr.S << ", \"N\": " << hdr.N << ", \"n_vis\": " << hdr.n_vis_ids << ",\n"
           << "  \"mem_mb\": {\"logical_asset\": " << (asset_log / 1e6) << ", \"logical_ssbo\": " << (ssbo_log / 1e6)
           << ", \"logical_tex\": " << (tex_log / 1e6) << ", \"vk_alloc_asset\": " << (asset_alc / 1e6)
           << ", \"vk_alloc_ssbo\": " << (ssbo_alc / 1e6) << ", \"vk_alloc_tex\": " << (tex_alc / 1e6)
           << ", \"peak_with_48b_out\": " << (peak_alc / 1e6) << "},\n"
           << "  \"golden\": {\"vis_match\": " << vis_match << ", \"total\": " << hdr.n_golden
           << ", \"max_pos\": " << max_pos << ", \"max_scl\": " << max_scl << ", \"max_rot\": " << max_rot
           << ", \"max_opa\": " << max_opa << ", \"mean_rgb\": " << mean_rgb << ", \"max_rgb\": " << max_rgb
           << ", \"max_m2d\": " << max_m2d << ", \"max_conic\": " << max_con << "},\n"
           << "  \"timing_ms\": {\n"
           << "    \"seq_all\":    {\"p50\": " << st_seq_all.p50_ms   << ", \"p95\": " << st_seq_all.p95_ms   << ", \"min\": " << st_seq_all.min_ms   << ", \"mean\": " << st_seq_all.mean_ms   << "},\n"
           << "    \"seq_defsh\":  {\"p50\": " << st_seq_defsh.p50_ms << ", \"p95\": " << st_seq_defsh.p95_ms << ", \"min\": " << st_seq_defsh.min_ms << ", \"mean\": " << st_seq_defsh.mean_ms << "},\n"
           << "    \"vis_gather\": {\"p50\": " << st_vis_gath.p50_ms  << ", \"p95\": " << st_vis_gath.p95_ms  << ", \"min\": " << st_vis_gath.min_ms  << ", \"mean\": " << st_vis_gath.mean_ms  << "},\n"
           << "    \"no_sh\":      {\"p50\": " << st_no_sh.p50_ms     << ", \"p95\": " << st_no_sh.p95_ms     << ", \"min\": " << st_no_sh.min_ms     << ", \"mean\": " << st_no_sh.mean_ms     << "}\n"
           << "  }\n}\n";
    }

    // Cleanup
    vkDestroyQueryPool(dev, qp, nullptr);
    vkDestroyDescriptorPool(dev, dp, nullptr);
    vkDestroyPipeline(dev, pipe, nullptr);
    vkDestroyShaderModule(dev, sm, nullptr);
    vkDestroyPipelineLayout(dev, pl, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    destroy_tex(dev, t_core); destroy_tex(dev, t_sh1); destroy_tex(dev, t_sh2); destroy_tex(dev, t_sh3);
    destroy_buf(dev, b_ubo); destroy_buf(dev, b_gout); destroy_buf(dev, b_gidx); destroy_buf(dev, b_out);
    destroy_buf(dev, b_vis); destroy_buf(dev, b_ssbo2); destroy_buf(dev, b_ssbo1); destroy_buf(dev, b_ssbo0);
    vkDestroySampler(dev, sampler, nullptr);
    vkDestroyCommandPool(dev, cmdp, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    return 0;
}

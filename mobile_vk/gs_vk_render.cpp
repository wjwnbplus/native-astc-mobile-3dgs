// P0-4 Step 2B: End-to-End Headless Vulkan Compute 3DGS Renderer & Per-Stage Profiler
// Target: iQOO 15T (MediaTek MT6993 Dimensity 9500 / Arm Mali-G1-Ultra MC12, Vulkan 1.3.305)
// Full GPU-resident pipeline (ZERO CPU readbacks inside timed frame loop!):
//   Pass 1: 5-Path Preprocess (P0..P4 + Same-Codeword A/B) + Frustum Cull + Deferred SH + Tile Count
//   Pass 2: 3-Level Block Prefix Sum + GPU Indirect Dispatch Arg Generation
//   Pass 3: 16x16 Tile Bin Emit ((tile_id << 19) | depth19, splat_id)
//   Pass 4: 4-Pass 8-Bit Bit-Exact Stable GPU LSD Radix Sort (Indirect Dispatch, 9 KB Shared Mem)
//   Pass 5: Per-Tile [start, end) Range Identification (Indirect Dispatch)
//   Pass 6: 16x16 Tile Cooperative Shared-Memory Front-to-Back Alpha-Blend Rasterizer -> RGBA8 Image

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
};

struct GpuTex {
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkDeviceSize logical_bytes = 0;
    VkDeviceSize alloc_bytes = 0;
    uint32_t w = 0, h = 0, layers = 0;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
};

struct RenderUBO {
    uint32_t dims[4];      // x=S, y=N, z=n_tx, w=n_ty
    uint32_t img_wh[4];    // x=out_w, y=out_h, z=flags (b0=eval_sh, b1=defer_sh), w=max_pairs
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

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & req) == req)) return i;
    // No fallback. Keep the existing error and exit below.
    std::fprintf(stderr, "[ERR] No matching Vulkan memory type!\n");
    std::exit(1);
}

static GpuBuf create_buf(VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp, VkDeviceSize sz,
                         VkBufferUsageFlags usage, VkMemoryPropertyFlags mem_flags, const void* init_data = nullptr) {
    GpuBuf gb{};
    gb.logical_bytes = sz;
    VkDeviceSize alloc_sz = std::max<VkDeviceSize>(sz, 64);
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = alloc_sz; bci.usage = usage; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &gb.buf));
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, gb.buf, &mr);
    gb.alloc_bytes = mr.size;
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
    if (gt.img)  vkDestroyImage(dev, gt.img, nullptr);
    if (gt.mem)  vkFreeMemory(dev, gt.mem, nullptr);
    gt = {};
}

static std::vector<uint32_t> load_spv(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::fprintf(stderr, "[ERR] Cannot open SPV: %s\n", path.c_str()); std::exit(1); }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint32_t> data(sz / 4);
    f.read(reinterpret_cast<char*>(data.data()), sz);
    return data;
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

struct CompPipe {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
};

static CompPipe create_comp_pipe(VkDevice dev, const std::string& spv_path,
                                 const std::vector<VkDescriptorType>& types, uint32_t push_bytes = 0) {
    CompPipe cp{};
    std::vector<VkDescriptorSetLayoutBinding> binds(types.size());
    for (uint32_t i = 0; i < (uint32_t)types.size(); ++i)
        binds[i] = {i, types[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = (uint32_t)binds.size(); dslci.pBindings = binds.data();
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &cp.dsl));

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1; plci.pSetLayouts = &cp.dsl;
    plci.pushConstantRangeCount = push_bytes ? 1u : 0u;
    plci.pPushConstantRanges = push_bytes ? &pcr : nullptr;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &cp.pl));

    auto spv = load_spv(spv_path);
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv.size() * 4; smci.pCode = spv.data();
    VkShaderModule sm = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &sm));

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpci.stage.module = sm; cpci.stage.pName = "main";
    cpci.layout = cp.pl;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &cp.pipe));
    vkDestroyShaderModule(dev, sm, nullptr);
    return cp;
}

static void destroy_comp_pipe(VkDevice dev, CompPipe& cp) {
    if (cp.pipe) vkDestroyPipeline(dev, cp.pipe, nullptr);
    if (cp.pl)   vkDestroyPipelineLayout(dev, cp.pl, nullptr);
    if (cp.dsl)  vkDestroyDescriptorSetLayout(dev, cp.dsl, nullptr);
    cp = {};
}

static GpuTex create_dummy_tex(VkDevice dev, VkQueue queue, VkCommandPool cmdp, const VkPhysicalDeviceMemoryProperties& mp) {
    GpuTex gt{};
    gt.w = 1; gt.h = 1; gt.layers = 1; gt.fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D; ici.format = gt.fmt; ici.extent = {1, 1, 1};
    ici.mipLevels = 1; ici.arrayLayers = 1; ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL; ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    VK_CHECK(vkCreateImage(dev, &ici, nullptr, &gt.img));
    VkMemoryRequirements mr{};
    vkGetImageMemoryRequirements(dev, gt.img, &mr);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, find_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &gt.mem));
    VK_CHECK(vkBindImageMemory(dev, gt.img, gt.mem, 0));
    run_oneshot_cmd(dev, queue, cmdp, [&](VkCommandBuffer cb) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            gt.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    });
    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, gt.img, VK_IMAGE_VIEW_TYPE_2D_ARRAY, gt.fmt, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &gt.view));
    return gt;
}

static GpuTex upload_astc_array(VkDevice dev, VkQueue queue, VkCommandPool cmdp, const VkPhysicalDeviceMemoryProperties& mp,
                                VkFormat fmt, uint32_t S, uint32_t layers, uint32_t layer_bytes, const uint8_t* raw_data, bool decode_unorm8) {
    GpuTex gt{};
    gt.w = S; gt.h = S; gt.layers = layers; gt.fmt = fmt;
    gt.logical_bytes = (VkDeviceSize)layers * layer_bytes;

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
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, find_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &gt.mem));
    VK_CHECK(vkBindImageMemory(dev, gt.img, gt.mem, 0));

    GpuBuf stg = create_buf(dev, mp, gt.logical_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, raw_data);
    run_oneshot_cmd(dev, queue, cmdp, [&](VkCommandBuffer cb) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            gt.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers}};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        std::vector<VkBufferImageCopy> copies(layers);
        for (uint32_t l = 0; l < layers; ++l) {
            copies[l] = {};
            copies[l].bufferOffset = (VkDeviceSize)l * layer_bytes;
            copies[l].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, l, 1};
            copies[l].imageExtent = {S, S, 1};
        }
        vkCmdCopyBufferToImage(cb, stg.buf, gt.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, layers, copies.data());
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    });
    destroy_buf(dev, stg);

    VkImageViewASTCDecodeModeEXT dm{VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT, nullptr, VK_FORMAT_R8G8B8A8_UNORM};
    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, decode_unorm8 ? &dm : nullptr, 0, gt.img,
        VK_IMAGE_VIEW_TYPE_2D_ARRAY, fmt, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers}};
    VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &gt.view));
    return gt;
}

static GpuTex expand_astc_on_gpu(VkDevice dev, VkQueue queue, VkCommandPool cmdp, const VkPhysicalDeviceMemoryProperties& mp,
                                 VkSampler sampler, const GpuTex& src_astc, VkFormat dst_fmt, const std::string& exp_spv_path, bool pack_ra_to_rg) {
    GpuTex dst{};
    dst.w = src_astc.w; dst.h = src_astc.h; dst.layers = src_astc.layers; dst.fmt = dst_fmt;
    uint32_t bpp = (dst_fmt == VK_FORMAT_R16G16B16A16_SFLOAT) ? 8u :
                   (dst_fmt == VK_FORMAT_R16G16_SFLOAT || dst_fmt == VK_FORMAT_R8G8B8A8_UNORM) ? 4u : 2u;
    dst.logical_bytes = (VkDeviceSize)dst.w * dst.h * dst.layers * bpp;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D; ici.format = dst_fmt; ici.extent = {dst.w, dst.h, 1};
    ici.mipLevels = 1; ici.arrayLayers = dst.layers; ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL; ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    VK_CHECK(vkCreateImage(dev, &ici, nullptr, &dst.img));
    VkMemoryRequirements mr{};
    vkGetImageMemoryRequirements(dev, dst.img, &mr);
    dst.alloc_bytes = mr.size;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, find_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &dst.mem));
    VK_CHECK(vkBindImageMemory(dev, dst.img, dst.mem, 0));

    VkImageViewCreateInfo wvci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, dst.img, VK_IMAGE_VIEW_TYPE_2D_ARRAY, dst_fmt, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, dst.layers}};
    VkImageView sview = VK_NULL_HANDLE;
    VK_CHECK(vkCreateImageView(dev, &wvci, nullptr, &sview));
    VkImageViewCreateInfo svci = wvci;
    if (pack_ra_to_rg) svci.components = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_G};
    VK_CHECK(vkCreateImageView(dev, &svci, nullptr, &dst.view));

    CompPipe ep = create_comp_pipe(dev, exp_spv_path, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}, 16);
    VkDescriptorPoolSize psz[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 2, psz};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &ep.dsl};
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &dset));

    VkDescriptorImageInfo di_src{sampler, src_astc.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo di_dst{VK_NULL_HANDLE, sview, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet ws[2]{};
    ws[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &di_src, nullptr, nullptr};
    ws[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &di_dst, nullptr, nullptr};
    vkUpdateDescriptorSets(dev, 2, ws, 0, nullptr);

    uint32_t pc[4] = {dst.w, dst.h, dst.layers, pack_ra_to_rg ? 1u : 0u};
    run_oneshot_cmd(dev, queue, cmdp, [&](VkCommandBuffer cb) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            dst.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, dst.layers}};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ep.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ep.pl, 0, 1, &dset, 0, nullptr);
        vkCmdPushConstants(cb, ep.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
        vkCmdDispatch(cb, (dst.w + 15) / 16, (dst.h + 15) / 16, dst.layers);
        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL; b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    });
    vkDestroyDescriptorPool(dev, dp, nullptr);
    destroy_comp_pipe(dev, ep);
    vkDestroyImageView(dev, sview, nullptr);
    return dst;
}

static void cmd_comp_barrier(VkCommandBuffer cb, bool include_indirect = false, bool from_transfer = false) {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | (from_transfer ? VK_ACCESS_TRANSFER_WRITE_BIT : 0u);
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                       (include_indirect ? VK_ACCESS_INDIRECT_COMMAND_READ_BIT : 0u);
    VkPipelineStageFlags src_st = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | (from_transfer ? VK_PIPELINE_STAGE_TRANSFER_BIT : 0u);
    VkPipelineStageFlags dst_st = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | (include_indirect ? VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT : 0u);
    vkCmdPipelineBarrier(cb, src_st, dst_st, 0, 1, &mb, 0, nullptr, 0, nullptr);
}
static void dep(VkCommandBuffer cb, VkPipelineStageFlags s, VkAccessFlags a,
                VkPipelineStageFlags d, VkAccessFlags b) {
    VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    m.srcAccessMask = a;
    m.dstAccessMask = b;
    vkCmdPipelineBarrier(cb,s,d,0,1,&m,0,nullptr,0,nullptr);
}
constexpr auto CS = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
constexpr auto TR = VK_PIPELINE_STAGE_TRANSFER_BIT;
constexpr auto SW = VK_ACCESS_SHADER_WRITE_BIT;
constexpr auto TW = VK_ACCESS_TRANSFER_WRITE_BIT;
constexpr auto RD = VK_ACCESS_TRANSFER_READ_BIT;
static void host_read(VkCommandBuffer cb, VkPipelineStageFlags s, VkAccessFlags a) {
    dep(cb,s,a,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
}
static void check9(bool ok, const char* msg) {
    if (!ok) { std::fprintf(stderr,"[T9 FAIL] %s\n",msg); std::exit(9); }
}
struct Stats { double min_ms, p50_ms, mean_ms, p95_ms; };
static Stats calc_stats(std::vector<double> v) {
    if (v.empty()) return {0, 0, 0, 0};
    std::sort(v.begin(), v.end());
    double mean = std::accumulate(v.begin(), v.end(), 0.0) / (double)v.size();
    return {v.front(), v[v.size() / 2], mean, v[std::min(v.size() - 1, (size_t)std::ceil(v.size() * 0.95) - 1)]};
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <pack.gspk> <spv_render_dir> <spv_expand_dir> [--mode native|native_u8|expanded_fp16|expanded_u8] [--cam 0] [--all-cams] [--preheat-ms 1000] [--warmup 8] [--iters 32] [--no-defer-sh] [--dump-ppm out.ppm] [--json out.json]\n", argv[0]);
        return 1;
    }
    std::string pack_path = argv[1];
    std::string spv_rdir  = argv[2];
    std::string spv_edir  = argv[3];
    std::string mode      = "native";
    int cam_id = 0, preheat_ms = 1000, n_warmup = 8, n_iters = 32;
    bool all_cams = false, defer_sh = true;
    std::string ppm_out, json_out;

    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--cam" && i + 1 < argc) cam_id = std::atoi(argv[++i]);
        else if (a == "--all-cams") all_cams = true;
        else if (a == "--preheat-ms" && i + 1 < argc) preheat_ms = std::max(0, std::atoi(argv[++i]));
        else if (a == "--warmup" && i + 1 < argc) n_warmup = std::max(0, std::atoi(argv[++i]));
        else if (a == "--iters" && i + 1 < argc) n_iters = std::max(1, std::atoi(argv[++i]));
        else if (a == "--no-defer-sh") defer_sh = false;
        else if (a == "--dump-ppm" && i + 1 < argc) ppm_out = argv[++i];
        else if (a == "--json" && i + 1 < argc) json_out = argv[++i];
    }

    // 1. Load .gspk
    std::ifstream f(pack_path, std::ios::binary | std::ios::ate);
    if (!f) { std::fprintf(stderr, "[ERR] Cannot open pack: %s\n", pack_path.c_str()); return 1; }
    size_t fsz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint8_t> blob(fsz);
    f.read(reinterpret_cast<char*>(blob.data()), fsz);
    GSHeader hdr{};
    std::memcpy(&hdr, blob.data(), sizeof(GSHeader));
    if (std::memcmp(hdr.magic, "GSVKPK01", 8) != 0) { std::fprintf(stderr, "[ERR] Invalid magic!\n"); return 1; }

    bool use_unorm8 = (mode == "native_u8" || mode == "expanded_u8");
    bool do_expand  = (mode == "expanded_fp16" || mode == "expanded_u8");
    uint32_t n_tx = (hdr.out_w + 15u) / 16u;
    uint32_t n_ty = (hdr.out_h + 15u) / 16u;
    uint32_t num_tiles = n_tx * n_ty;
    uint32_t num_scan_blocks = (hdr.N + 1023u) / 1024u;
    uint32_t n_cams = std::min<uint32_t>(hdr.n_cams, 8u);
    check9(n_cams && (!all_cams || n_cams==8) && uint32_t(cam_id)<n_cams &&
           hdr.N && hdr.N<=UINT32_MAX-1023u &&
           hdr.out_w && hdr.out_h && n_tx && n_ty && n_tx<=256 && n_ty<=256 &&
           num_tiles<=8192, "suite dimensions");

    // 2. Vulkan Init
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "gs_vk_render", 1, "gs", 1, VK_API_VERSION_1_2};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 0, nullptr};
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t n_phys = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &n_phys, nullptr));
    check9(n_phys!=0,"no GPU");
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
    const auto& L = props.limits;
    check9(qfam<n_qf && (qfs[qfam].queueFlags & VK_QUEUE_COMPUTE_BIT) &&
           qfs[qfam].timestampValidBits==64 && L.timestampPeriod>0 &&
           L.maxComputeWorkGroupSize[0]>=256 && L.maxComputeWorkGroupSize[1]>=16 &&
           L.maxComputeWorkGroupInvocations>=256 && L.maxComputeSharedMemorySize>=12292 &&
           L.maxPerStageDescriptorStorageBuffers>=7 &&
           L.maxComputeWorkGroupCount[0]>=std::max(256u,(hdr.N+127)/128) &&
           L.maxComputeWorkGroupCount[1]>=n_ty &&
           std::max<uint64_t>({hdr.ssbo0_bytes,hdr.ssbo1_bytes,hdr.ssbo2_bytes,
                               48ull*hdr.N})<=L.maxStorageBufferRange, "limits");
    VkPhysicalDeviceFeatures avail{}, enable{};
    vkGetPhysicalDeviceFeatures(phys,&avail);
    check9(avail.textureCompressionASTC_LDR,"ASTC LDR");
    enable.textureCompressionASTC_LDR=VK_TRUE;
    auto fmtOK=[&](VkFormat f,VkFormatFeatureFlags flags) {
        VkFormatProperties x{};
        vkGetPhysicalDeviceFormatProperties(phys,f,&x);
        check9((x.optimalTilingFeatures & flags)==flags,"format");
    };
    for(auto f:{VK_FORMAT_ASTC_4x4_UNORM_BLOCK,VK_FORMAT_ASTC_8x8_UNORM_BLOCK,
                VK_FORMAT_ASTC_10x10_UNORM_BLOCK,VK_FORMAT_ASTC_12x12_UNORM_BLOCK})
        fmtOK(f,VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT|VK_FORMAT_FEATURE_TRANSFER_DST_BIT);
    fmtOK(VK_FORMAT_R8G8B8A8_UNORM,VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT|
          VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT|VK_FORMAT_FEATURE_TRANSFER_SRC_BIT);
    if (do_expand) {
        if(hdr.layout_id==2 || hdr.layout_id==4) {
            check9(avail.shaderStorageImageExtendedFormats,"RG storage");
            enable.shaderStorageImageExtendedFormats=VK_TRUE;
            fmtOK(use_unorm8 ? VK_FORMAT_R8G8_UNORM : VK_FORMAT_R16G16_SFLOAT,
                  VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT|VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT);
        }
        if(!use_unorm8) fmtOK(VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT|VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT);
    }
    std::vector<const char*> exts;
    if (use_unorm8) exts.push_back("VK_EXT_astc_decode_mode");
    float qprio = 1.0f;
    VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qfam, 1, &qprio};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &dqci, 0, nullptr, (uint32_t)exts.size(), exts.data(), nullptr};
    dci.pEnabledFeatures=&enable;
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qfam, 0, &queue);

    VkCommandPoolCreateInfo cmdpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qfam};
    VkCommandPool cmdp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cmdpci, nullptr, &cmdp));

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_NEAREST; sci.minFilter = VK_FILTER_NEAREST;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    VkSampler sampler = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSampler(dev, &sci, nullptr, &sampler));

    // 3. Upload Asset SSBOs & Textures
    VkMemoryPropertyFlags uma_host = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkMemoryPropertyFlags dev_only = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    GpuBuf b_ssbo0 = create_buf(dev, mp, hdr.ssbo0_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, uma_host, hdr.ssbo0_bytes ? blob.data() + hdr.ssbo0_off : nullptr);
    GpuBuf b_ssbo1 = create_buf(dev, mp, hdr.ssbo1_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, uma_host, hdr.ssbo1_bytes ? blob.data() + hdr.ssbo1_off : nullptr);
    GpuBuf b_ssbo2 = create_buf(dev, mp, hdr.ssbo2_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, uma_host, hdr.ssbo2_bytes ? blob.data() + hdr.ssbo2_off : nullptr);

    GpuTex t_core{}, t_sh1{}, t_sh2{}, t_sh3{};
    if (hdr.n_core_layers > 0)
        t_core = upload_astc_array(dev, queue, cmdp, mp, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, hdr.S, hdr.n_core_layers, hdr.core_layer_bytes, blob.data() + hdr.core_off, use_unorm8);
    else t_core = create_dummy_tex(dev, queue, cmdp, mp);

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
        std::string spv_rgba = spv_edir + (use_unorm8 ? "/expand_rgba8.spv" : "/expand_rgba16f.spv");
        std::string spv_rg   = spv_edir + (use_unorm8 ? "/expand_rg8.spv"   : "/expand_rg16f.spv");
        if (hdr.n_core_layers > 0) {
            bool all_dp = (hdr.layout_id == 2 || hdr.layout_id == 4);
            GpuTex e = expand_astc_on_gpu(dev, queue, cmdp, mp, sampler, t_core, all_dp ? dst_rg : dst_rgba, all_dp ? spv_rg : spv_rgba, all_dp);
            destroy_tex(dev, t_core); t_core = e;
        }
        if (hdr.sh1_bytes > 0) {
            GpuTex e1 = expand_astc_on_gpu(dev, queue, cmdp, mp, sampler, t_sh1, dst_rgba, spv_rgba, false); destroy_tex(dev, t_sh1); t_sh1 = e1;
            GpuTex e2 = expand_astc_on_gpu(dev, queue, cmdp, mp, sampler, t_sh2, dst_rgba, spv_rgba, false); destroy_tex(dev, t_sh2); t_sh2 = e2;
            GpuTex e3 = expand_astc_on_gpu(dev, queue, cmdp, mp, sampler, t_sh3, dst_rgba, spv_rgba, false); destroy_tex(dev, t_sh3); t_sh3 = e3;
        }
    }
    blob.clear(); blob.shrink_to_fit();

    VkDeviceSize asset_log = b_ssbo0.logical_bytes + b_ssbo1.logical_bytes + b_ssbo2.logical_bytes +
                             t_core.logical_bytes + t_sh1.logical_bytes + t_sh2.logical_bytes + t_sh3.logical_bytes;
    VkDeviceSize asset_alc = (hdr.ssbo0_bytes ? b_ssbo0.alloc_bytes : 0) + (hdr.ssbo1_bytes ? b_ssbo1.alloc_bytes : 0) +
                             (hdr.ssbo2_bytes ? b_ssbo2.alloc_bytes : 0) +
                             t_core.alloc_bytes + t_sh1.alloc_bytes + t_sh2.alloc_bytes + t_sh3.alloc_bytes;

    // 4. Create Core Preprocess + Prefix Buffers & Per-Camera UBOs
    GpuBuf b_out     = create_buf(dev, mp, (VkDeviceSize)hdr.N * 48ull, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dev_only);
    GpuBuf b_tcnt    = create_buf(dev, mp, (VkDeviceSize)hdr.N * 4ull,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dev_only);
    GpuBuf b_trect   = create_buf(dev, mp, (VkDeviceSize)hdr.N * 4ull,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dev_only);
    GpuBuf b_toff    = create_buf(dev, mp, (VkDeviceSize)hdr.N * 4ull,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dev_only);
    GpuBuf b_bsums   = create_buf(dev, mp, (VkDeviceSize)num_scan_blocks * 4ull, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dev_only);
    GpuBuf b_ind     = create_buf(dev, mp, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, uma_host);

    std::vector<GpuBuf> b_ubos(n_cams);
    for (uint32_t c = 0; c < n_cams; ++c) {
        RenderUBO u{};
        const CamInfo& ci = hdr.cams[c];
        u.dims[0] = hdr.S; u.dims[1] = hdr.N; u.dims[2] = n_tx; u.dims[3] = n_ty;
        u.img_wh[0] = hdr.out_w; u.img_wh[1] = hdr.out_h;
        u.img_wh[2] = 1u | (defer_sh ? 2u : 0u);
        u.img_wh[3] = 0xFFFFFFFFu; // updated after dry probe
        u.cam_intr[0] = ci.fx; u.cam_intr[1] = ci.fy; u.cam_intr[2] = ci.cx; u.cam_intr[3] = ci.cy;
        u.R_row0[0] = ci.R_w2c[0]; u.R_row0[1] = ci.R_w2c[1]; u.R_row0[2] = ci.R_w2c[2]; u.R_row0[3] = ci.t_w2c[0];
        u.R_row1[0] = ci.R_w2c[3]; u.R_row1[1] = ci.R_w2c[4]; u.R_row1[2] = ci.R_w2c[5]; u.R_row1[3] = ci.t_w2c[1];
        u.R_row2[0] = ci.R_w2c[6]; u.R_row2[1] = ci.R_w2c[7]; u.R_row2[2] = ci.R_w2c[8]; u.R_row2[3] = ci.t_w2c[2];
        u.cam_center[0] = ci.cam_center[0]; u.cam_center[1] = ci.cam_center[1]; u.cam_center[2] = ci.cam_center[2];
        for (int k = 0; k < 3; ++k) {
            u.dc_lo[k] = hdr.dc_lo[k]; u.dc_hi[k] = hdr.dc_hi[k];
            u.sc_lo[k] = hdr.sc_lo[k]; u.sc_hi[k] = hdr.sc_hi[k];
            u.q_lo[k]  = hdr.q_lo[k];  u.q_hi[k]  = hdr.q_hi[k];
        }
        u.dc_lo[3] = hdr.op_lo; u.dc_hi[3] = hdr.op_hi;
        for (int b = 0; b < 15; ++b)
            for (int k = 0; k < 3; ++k) { u.sh_lo[b][k] = hdr.sh_lo[b][k]; u.sh_hi[b][k] = hdr.sh_hi[b][k]; }
        b_ubos[c] = create_buf(dev, mp, sizeof(RenderUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, uma_host, &u);
    }

    // 5. Create All 11 Compute Pipelines
    CompPipe p_prep  = create_comp_pipe(dev, spv_rdir + "/r_preprocess_L" + std::to_string(hdr.layout_id) + ".spv", {
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    }, 0);
    CompPipe p_sblk  = create_comp_pipe(dev, spv_rdir + "/r_scan_blocks.spv",      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, 16);
    CompPipe p_ssum  = create_comp_pipe(dev, spv_rdir + "/r_scan_blocksums.spv",   {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, 16);
    CompPipe p_sadd  = create_comp_pipe(dev, spv_rdir + "/r_scan_add.spv",         {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, 16);
    CompPipe p_emit  = create_comp_pipe(dev, spv_rdir + "/r_bin_emit.spv",         {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, 16);
    CompPipe p_rhist = create_comp_pipe(dev, spv_rdir + "/r_radix_hist.spv",       {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, 4);
    CompPipe p_rpref = create_comp_pipe(dev, spv_rdir + "/r_radix_prefix.spv",     {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, 0);
    CompPipe p_rdigt = create_comp_pipe(dev, spv_rdir + "/r_radix_digit_scan.spv", {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, 0);
    CompPipe p_rscat = create_comp_pipe(dev, spv_rdir + "/r_radix_scatter.spv",    {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, 4);
    CompPipe p_trng  = create_comp_pipe(dev, spv_rdir + "/r_tile_ranges.spv",      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, 0);
    CompPipe p_rast  = create_comp_pipe(dev, spv_rdir + "/r_rasterize.spv",        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}, 16);

    // 6. Descriptor Pool & Preprocess/Scan Descriptors (needed for dry pair-count probe!)
    VkDescriptorPoolSize psz[4] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 16},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 128},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 64},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 32, 4, psz};
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dp));

    auto alloc_ds = [&](VkDescriptorSetLayout dsl) {
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dp, 1, &dsl};
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds));
        return ds;
    };
    auto bind_ssbos = [&](VkDescriptorSet ds, const std::vector<VkBuffer>& bufs, uint32_t start_binding = 0) {
        std::vector<VkDescriptorBufferInfo> dbis(bufs.size());
        std::vector<VkWriteDescriptorSet> ws(bufs.size());
        for (size_t i = 0; i < bufs.size(); ++i) {
            dbis[i] = {bufs[i], 0, VK_WHOLE_SIZE};
            ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, start_binding + (uint32_t)i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[i], nullptr};
        }
        vkUpdateDescriptorSets(dev, (uint32_t)ws.size(), ws.data(), 0, nullptr);
    };

    std::vector<VkDescriptorSet> ds_prep(n_cams);
    for (uint32_t c = 0; c < n_cams; ++c) {
        ds_prep[c] = alloc_ds(p_prep.dsl);
        VkDescriptorBufferInfo uinfo{b_ubos[c].buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo sbis[6] = {
            {b_ssbo0.buf, 0, VK_WHOLE_SIZE}, {b_ssbo1.buf, 0, VK_WHOLE_SIZE}, {b_ssbo2.buf, 0, VK_WHOLE_SIZE},
            {b_out.buf, 0, VK_WHOLE_SIZE}, {b_tcnt.buf, 0, VK_WHOLE_SIZE}, {b_trect.buf, 0, VK_WHOLE_SIZE}
        };
        VkDescriptorImageInfo diis[4] = {
            {sampler, t_core.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {sampler, t_sh1.view,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {sampler, t_sh2.view,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {sampler, t_sh3.view,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        };
        VkWriteDescriptorSet ws[11]{};
        ws[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_prep[c], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &uinfo, nullptr};
        for (uint32_t i = 0; i < 5; ++i)
            ws[1 + i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_prep[c], 1 + i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &sbis[i], nullptr};
        for (uint32_t i = 0; i < 4; ++i)
            ws[6 + i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_prep[c], 6 + i, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &diis[i], nullptr, nullptr};
        ws[10] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_prep[c], 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &sbis[5], nullptr};
        vkUpdateDescriptorSets(dev, 11, ws, 0, nullptr);
    }

    VkDescriptorSet ds_sblk = alloc_ds(p_sblk.dsl); bind_ssbos(ds_sblk, {b_tcnt.buf, b_toff.buf, b_bsums.buf});
    VkDescriptorSet ds_ssum = alloc_ds(p_ssum.dsl); bind_ssbos(ds_ssum, {b_bsums.buf, b_ind.buf});
    VkDescriptorSet ds_sadd = alloc_ds(p_sadd.dsl); bind_ssbos(ds_sadd, {b_toff.buf, b_bsums.buf});

    // 7. Dry Probe Exact Max Tile-Splat Pairs across tested camera(s) for Tight Memory Allocation!
    std::vector<uint32_t> cam_list;
    if (all_cams) { for (uint32_t c = 0; c < n_cams; ++c) cam_list.push_back(c); }
    else { cam_list.push_back((uint32_t)cam_id); }

    uint32_t max_raw_pairs = 0;
    std::vector<uint32_t> cam_pairs(n_cams, 0);
    for (uint32_t c : cam_list) {
        uint32_t pc_scan[4] = {hdr.N, num_scan_blocks, 32000000u, 0u};
        run_oneshot_cmd(dev, queue, cmdp, [&](VkCommandBuffer cb) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_prep.pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_prep.pl, 0, 1, &ds_prep[c], 0, nullptr);
            vkCmdDispatch(cb, (hdr.N + 127u) / 128u, 1, 1);
            cmd_comp_barrier(cb);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_sblk.pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_sblk.pl, 0, 1, &ds_sblk, 0, nullptr);
            vkCmdPushConstants(cb, p_sblk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc_scan);
            vkCmdDispatch(cb, num_scan_blocks, 1, 1);
            cmd_comp_barrier(cb);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_ssum.pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_ssum.pl, 0, 1, &ds_ssum, 0, nullptr);
            vkCmdPushConstants(cb, p_ssum.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc_scan);
            vkCmdDispatch(cb, 1, 1, 1);
            host_read(cb,CS,SW);
        });
        uint32_t* ip = nullptr;
        VK_CHECK(vkMapMemory(dev, b_ind.mem, 0, 48, 0, reinterpret_cast<void**>(&ip)));
        check9(ip[8]==ip[10] && ip[10]>0,"empty/clamped probe");
        cam_pairs[c] = ip[10];
        max_raw_pairs = std::max(max_raw_pairs, ip[10]);
        vkUnmapMemory(dev, b_ind.mem);
    }

    uint32_t pair_cap = std::max<uint32_t>(65536u, (uint32_t)(max_raw_pairs * 1.05 + 4096.0));
    uint32_t max_rwgs = (pair_cap + 1023u) / 1024u;
    check9(4ull*pair_cap<=L.maxStorageBufferRange &&
           (pair_cap+255u)/256u<=L.maxComputeWorkGroupCount[0],"pair capacity");

    // 8. Allocate Tight Sort Scratch + Offscreen RGBA8 Framebuffer
    GpuBuf b_keys_a  = create_buf(dev, mp, (VkDeviceSize)pair_cap * 4ull, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, dev_only);
    GpuBuf b_keys_b  = create_buf(dev, mp, (VkDeviceSize)pair_cap * 4ull, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dev_only);
    GpuBuf b_vals_a  = create_buf(dev, mp, (VkDeviceSize)pair_cap * 4ull, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, dev_only);
    GpuBuf b_vals_b  = create_buf(dev, mp, (VkDeviceSize)pair_cap * 4ull, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dev_only);
    GpuBuf b_hist    = create_buf(dev, mp, (VkDeviceSize)256ull * max_rwgs * 4ull, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dev_only);
    GpuBuf b_dtot    = create_buf(dev, mp, 256ull * 4ull, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dev_only);
    GpuBuf b_doff    = create_buf(dev, mp, 256ull * 4ull, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dev_only);
    GpuBuf b_trng    = create_buf(dev, mp, (VkDeviceSize)num_tiles * 8ull, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, dev_only);

    auto make_fb = [&]() {
    GpuTex img_out{};
    img_out.w = hdr.out_w; img_out.h = hdr.out_h; img_out.layers = 1; img_out.fmt = VK_FORMAT_R8G8B8A8_UNORM;
    img_out.logical_bytes = (VkDeviceSize)hdr.out_w * hdr.out_h * 4ull;
    {
        VkImageCreateInfo oici{};
        oici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        oici.imageType = VK_IMAGE_TYPE_2D; oici.format = img_out.fmt; oici.extent = {hdr.out_w, hdr.out_h, 1};
        oici.mipLevels = 1; oici.arrayLayers = 1; oici.samples = VK_SAMPLE_COUNT_1_BIT;
        oici.tiling = VK_IMAGE_TILING_OPTIMAL; oici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        VK_CHECK(vkCreateImage(dev, &oici, nullptr, &img_out.img));
        VkMemoryRequirements mr{};
        vkGetImageMemoryRequirements(dev, img_out.img, &mr);
        img_out.alloc_bytes = mr.size;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, find_mem_type(mp, mr.memoryTypeBits, dev_only)};
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &img_out.mem));
        VK_CHECK(vkBindImageMemory(dev, img_out.img, img_out.mem, 0));
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, img_out.img, VK_IMAGE_VIEW_TYPE_2D, img_out.fmt, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        VK_CHECK(vkCreateImageView(dev, &ivci, nullptr, &img_out.view));
        run_oneshot_cmd(dev, queue, cmdp, [&](VkCommandBuffer cb) {
            VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                img_out.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        });
    }
    return img_out;
    };
    GpuTex img_out = make_fb();
    // Bind remaining descriptor sets
    VkDescriptorSet ds_emit    = alloc_ds(p_emit.dsl);  bind_ssbos(ds_emit,    {b_out.buf, b_tcnt.buf, b_toff.buf, b_keys_a.buf, b_vals_a.buf, b_trect.buf});
    VkDescriptorSet ds_rhist_a = alloc_ds(p_rhist.dsl); bind_ssbos(ds_rhist_a, {b_ind.buf, b_keys_a.buf, b_hist.buf});
    VkDescriptorSet ds_rhist_b = alloc_ds(p_rhist.dsl); bind_ssbos(ds_rhist_b, {b_ind.buf, b_keys_b.buf, b_hist.buf});
    VkDescriptorSet ds_rpref   = alloc_ds(p_rpref.dsl); bind_ssbos(ds_rpref,   {b_ind.buf, b_hist.buf, b_dtot.buf});
    VkDescriptorSet ds_rdigt   = alloc_ds(p_rdigt.dsl); bind_ssbos(ds_rdigt,   {b_dtot.buf, b_doff.buf});
    VkDescriptorSet ds_rscat_a = alloc_ds(p_rscat.dsl); bind_ssbos(ds_rscat_a, {b_ind.buf, b_keys_a.buf, b_vals_a.buf, b_keys_b.buf, b_vals_b.buf, b_hist.buf, b_doff.buf});
    VkDescriptorSet ds_rscat_b = alloc_ds(p_rscat.dsl); bind_ssbos(ds_rscat_b, {b_ind.buf, b_keys_b.buf, b_vals_b.buf, b_keys_a.buf, b_vals_a.buf, b_hist.buf, b_doff.buf});
    VkDescriptorSet ds_trng    = alloc_ds(p_trng.dsl);  bind_ssbos(ds_trng,    {b_ind.buf, b_keys_a.buf, b_trng.buf});

    auto make_ds = [&](const GpuTex& img_out) {
        VkDescriptorSet ds_rast = alloc_ds(p_rast.dsl);
        VkDescriptorBufferInfo dbis[3] = {{b_out.buf, 0, VK_WHOLE_SIZE}, {b_vals_a.buf, 0, VK_WHOLE_SIZE}, {b_trng.buf, 0, VK_WHOLE_SIZE}};
        VkDescriptorImageInfo dii{VK_NULL_HANDLE, img_out.view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet ws[4]{};
        for (uint32_t i = 0; i < 3; ++i)
            ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_rast, i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[i], nullptr};
        ws[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_rast, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dii, nullptr, nullptr};
        vkUpdateDescriptorSets(dev, 4, ws, 0, nullptr);
        return ds_rast;
    };
    VkDescriptorSet ds_rast = make_ds(img_out);
    GpuBuf emitted{};

    // Memory accounting (exact Vulkan requirements!)
    VkDeviceSize prep_out_alc = b_out.alloc_bytes;
    VkDeviceSize sort_alc = b_tcnt.alloc_bytes + b_trect.alloc_bytes + b_toff.alloc_bytes + b_bsums.alloc_bytes + b_ind.alloc_bytes +
                            b_keys_a.alloc_bytes + b_keys_b.alloc_bytes + b_vals_a.alloc_bytes + b_vals_b.alloc_bytes +
                            b_hist.alloc_bytes + b_dtot.alloc_bytes + b_doff.alloc_bytes + b_trng.alloc_bytes;
    VkDeviceSize fb_alc   = img_out.alloc_bytes;
    VkDeviceSize peak_alc = asset_alc + prep_out_alc + sort_alc + fb_alc;

    // 9. Frame Recording Helper (100% GPU-resident, zero CPU sync!)
    uint32_t pc_scan[4] = {hdr.N, num_scan_blocks, pair_cap, 0u};
    uint32_t pc_emit[4] = {hdr.N, n_tx, n_ty, pair_cap};
    uint32_t pc_rast[4] = {hdr.out_w, hdr.out_h, n_tx, n_ty};

    auto record_frame = [&](VkCommandBuffer cb, uint32_t c, VkQueryPool qp, uint32_t qbase) {
        // qbase points to the 5 BOTTOM_OF_PIPE timestamps for this frame (frame start is qbase - 1!)
        // Stage 1: Preprocess + Frustum Cull + Deferred SH + Tile Count
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_prep.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_prep.pl, 0, 1, &ds_prep[c], 0, nullptr);
        vkCmdDispatch(cb, (hdr.N + 127u) / 128u, 1, 1);
        cmd_comp_barrier(cb);
        if (qp) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, qbase + 0);

        // Stage 2: 3-Level Prefix Sum + Bin Emit + Clear Tile Ranges
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_sblk.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_sblk.pl, 0, 1, &ds_sblk, 0, nullptr);
        vkCmdPushConstants(cb, p_sblk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc_scan);
        vkCmdDispatch(cb, num_scan_blocks, 1, 1);
        cmd_comp_barrier(cb);

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_ssum.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_ssum.pl, 0, 1, &ds_ssum, 0, nullptr);
        vkCmdPushConstants(cb, p_ssum.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc_scan);
        vkCmdDispatch(cb, 1, 1, 1);
        cmd_comp_barrier(cb, true); // includes INDIRECT_COMMAND_READ!

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_sadd.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_sadd.pl, 0, 1, &ds_sadd, 0, nullptr);
        vkCmdPushConstants(cb, p_sadd.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc_scan);
        vkCmdDispatch(cb, num_scan_blocks, 1, 1);
        cmd_comp_barrier(cb);

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_emit.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_emit.pl, 0, 1, &ds_emit, 0, nullptr);
        vkCmdPushConstants(cb, p_emit.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc_emit);
        vkCmdDispatch(cb, (hdr.N + 127u) / 128u, 1, 1);
        if(emitted.buf) {
            VkDeviceSize n=4ull*cam_pairs[c];
            VkBufferCopy k{0,0,n}, v{0,n,n};
            dep(cb,CS,SW,TR,RD);
            vkCmdCopyBuffer(cb,b_keys_a.buf,emitted.buf,1,&k);
            vkCmdCopyBuffer(cb,b_vals_a.buf,emitted.buf,1,&v);
            dep(cb,TR,RD,CS,SW);
        }
        VkBufferMemoryBarrier r{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        r.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | SW | TW;
        r.dstAccessMask = TW;
        r.srcQueueFamilyIndex = r.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        r.buffer = b_trng.buf;
        r.offset = 0;
        r.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cb,CS|TR,TR,0,0,nullptr,1,&r,0,nullptr);
        vkCmdFillBuffer(cb, b_trng.buf, 0, (VkDeviceSize)num_tiles * 8ull, 0u);
        cmd_comp_barrier(cb, false, true);
        if (qp) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, qbase + 1);

        // Stage 3: 4-Pass 8-Bit Stable GPU LSD Radix Sort (A->B->A->B->A)
        for (uint32_t pass = 0; pass < 4u; ++pass) {
            uint32_t shift = pass * 8u;
            bool even = ((pass & 1u) == 0u);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_rhist.pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_rhist.pl, 0, 1, even ? &ds_rhist_a : &ds_rhist_b, 0, nullptr);
            vkCmdPushConstants(cb, p_rhist.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &shift);
            vkCmdDispatchIndirect(cb, b_ind.buf, 0);
            cmd_comp_barrier(cb);

            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_rpref.pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_rpref.pl, 0, 1, &ds_rpref, 0, nullptr);
            vkCmdDispatch(cb, 256, 1, 1);
            cmd_comp_barrier(cb);

            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_rdigt.pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_rdigt.pl, 0, 1, &ds_rdigt, 0, nullptr);
            vkCmdDispatch(cb, 1, 1, 1);
            cmd_comp_barrier(cb);

            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_rscat.pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_rscat.pl, 0, 1, even ? &ds_rscat_a : &ds_rscat_b, 0, nullptr);
            vkCmdPushConstants(cb, p_rscat.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &shift);
            vkCmdDispatchIndirect(cb, b_ind.buf, 0);
            cmd_comp_barrier(cb);
        }
        if (qp) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, qbase + 2);

        // Stage 4: Tile Ranges
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_trng.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_trng.pl, 0, 1, &ds_trng, 0, nullptr);
        vkCmdDispatchIndirect(cb, b_ind.buf, 16);
        cmd_comp_barrier(cb);
        if (qp) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, qbase + 3);

        // Stage 5: 16x16 Tile Cooperative Alpha-Blend Rasterize
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_rast.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_rast.pl, 0, 1, &ds_rast, 0, nullptr);
        vkCmdPushConstants(cb, p_rast.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc_rast);
        vkCmdDispatch(cb, n_tx, n_ty, 1);
        cmd_comp_barrier(cb);
        if (qp) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, qbase + 4);
    };

    // 10. Batched Continuous Preheat + Timed Multi-Frame Measurement
    uint32_t batch_frames = all_cams ? (uint32_t)cam_list.size() : 4u;
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, batch_frames * 5u + 1u, 0};
    VkQueryPool qp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &qp));

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmdp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));

    auto run_frame_batch = [&](uint32_t fcnt, bool measure,
                               std::vector<double>& t_prep, std::vector<double>& t_scan,
                               std::vector<double>& t_sort, std::vector<double>& t_rng,
                               std::vector<double>& t_rast, std::vector<double>& t_tot) {
        VK_CHECK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
        VK_CHECK(vkBeginCommandBuffer(cb, &cbbi));
        uint32_t nq = fcnt * 5u + 1u;
        if (measure) {
            vkCmdResetQueryPool(cb, qp, 0, nq);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        }
        for (uint32_t f = 0; f < fcnt; ++f) {
            uint32_t c = cam_list[f % cam_list.size()];
            record_frame(cb, c, measure ? qp : VK_NULL_HANDLE, 1u + f * 5u);
        }
        VK_CHECK(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
        if (measure) {
            std::vector<uint64_t> ts(nq, 0);
            VK_CHECK(vkGetQueryPoolResults(dev, qp, 0, nq, ts.size() * sizeof(uint64_t), ts.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            double ns2ms = (double)props.limits.timestampPeriod * 1e-6;
            for (uint32_t f = 0; f < fcnt; ++f) {
                uint64_t t0 = ts[f * 5u];
                uint64_t t1 = ts[f * 5u + 1u];
                uint64_t t2 = ts[f * 5u + 2u];
                uint64_t t3 = ts[f * 5u + 3u];
                uint64_t t4 = ts[f * 5u + 4u];
                uint64_t t5 = ts[f * 5u + 5u];
                t_prep.push_back((double)(t1 - t0) * ns2ms);
                t_scan.push_back((double)(t2 - t1) * ns2ms);
                t_sort.push_back((double)(t3 - t2) * ns2ms);
                t_rng.push_back( (double)(t4 - t3) * ns2ms);
                t_rast.push_back((double)(t5 - t4) * ns2ms);
                t_tot.push_back( (double)(t5 - t0) * ns2ms);
            }
        }
    };

    std::vector<double> t_prep, t_scan, t_sort, t_rng, t_rast, t_tot;
    if (preheat_ms > 0) {
        auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() < preheat_ms)
            run_frame_batch(batch_frames, false, t_prep, t_scan, t_sort, t_rng, t_rast, t_tot);
    }
    int w_done = 0;
    while (w_done < n_warmup) {
        uint32_t fc = (uint32_t)std::min<int>((int)batch_frames, n_warmup - w_done);
        run_frame_batch(fc, false, t_prep, t_scan, t_sort, t_rng, t_rast, t_tot);
        w_done += (int)fc;
    }
    int i_done = 0;
    while (i_done < n_iters) {
        uint32_t fc = (uint32_t)std::min<int>((int)batch_frames, n_iters - i_done);
        run_frame_batch(fc, true, t_prep, t_scan, t_sort, t_rng, t_rast, t_tot);
        i_done += (int)fc;
    }

    // 11. Optional Exact PPM Dump of cam_id (renders 1 clean frame of cam_id & reads back RGBA8!)
    if (!ppm_out.empty()) {
        GpuBuf b_rb = create_buf(dev, mp, (VkDeviceSize)hdr.out_w * hdr.out_h * 4ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        auto read_fb=[&](VkCommandBuffer cb2,const GpuTex& img_out) {
            VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                img_out.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            vkCmdPipelineBarrier(cb2, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
            VkBufferImageCopy bic{};
            bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            bic.imageExtent = {hdr.out_w, hdr.out_h, 1};
            vkCmdCopyImageToBuffer(cb2, img_out.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, b_rb.buf, 1, &bic);
            host_read(cb2,CS|TR,SW|TW);
        };
        auto bytes=img_out.logical_bytes;
        std::vector<uint8_t> batch;
        if(all_cams) {
            auto other=make_fb();
            auto alt=make_ds(other);
            run_oneshot_cmd(dev,queue,cmdp,[&](VkCommandBuffer x) {
                for(auto c:cam_list) {
                    if(c==uint32_t(cam_id)) std::swap(ds_rast,alt);
                    record_frame(x,c,VK_NULL_HANDLE,0);
                    if(c==uint32_t(cam_id)) std::swap(ds_rast,alt);
                }
                read_fb(x,other);
            });
            void* p=nullptr;
            VK_CHECK(vkMapMemory(dev,b_rb.mem,0,bytes,0,&p));
            batch.resize(bytes);
            std::memcpy(batch.data(),p,bytes);
            vkUnmapMemory(dev,b_rb.mem);
            destroy_tex(dev,other);
        }
        emitted=create_buf(dev,mp,8ull*cam_pairs[cam_id],
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,uma_host);
        run_oneshot_cmd(dev,queue,cmdp,[&](VkCommandBuffer x) {
            record_frame(x,cam_id,VK_NULL_HANDLE,0);
            read_fb(x,img_out);
        });
        uint8_t* rgba = nullptr;
        VK_CHECK(vkMapMemory(dev, b_rb.mem, 0, (VkDeviceSize)hdr.out_w * hdr.out_h * 4ull, 0, reinterpret_cast<void**>(&rgba)));
        if(all_cams) check9(!std::memcmp(batch.data(),rgba,bytes),"batch RGBA");
        std::ofstream pf(ppm_out, std::ios::binary);
        pf << "P6\n" << hdr.out_w << " " << hdr.out_h << "\n255\n";
        std::vector<uint8_t> rgb((size_t)hdr.out_w * hdr.out_h * 3ull);
        for (size_t i = 0; i < (size_t)hdr.out_w * hdr.out_h; ++i) {
            rgb[3 * i + 0] = rgba[4 * i + 0];
            rgb[3 * i + 1] = rgba[4 * i + 1];
            rgb[3 * i + 2] = rgba[4 * i + 2];
        }
        pf.write(reinterpret_cast<const char*>(rgb.data()), (std::streamsize)rgb.size());
        vkUnmapMemory(dev, b_rb.mem);
        destroy_buf(dev, b_rb);

        // Audit sorted keys_a & tile_ranges integrity (0 overhead during timed runs!)
        uint32_t* ip = nullptr;
        VK_CHECK(vkMapMemory(dev, b_ind.mem, 0, 48, 0, reinterpret_cast<void**>(&ip)));
        uint32_t tot_p = ip[8];
        check9(tot_p && tot_p==ip[10] && tot_p<=pair_cap &&
               tot_p==cam_pairs[cam_id],"raw/dispatched/probe mismatch");
        vkUnmapMemory(dev, b_ind.mem);
        GpuBuf b_kr = create_buf(dev, mp, (VkDeviceSize)tot_p * 4ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        GpuBuf b_vr = create_buf(dev, mp, (VkDeviceSize)tot_p * 4ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        GpuBuf b_tr = create_buf(dev, mp, (VkDeviceSize)num_tiles * 8ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        run_oneshot_cmd(dev, queue, cmdp, [&](VkCommandBuffer cb3) {
            dep(cb3,CS|TR,SW|TW,TR,RD);
            VkBufferCopy bc1{0, 0, (VkDeviceSize)tot_p * 4ull};
            VkBufferCopy bc2{0, 0, (VkDeviceSize)num_tiles * 8ull};
            vkCmdCopyBuffer(cb3, b_keys_a.buf, b_kr.buf, 1, &bc1);
            vkCmdCopyBuffer(cb3, b_vals_a.buf, b_vr.buf, 1, &bc1);
            vkCmdCopyBuffer(cb3, b_trng.buf, b_tr.buf, 1, &bc2);
            host_read(cb3,TR,TW);
        });
        uint32_t *ka = nullptr, *va = nullptr, *tr = nullptr;
        VK_CHECK(vkMapMemory(dev, b_kr.mem, 0, (VkDeviceSize)tot_p * 4ull, 0, reinterpret_cast<void**>(&ka)));
        VK_CHECK(vkMapMemory(dev, b_vr.mem, 0, (VkDeviceSize)tot_p * 4ull, 0, reinterpret_cast<void**>(&va)));
        VK_CHECK(vkMapMemory(dev, b_tr.mem, 0, (VkDeviceSize)num_tiles * 8ull, 0, reinterpret_cast<void**>(&tr)));
        void* p=nullptr;
        VK_CHECK(vkMapMemory(dev,emitted.mem,0,8ull*tot_p,0,&p));
        auto src=static_cast<const uint32_t*>(p);
        std::vector<uint32_t> idx(tot_p), ranges(2*num_tiles,0);
        std::iota(idx.begin(),idx.end(),0u);
        std::stable_sort(idx.begin(),idx.end(),[&](auto a,auto b){return src[a]<src[b];});
        for(uint32_t i=0;i<tot_p;++i) {
            uint32_t j=idx[i],t=ka[i]>>19;
            check9(ka[i]==src[j] && va[i]==src[tot_p+j] &&
                   va[i]<hdr.N && t<num_tiles,"stable key/id");
            if(!ranges[2*t+1]) ranges[2*t]=i;
            ranges[2*t+1]=i+1;
        }
        check9(!std::memcmp(tr,ranges.data(),8ull*num_tiles),"tile ranges");
        vkUnmapMemory(dev,emitted.mem);
        destroy_buf(dev,emitted);
        std::printf("[T9] cam=%d batch=%d pairs=%u stable=OK\n",cam_id,int(all_cams),tot_p);
        uint32_t n_unsorted = 0, n_bad_tr = 0; uint64_t sum_tr = 0;
        for (uint32_t i = 1; i < tot_p; ++i) if (ka[i] < ka[i - 1]) ++n_unsorted;
        for (uint32_t t = 0; t < num_tiles; ++t) {
            if (tr[2*t] > tr[2*t+1] || tr[2*t+1] > tot_p) ++n_bad_tr;
            else sum_tr += (tr[2*t+1] - tr[2*t]);
        }
        std::printf("  [SORT AUDIT] tot_p=%u | unsorted=%u bad_tr=%u sum=%llu (%s)\n",
            tot_p, n_unsorted, n_bad_tr, (unsigned long long)sum_tr,
            (sum_tr == tot_p && n_unsorted == 0 && n_bad_tr == 0) ? "EXACT" : "MISMATCH");
        vkUnmapMemory(dev, b_tr.mem); vkUnmapMemory(dev, b_vr.mem); vkUnmapMemory(dev, b_kr.mem);
        destroy_buf(dev, b_tr); destroy_buf(dev, b_vr); destroy_buf(dev, b_kr);
    }

    Stats s_prep = calc_stats(t_prep), s_scan = calc_stats(t_scan), s_sort = calc_stats(t_sort),
          s_rng  = calc_stats(t_rng),  s_rast = calc_stats(t_rast), s_tot  = calc_stats(t_tot);
    double fps_p50 = (s_tot.p50_ms > 0.0) ? (1000.0 / s_tot.p50_ms) : 0.0;
    double fps_mean = (s_tot.mean_ms > 0.0) ? (1000.0 / s_tot.mean_ms) : 0.0;

    std::printf("================================================================================\n");
    std::printf("[GS_VK_RENDER] %s | mode=%s | %ux%u (%u tiles) | GPU=%s\n",
        layout_name(hdr.layout_id), mode.c_str(), hdr.out_w, hdr.out_h, num_tiles, props.deviceName);
    std::printf("  Grid: %ux%u (N=%u) | max_pairs=%u (cap=%u) | cams=%s\n",
        hdr.S, hdr.S, hdr.N, max_raw_pairs, pair_cap, all_cams ? "all_8" : std::to_string(cam_id).c_str());
    std::printf("  Memory (MB): asset=%.2f (log=%.2f) | prep48=%.2f | sort_scratch=%.2f | fb=%.2f | peak=%.2f\n",
        asset_alc / 1e6, asset_log / 1e6, prep_out_alc / 1e6, sort_alc / 1e6, fb_alc / 1e6, peak_alc / 1e6);
    std::printf("  Frame Timing (ms, P50 / mean / P95): TOTAL=%.3f / %.3f / %.3f (%.1f / %.1f FPS)\n",
        s_tot.p50_ms, s_tot.mean_ms, s_tot.p95_ms, fps_p50, fps_mean);
    std::printf("    Prep=%.3f | ScanBin=%.3f | RadixSort=%.3f | Ranges=%.3f | Raster=%.3f (mean: %.2f/%.2f/%.2f/%.2f/%.2f)\n",
        s_prep.p50_ms, s_scan.p50_ms, s_sort.p50_ms, s_rng.p50_ms, s_rast.p50_ms,
        s_prep.mean_ms, s_scan.mean_ms, s_sort.mean_ms, s_rng.mean_ms, s_rast.mean_ms);

    if (!json_out.empty()) {
        std::ofstream jf(json_out);
        auto jst = [&](const char* k, const Stats& s, bool comma) {
            jf << "    \"" << k << "\": {\"p50\": " << s.p50_ms << ", \"mean\": " << s.mean_ms << ", \"p95\": " << s.p95_ms << ", \"min\": " << s.min_ms << "}" << (comma ? "," : "") << "\n";
        };
        jf << "{\n"
           << "  \"layout_id\": " << hdr.layout_id << ", \"layout_name\": \"" << layout_name(hdr.layout_id) << "\",\n"
           << "  \"mode\": \"" << mode << "\", \"gpu\": \"" << props.deviceName << "\",\n"
           << "  \"S\": " << hdr.S << ", \"N\": " << hdr.N << ", \"out_w\": " << hdr.out_w << ", \"out_h\": " << hdr.out_h << ",\n"
           << "  \"all_cams\": " << (all_cams ? "true" : "false") << ", \"defer_sh\": " << (defer_sh ? "true" : "false") << ",\n"
           << "  \"max_pairs\": " << max_raw_pairs << ", \"pair_cap\": " << pair_cap << ",\n"
           << "  \"mem_mb\": {\"logical_asset\": " << (asset_log / 1e6) << ", \"vk_alloc_asset\": " << (asset_alc / 1e6)
           << ", \"prep_out\": " << (prep_out_alc / 1e6) << ", \"sort_scratch\": " << (sort_alc / 1e6)
           << ", \"fb\": " << (fb_alc / 1e6) << ", \"peak_total\": " << (peak_alc / 1e6) << "},\n"
           << "  \"fps_p50\": " << fps_p50 << ", \"fps_mean\": " << fps_mean << ",\n"
           << "  \"stages_ms\": {\n";
        jst("preprocess", s_prep, true);
        jst("scan_bin",   s_scan, true);
        jst("radix_sort", s_sort, true);
        jst("tile_ranges",s_rng,  true);
        jst("rasterize",  s_rast, true);
        jst("total",      s_tot,  false);
        jf << "  }\n}\n";
    }

    // Cleanup
    vkDestroyQueryPool(dev, qp, nullptr);
    vkDestroyDescriptorPool(dev, dp, nullptr);
    destroy_comp_pipe(dev, p_prep); destroy_comp_pipe(dev, p_sblk); destroy_comp_pipe(dev, p_ssum);
    destroy_comp_pipe(dev, p_sadd); destroy_comp_pipe(dev, p_emit); destroy_comp_pipe(dev, p_rhist);
    destroy_comp_pipe(dev, p_rpref); destroy_comp_pipe(dev, p_rdigt); destroy_comp_pipe(dev, p_rscat);
    destroy_comp_pipe(dev, p_trng); destroy_comp_pipe(dev, p_rast);
    destroy_tex(dev, img_out);
    destroy_buf(dev, b_trng); destroy_buf(dev, b_doff); destroy_buf(dev, b_dtot); destroy_buf(dev, b_hist);
    destroy_buf(dev, b_vals_b); destroy_buf(dev, b_vals_a); destroy_buf(dev, b_keys_b); destroy_buf(dev, b_keys_a);
    for (auto& ub : b_ubos) destroy_buf(dev, ub);
    destroy_buf(dev, b_ind); destroy_buf(dev, b_bsums); destroy_buf(dev, b_toff); destroy_buf(dev, b_trect); destroy_buf(dev, b_tcnt); destroy_buf(dev, b_out);
    destroy_tex(dev, t_core); destroy_tex(dev, t_sh1); destroy_tex(dev, t_sh2); destroy_tex(dev, t_sh3);
    destroy_buf(dev, b_ssbo2); destroy_buf(dev, b_ssbo1); destroy_buf(dev, b_ssbo0);
    vkDestroySampler(dev, sampler, nullptr);
    vkDestroyCommandPool(dev, cmdp, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    return 0;
}

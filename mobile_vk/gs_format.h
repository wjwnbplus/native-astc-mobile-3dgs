#pragma once
#include <cstdint>
#include <cstddef>

// Shared binary header between p04_export_vk_packs.py and C++ gs_vk_bench (exact 4096 bytes!)
struct CamInfo {
    float fx, fy, cx, cy;
    float R_w2c[9];
    float t_w2c[3];
    float cam_center[3];
    float _pad;
};
static_assert(sizeof(CamInfo) == 80, "CamInfo must be 80 bytes");

struct GoldenSplat {
    uint32_t idx;
    float pos[3];
    float scale[3];
    float rot[4];
    float opa;
    float sh_rgb[3];
    float mean2d[2];
    float conic[3];
    uint32_t visible;
    float _pad[3];
};
static_assert(sizeof(GoldenSplat) == 96, "GoldenSplat must be 96 bytes");

struct GSHeader {
    char     magic[8];        // "GSVKPK01"
    uint32_t layout_id;       // 0=FP16, 1=HYB_U8, 2=COL4_GU8, 3=SCL4_QU8, 4=FULL4
    uint32_t S;
    uint32_t N;
    uint32_t out_w, out_h;
    uint32_t n_core_layers;
    uint32_t n_sh1_layers;
    uint32_t n_sh2_layers;
    uint32_t n_sh3_layers;
    uint32_t n_vis_ids;
    uint32_t n_cams;
    uint32_t n_golden;

    float dc_lo[3], dc_hi[3];
    float op_lo, op_hi;
    float sc_lo[3], sc_hi[3];
    float q_lo[3], q_hi[3];
    float sh_lo[15][3];
    float sh_hi[15][3];

    uint64_t ssbo0_off, ssbo0_bytes;
    uint64_t ssbo1_off, ssbo1_bytes;
    uint64_t ssbo2_off, ssbo2_bytes;
    uint64_t core_off,  core_bytes;
    uint64_t sh1_off,   sh1_bytes;
    uint64_t sh2_off,   sh2_bytes;
    uint64_t sh3_off,   sh3_bytes;
    uint64_t vis_off,   vis_bytes;
    uint64_t gold_off,  gold_bytes;

    uint32_t core_layer_bytes;
    uint32_t sh1_layer_bytes;
    uint32_t sh2_layer_bytes;
    uint32_t sh3_layer_bytes;

    CamInfo cams[8];
    uint8_t _pad[4096 - 1296];
};
static_assert(offsetof(GSHeader, ssbo0_off) == 496, "GSHeader ssbo0_off offset mismatch");
static_assert(sizeof(GSHeader) == 4096, "GSHeader must be 4096 bytes");

inline const char* layout_name(uint32_t id) {
    switch (id) {
        case 0: return "P0_FP16_SSBO";
        case 1: return "P1_HybridU8_18.3B";
        case 2: return "P2_ColASTC4_GeomU8_16.3B";
        case 3: return "P3_Scl4_QU8_14.3B";
        case 4: return "P4_FullASTC4_13.3B";
        default: return "UNKNOWN";
    }
}

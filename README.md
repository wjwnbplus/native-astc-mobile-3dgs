# Native ASTC for Mobile 3D Gaussian Splatting: Attribute Layouts, Runtime Peak Memory, and End-to-End Frame Time

**Jiawen Wan**  
Southern University of Science and Technology  
`12433366@mail.sustech.edu.cn`

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(8%20pages)-b31b1b.svg)](paper/native_astc_mobile_3dgs.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
<!-- Replace with your minted Zenodo DOI badge after publishing on Zenodo -->
<!-- [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX) -->

---

## Overview

This repository contains the technical preprint, verified mobile Vulkan compute renderer (`mobile_vk`), shader sources, and raw device measurements for our study on **hardware-compressed native ASTC residency for mobile 3D Gaussian Splatting (3DGS)** on an **Arm Mali-G1-Ultra MC12** GPU (iQOO 15T / Dimensity 9500).

### Key Findings

1. **ASTC 5×5 Dual-Plane 96-bit Weight Budget Wall (312,528 Audited Blocks):**  
   Under the Khronos Data Format Specification 1.4.0 (§23.10, §23.23), integer-sequence weight encoding is capped at 96 bits per 128-bit block. Full-grid dual-plane `4×4` fits 8 weight levels (`32` weights), whereas full-grid dual-plane `5×5` (`50` weights) needs `100` bits even for 4 levels and therefore admits at most 3 levels (`80` bits). On Truck (`896²`, medium preset), dual-plane usage drops from **97.1%** (`4×4`) to **41.4%** (`5×5`), while reduced spatial weight grids rise from **1.0%** to **45.9%**.

2. **Isolated vs. End-to-End Mobile Trade-offs (Equal Points):**  
   In synchronized headless Vulkan runs on Mali-G1-Ultra MC12, native **P3 (`≈14.34 B/splat`)** reduces accounted peak memory by **53.5–55.7%** and speeds up end-to-end rendering by **1.08–1.11×** versus same-codeword `RGBA16F` expansion—with **16/16 byte-identical RGB8 views** across Truck and DrJohnson. Compared to compact **P1 (`≈18.34 B/splat`)**, however, P3 saves only **3.4–3.8%** total footprint because `Sort + Ranges + Rasterize` consume **82–83%** of frame time and working buffers + framebuffer occupy **84–88%** of peak memory.

3. **Working-Set Reversal under Near-Equal Allocated Assets:**  
   In our Vulkan design, each additional Gaussian adds **60 bytes** of projected (`48 B`) and indexing (`12 B`) storage before pair buffers. Reinvesting P3's asset savings into **28.4–30.6% more points** under near-equal allocated asset budgets increases accounted peak memory by **+16.7–19.0%**, mean frame time by **+8.5–16.0%**, and pooled 8-view P95 GPU time by **+10.7–18.0%** versus P1.

---

## Visual Summary

### End-to-End Trade-offs: Equal Points vs. Near-Equal Allocated Assets
![Native ASTC Layouts on Mali-G1-Ultra MC12](assets/fig1_teaser_tradeoffs.png)

### System-Level Bottleneck Breakdown
![System-Level Bottleneck Analysis](assets/fig2_fullframe_breakdown.png)

### Four-Scene STE Quality & 312,528-Block ASTC Header Audit
![Four-Scene Quality and ASTC Header Audit](assets/fig3_4scene_and_headers.png)

---

## Synchronized Mobile Results Summary (iQOO 15T / Mali-G1-Ultra MC12)

All 26 evaluated mobile configurations passed **208 per-view diagnostic checks** outside timed loops: continuous 8-view batch vs. single-view `RGBA8` equality, full CPU `std::stable_sort` `(key, id)` verification, exact `tile_ranges` reconstruction, and unclamped pair-count assertions.

| Scene / Regime | Comparison | Accounted Peak Memory | Mean Frame Time | Pooled 8-View P95 |
|---|---|---:|---:|---:|
| **Truck** (Equal Points, `896²`) | P3 Native vs. P3 Exp-FP16 | **96.5 vs. 207.8 MB (−53.5%)** | 24.55 vs. 27.37 ms (**1.11×**) | 26.14 vs. 29.08 ms |
| **DrJohnson** (Equal Points, `1200²`) | P3 Native vs. P3 Exp-FP16 | **158.7 vs. 358.3 MB (−55.7%)** | 30.35 vs. 32.81 ms (**1.08×**) | 40.96 vs. 44.68 ms |
| **Truck** (Near-Equal Assets, STE) | P3 (`1024²`) vs. P1 (`896²`) | **119.4 vs. 100.3 MB (+19.0%)** | 28.97 vs. 24.97 ms (**+16.0%**) | 31.22 vs. 26.46 ms (**+18.0%**) |
| **DrJohnson** (Near-Equal Assets, STE) | P3 (`1360²`) vs. P1 (`1200²`) | **193.9 vs. 166.2 MB (+16.7%)** | 34.10 vs. 31.41 ms (**+8.5%**) | 46.85 vs. 42.33 ms (**+10.7%**) |

---

## Repository Structure

```text
.
├─ paper/
│  ├─ native_astc_mobile_3dgs.pdf      # Final 8-page verified preprint PDF
│  ├─ main.tex / references.bib / main.bbl
│  └─ figures/                         # Vector PDF figures (Figs. 1–3)
├─ assets/                             # PNG previews for README
├─ mobile_vk/
│  ├─ gs_format.h                      # .gspk binary container specification
│  ├─ gs_vk_render.cpp                 # End-to-end headless Vulkan compute renderer (with sync & CPU-sort diagnostics)
│  ├─ gs_vk_bench.cpp                  # Isolated preprocessing & gather microbenchmark
│  ├─ vk_probe.cpp                     # Device / ASTC format capability probe
│  └─ shaders/                         # 14 GLSL compute shaders (preprocessing, scan, LSD radix sort, ranges, 16x16 rasterize)
└─ results/
   ├─ summary_clean_iqoo15t.json       # Raw 3-round interleaved benchmark summary (78 runs)
   ├─ diag_summary_208views.json       # 208 per-view pair counts and RGB8 SHA-256 digests
   └─ p05_4scene_complete.json         # 4-scene STE metrics + 312,528-block ASTC header census
```

---

## Building `mobile_vk` for Android (ARM64 / Vulkan)

### 1. Compile GLSL Compute Shaders (requires `glslc` from Vulkan SDK)
Compile `mobile_vk/shaders/render/*.comp` to SPIR-V (5 compile-time `LAYOUT_ID=0..4` variants for `r_preprocess.comp`, yielding 15 render modules in total), plus `expand_astc.comp` for same-codeword expansion controls.

### 2. Cross-Compile the Renderer (Android NDK r23b+)
```bash
$NDK/toolchains/llvm/prebuilt/<host>/bin/clang++ \
  --target=aarch64-linux-android28 -std=c++17 -O3 -static-libstdc++ \
  -Imobile_vk mobile_vk/gs_vk_render.cpp -lvulkan -o render
```

### 3. Run Headless Verification & Benchmarks via ADB
```bash
adb push render spv_render spv <scene_pack.gspk> /data/local/tmp/gs_vk/
adb shell "cd /data/local/tmp/gs_vk && chmod 755 render && \
  ./render <scene_pack.gspk> spv_render spv --mode native --all-cams \
  --preheat-ms 700 --warmup 8 --iters 32 --json out.json"
```

Pass `--cam <0..7> --dump-ppm out.ppm` to enable the full per-view diagnostic pass (continuous 8-view batch vs. single-view `RGBA8` check + CPU `std::stable_sort` key/ID/range verification).

---

## Citation

```bibtex
@misc{wan2026nativeastc3dgs,
  title  = {Native ASTC for Mobile 3D Gaussian Splatting: Attribute Layouts, Runtime Peak Memory, and End-to-End Frame Time},
  author = {Wan, Jiawen},
  year   = {2026},
  note   = {Technical Preprint, Southern University of Science and Technology}
}
```

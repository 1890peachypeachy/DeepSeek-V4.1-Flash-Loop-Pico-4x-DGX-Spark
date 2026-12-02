#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "model/config.h"

namespace model::detail {

using bf16 = __nv_bfloat16;

struct LoopEntry {
  float *gs = nullptr, *gm = nullptr;  // [kHc, kDim]
  float *a = nullptr;                   // [2 * kDim, entry_rank]
  float *b = nullptr;                   // [entry_rank, kDim]
  bool is_zero = true;
};

struct LoopLayer {
  // Decode + prefill weights on device (FP32)
  float *wqa_A = nullptr, *wqa_B_shard = nullptr, *wqa_B_full = nullptr;
  float *wkv_A = nullptr, *wkv_B_shard = nullptr, *wkv_B_full = nullptr;
  float *wqb_A = nullptr, *wqb_B_shard = nullptr;
  float *woa_A_2g = nullptr, *woa_B_2g = nullptr;  // [2, 4096, r], [2, r, 1024]
  float *wob_A_shard = nullptr, *wob_B = nullptr;
  float *sh1_A = nullptr, *sh1_B_shard = nullptr;
  float *sh3_A = nullptr, *sh3_B_shard = nullptr;
  float *sh2_A_shard = nullptr, *sh2_B = nullptr;
};

struct LoopConfig {
  bool enabled = false;
  int depth = 1;          // 1 = stock, 2+ = looped
  float omega = 0.0f;     // LoopCD-Hidden weight
  int zero = 0;           // 0=off, 1=zero gates & LoRA B (exercises LoRA kernels), 2=zero gates & bypass LoRA kernels (bit-exact control)
  std::string bin_path;
};

// Parse DSGB10_LOOP_* env vars without loading weights yet (safe before device buffer init).
LoopConfig parse_loop_env();

struct LoopState {
  LoopConfig cfg;
  int core_start = kCoreStart;
  int core_end = kCoreEnd;
  int trained_passes = 3;
  int entry_rank = 128;
  int lora_rank = 16;
  float lora_scale = 2.0f;

  std::vector<LoopEntry> entries;  // size = max(0, trained_passes - 1); index (pass - 1) for pass >= 1
  std::vector<LoopLayer> layers;   // size = 16 for layers 24..39

  // Pre-allocated decode/graph-capture scratch (sized for kMaxRows = 128)
  bf16 *anchor_x = nullptr, *prev_x = nullptr;       // [kMaxRows, kHcDim]
  float *anchor_pm = nullptr;                        // [kMaxRows, kHc]
  float *entry_pair = nullptr;                       // [kMaxRows * kHc, 2 * kDim]
  float *entry_sscale = nullptr;                     // [kMaxRows * kHc]
  float *entry_part = nullptr;                       // [kMaxRows * kHc * 16 * 128]
  float *entry_mid = nullptr;                        // [kMaxRows * kHc, 128]
  float *lora_mid = nullptr;                         // [kMaxRows * 32]
  float *lora_mid2 = nullptr;                        // [kMaxRows * 16]
  bf16 *qr_bf16 = nullptr;                           // [kMaxRows, kQLora]
  bf16 *z_bf16 = nullptr;                            // [kMaxRows, kOPart]
  bf16 *sh1 = nullptr, *sh3 = nullptr;               // [kMaxRows, kInterPart]
  bf16 *sh_act = nullptr, *sh_out = nullptr;         // [kMaxRows, kInterPart], [kMaxRows, kDim]
  uint8_t *sh_q = nullptr, *sh_s = nullptr;          // [kMaxRows, kInterPart], [kMaxRows, kInterPart/32]

  void load(const LoopConfig& c, int rank);

  const LoopEntry& entry_for_pass(int pass) const {
    int idx = std::min(pass - 1, (int)entries.size() - 1);
    return entries[idx];
  }
  const LoopLayer* layer_for(int L, int pass) const {
    if (!cfg.enabled || cfg.depth < 2 || cfg.zero >= 2) return nullptr;
    if (L >= core_start && L < core_end) return pass >= 1 ? &layers[L - core_start] : nullptr;
    if (L >= core_end && L < kLayers) return &layers[L - core_start];
    return nullptr;
  }
};

void loop_entry_apply(const bf16* anchor, const bf16* s, const LoopEntry& e, int entry_rank, bf16* out, int R,
                      float* pair_ws, float* sscale_ws, float* part_ws, float* mid_ws, cudaStream_t st);

void loop_cd_hidden(const bf16* final_x, const bf16* ref_x, float omega, bf16* out, int R, cudaStream_t st);

void lora_project_a(const bf16* x, const float* A, float* mid, int R, int in_dim, int rank, cudaStream_t st);
void lora_add_b_bf16(const float* mid, const float* B, float scale, bf16* out, int R, int out_dim, int rank,
                     cudaStream_t st);
void lora_add_bf16(const bf16* x, const float* A, const float* B, float scale, bf16* out, float* mid_ws, int R,
                   int in_dim, int out_dim, int rank, cudaStream_t st);
void lora_add_woa_grouped(const bf16* o, const float* A_2g, const float* B_2g, float scale, bf16* z, float* mid_ws,
                          int R, int rank, cudaStream_t st);

// Sum 4 rank FP32 partials `src[k * q_stride * rank + r * rank + j]` -> project B[rank, out_dim] -> add bf16 delta into out[n, out_dim].
void lora_sum4_add_b_bf16(int self_rank, const float* src_self, const float* src_a2a, int q_stride, const float* B,
                          float scale, bf16* out, int n, int out_dim, int rank, cudaStream_t st);

// Clamped SwiGLU (up in [-10, 10], gt <= 10) matching dsk::swiglu -> writes bf16 act and calls dsk::act_quant.
void loop_swiglu_quant(const bf16* h1, const bf16* h3, int R, int inter, bf16* act_bf16, uint8_t* hq, uint8_t* hs,
                       cudaStream_t st);

void loop_add_bf16_to_f32(const bf16* src, float* dst, int count, cudaStream_t st);

}  // namespace model::detail

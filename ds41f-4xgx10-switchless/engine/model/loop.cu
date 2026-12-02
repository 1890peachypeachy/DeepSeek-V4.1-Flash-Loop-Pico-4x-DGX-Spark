#include "model/loop.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "common/check.h"
#include "kernels/dsk.h"

namespace model::detail {

namespace {

template <class T>
T* dalloc_local(size_t n) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
  CUDA_CHECK(cudaStreamSynchronize(0));
  return static_cast<T*>(p);
}

template <class T>
T* dupload(const T* h, size_t n) {
  T* d = dalloc_local<T>(n);
  CUDA_CHECK(cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}

struct BinHeader {
  uint32_t magic;
  int32_t version;
  int32_t core_start;
  int32_t core_end;
  int32_t passes;
  int32_t hidden;
  int32_t hc_mult;
  int32_t entry_rank;
  int32_t lora_rank;
  int32_t n_layers;
  int32_t reserved;
  float lora_scale;
};
static_assert(sizeof(BinHeader) == 48, "BinHeader size");

constexpr float kEntryEps = 1e-6f;
constexpr int kEntrySlices = 16;

__device__ __forceinline__ float block_sum_256(float v) {
  __shared__ float s[8];
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int tid = threadIdx.x;
  if ((tid & 31) == 0) s[tid >> 5] = v;
  __syncthreads();
  float tot = 0.f;
  if (tid < 8) tot = s[tid];
  if (tid < 32) {
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (tid == 0) s[0] = tot;
  }
  __syncthreads();
  return s[0];
}

__global__ void k_entry_prep(const bf16* __restrict__ anchor, const bf16* __restrict__ s,
                             float* __restrict__ pair, float* __restrict__ sscale, int R) {
  const int row_hc = blockIdx.x;
  if (row_hc >= R * kHc) return;
  const int tid = threadIdx.x;
  const size_t base = (size_t)row_hc * kDim;

  float saf2 = 0.f, ssf2 = 0.f;
  for (int c = tid; c < kDim; c += 256) {
    const float af = __bfloat162float(anchor[base + c]);
    const float sf = __bfloat162float(s[base + c]);
    saf2 += af * af;
    ssf2 += sf * sf;
  }
  const float rms_af = sqrtf(block_sum_256(saf2) / (float)kDim + kEntryEps);
  const float rms_sf = sqrtf(block_sum_256(ssf2) / (float)kDim + kEntryEps);

  float sns2 = 0.f;
  const size_t pbase = (size_t)row_hc * (2 * kDim);
  for (int c = tid; c < kDim; c += 256) {
    const float af = __bfloat162float(anchor[base + c]);
    const float sf = __bfloat162float(s[base + c]);
    const float ns = sf / rms_sf;
    const float na = af / rms_af;
    pair[pbase + c] = ns;
    pair[pbase + kDim + c] = na;
    sns2 += ns * ns;
  }
  const float rms_ns = sqrtf(block_sum_256(sns2) / (float)kDim + kEntryEps);
  if (tid == 0) sscale[row_hc] = rms_af / rms_ns;
}

__global__ void k_entry_a_part(const float* __restrict__ pair, const float* __restrict__ a,
                               float* __restrict__ part, int M, int r_dim) {
  const int m = blockIdx.x;
  const int sl = blockIdx.y;
  const int r = threadIdx.x;
  if (m >= M || r >= r_dim) return;
  constexpr int K = 2 * kDim;
  const int k0 = (K * sl) / kEntrySlices;
  const int k1 = (K * (sl + 1)) / kEntrySlices;
  const float* p = pair + (size_t)m * K;
  float acc = 0.f;
  for (int k = k0; k < k1; ++k) acc += p[k] * a[(size_t)k * r_dim + r];
  part[((size_t)m * kEntrySlices + sl) * r_dim + r] = acc;
}

__global__ void k_entry_a_reduce(const float* __restrict__ part, float* __restrict__ mid, int M, int r_dim) {
  const int m = blockIdx.x;
  const int r = threadIdx.x;
  if (m >= M || r >= r_dim) return;
  float acc = 0.f;
#pragma unroll
  for (int sl = 0; sl < kEntrySlices; ++sl) acc += part[((size_t)m * kEntrySlices + sl) * r_dim + r];
  mid[(size_t)m * r_dim + r] = acc;
}

__global__ void k_entry_finish(const bf16* __restrict__ anchor, const float* __restrict__ pair,
                               const float* __restrict__ sscale, const float* __restrict__ mid,
                               const float* __restrict__ b, const float* __restrict__ gs,
                               const float* __restrict__ gm, bf16* __restrict__ out, int R, int r_dim) {
  const int row_hc = blockIdx.x;
  const int col = blockIdx.y * 256 + threadIdx.x;
  if (row_hc >= R * kHc) return;
  const int hc = row_hc % kHc;

  __shared__ float smid[256];
  if (threadIdx.x < r_dim) smid[threadIdx.x] = mid[(size_t)row_hc * r_dim + threadIdx.x];
  __syncthreads();
  if (col >= kDim) return;

  float delta = 0.f;
  for (int j = 0; j < r_dim; ++j) delta += smid[j] * b[(size_t)j * kDim + col];

  const size_t base = (size_t)row_hc * kDim + col;
  const float af = __bfloat162float(anchor[base]);
  const float ns = pair[(size_t)row_hc * (2 * kDim) + col];
  const float s_hat = ns * sscale[row_hc];
  const float gsv = tanhf(gs[(size_t)hc * kDim + col]);
  const float gmv = gm[(size_t)hc * kDim + col];
  out[base] = __float2bfloat16_rn(af + gsv * (s_hat - af) + gmv * delta);
}

__global__ void k_loop_cd(const bf16* __restrict__ final_x, const bf16* __restrict__ ref_x, float omega,
                          bf16* __restrict__ out, int R) {
  const int row_hc = blockIdx.x;
  if (row_hc >= R * kHc) return;
  const int tid = threadIdx.x;
  const size_t base = (size_t)row_hc * kDim;

  float sm2 = 0.f, sp2 = 0.f;
  for (int c = tid; c < kDim; c += 256) {
    const float mf = __bfloat162float(final_x[base + c]);
    const float rf = __bfloat162float(ref_x[base + c]);
    const float pushed = mf + omega * (mf - rf);
    sm2 += mf * mf;
    sp2 += pushed * pushed;
  }
  const float rms_m = sqrtf(block_sum_256(sm2) / (float)kDim + kEntryEps);
  const float rms_p = sqrtf(block_sum_256(sp2) / (float)kDim + kEntryEps);
  const float scale = rms_m / rms_p;

  for (int c = tid; c < kDim; c += 256) {
    const float mf = __bfloat162float(final_x[base + c]);
    const float rf = __bfloat162float(ref_x[base + c]);
    const float pushed = mf + omega * (mf - rf);
    out[base + c] = __float2bfloat16_rn(pushed * scale);
  }
}

// Each block has 256 threads = 16 k-workers x 16 rank lanes (rank <= 16).
__global__ void k_lora_a(const bf16* __restrict__ x, const float* __restrict__ A, float* __restrict__ mid, int R,
                         int in_dim, int rank) {
  const int row = blockIdx.x;
  if (row >= R) return;
  const int tid = threadIdx.x;
  const int kw = tid >> 4;   // 0..15
  const int j = tid & 15;    // 0..15
  __shared__ float sm[16][16];

  float acc = 0.f;
  if (j < rank) {
    const bf16* xr = x + (size_t)row * in_dim;
    for (int k = kw; k < in_dim; k += 16) {
      acc += __bfloat162float(xr[k]) * A[(size_t)k * rank + j];
    }
  }
  sm[kw][j] = acc;
  __syncthreads();
  if (kw == 0 && j < rank) {
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 16; ++w) tot += sm[w][j];
    mid[(size_t)row * rank + j] = tot;
  }
}

__global__ void k_lora_add_b(const float* __restrict__ mid, const float* __restrict__ B, float scale,
                             bf16* __restrict__ out, int R, int out_dim, int rank) {
  const int row = blockIdx.y;
  const int col = blockIdx.x * 256 + threadIdx.x;
  if (row >= R) return;
  __shared__ float sm[32];
  if (threadIdx.x < rank) sm[threadIdx.x] = mid[(size_t)row * rank + threadIdx.x];
  __syncthreads();
  if (col >= out_dim) return;
  float z = 0.f;
  for (int j = 0; j < rank; ++j) z += sm[j] * B[(size_t)j * out_dim + col];
  const size_t idx = (size_t)row * out_dim + col;
  const bf16 d = __float2bfloat16_rn(z * scale);
  out[idx] = __float2bfloat16_rn(__bfloat162float(out[idx]) + __bfloat162float(d));
}

__global__ void k_lora_add_woa_a(const bf16* __restrict__ o, const float* __restrict__ A_2g, float* __restrict__ mid2,
                                 int R, int rank) {
  // blockIdx.x = row, blockIdx.y = g in {0, 1}
  const int row = blockIdx.x;
  const int g = blockIdx.y;
  if (row >= R || g >= 2) return;
  const int tid = threadIdx.x;
  const int kw = tid >> 4;
  const int j = tid & 15;
  __shared__ float sm[16][16];
  float acc = 0.f;
  if (j < rank) {
    const bf16* xr = o + (size_t)row * kQ + (size_t)g * kWoaK;
    const float* Ag = A_2g + (size_t)g * kWoaK * rank;
    for (int k = kw; k < kWoaK; k += 16) acc += __bfloat162float(xr[k]) * Ag[(size_t)k * rank + j];
  }
  sm[kw][j] = acc;
  __syncthreads();
  if (kw == 0 && j < rank) {
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 16; ++w) tot += sm[w][j];
    mid2[((size_t)row * 2 + g) * rank + j] = tot;
  }
}

__global__ void k_lora_add_woa_b(const float* __restrict__ mid2, const float* __restrict__ B_2g, float scale,
                                 bf16* __restrict__ z, int R, int rank) {
  const int row = blockIdx.y;
  const int col_local = blockIdx.x * 256 + threadIdx.x;  // 0..2047
  if (row >= R) return;
  __shared__ float sm[2][32];
  if (threadIdx.x < rank) {
    sm[0][threadIdx.x] = mid2[((size_t)row * 2 + 0) * rank + threadIdx.x];
    sm[1][threadIdx.x] = mid2[((size_t)row * 2 + 1) * rank + threadIdx.x];
  }
  __syncthreads();
  if (col_local >= kOPart) return;
  const int g = col_local / kOGroupRows;
  const int cg = col_local % kOGroupRows;
  const float* Bg = B_2g + (size_t)g * rank * kOGroupRows;
  float val = 0.f;
  for (int j = 0; j < rank; ++j) val += sm[g][j] * Bg[(size_t)j * kOGroupRows + cg];
  const size_t idx = (size_t)row * kOPart + col_local;
  const bf16 d = __float2bfloat16_rn(val * scale);
  z[idx] = __float2bfloat16_rn(__bfloat162float(z[idx]) + __bfloat162float(d));
}

__global__ void k_lora_sum4_add_b(int self_rank, const float* __restrict__ src_self, const float* __restrict__ src_a2a,
                                  int q_stride, const float* __restrict__ B, float scale, bf16* __restrict__ out,
                                  int n, int out_dim, int rank) {
  const int row = blockIdx.y;
  const int col = blockIdx.x * 256 + threadIdx.x;
  if (row >= n) return;
  __shared__ float sm[32];
  if (threadIdx.x < rank) {
    float s = 0.f;
    for (int k = 0; k < kRanks; ++k)
      s += (k == self_rank ? src_self[(size_t)row * rank + threadIdx.x]
                           : src_a2a[((size_t)k * q_stride + row) * rank + threadIdx.x]);
    sm[threadIdx.x] = s;
  }
  __syncthreads();
  if (col >= out_dim) return;
  float z = 0.f;
  for (int j = 0; j < rank; ++j) z += sm[j] * B[(size_t)j * out_dim + col];
  const size_t idx = (size_t)row * out_dim + col;
  const bf16 d = __float2bfloat16_rn(z * scale);
  out[idx] = __float2bfloat16_rn(__bfloat162float(out[idx]) + __bfloat162float(d));
}

__global__ void k_swiglu_bf16(const bf16* __restrict__ h1, const bf16* __restrict__ h3, bf16* __restrict__ out,
                              size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float gt = fminf(__bfloat162float(h1[i]), 10.f);
  float up = fminf(fmaxf(__bfloat162float(h3[i]), -10.f), 10.f);
  out[i] = __float2bfloat16_rn((gt / (1.f + expf(-gt))) * up);
}

__global__ void k_add_bf16_to_f32(const bf16* __restrict__ src, float* __restrict__ dst, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) dst[i] += __bfloat162float(src[i]);
}

}  // namespace

LoopConfig parse_loop_env() {
  LoopConfig c;
  if (const char* p = std::getenv("DSGB10_LOOP_BIN"); p && *p) {
    c.enabled = true;
    c.bin_path = p;
    c.depth = 2;
  }
  if (const char* d = std::getenv("DSGB10_LOOP_DEPTH"); d && *d) {
    c.depth = std::atoi(d);
    if (c.depth <= 1) c.enabled = false, c.depth = 1;
  }
  if (const char* w = std::getenv("DSGB10_LOOP_OMEGA"); w && *w) c.omega = std::strtof(w, nullptr);
  if (const char* z = std::getenv("DSGB10_LOOP_ZERO"); z && *z) c.zero = std::atoi(z);
  return c;
}

void LoopState::load(const LoopConfig& c, int rank) {
  cfg = c;
  if (!cfg.enabled) return;
  FILE* f = std::fopen(cfg.bin_path.c_str(), "rb");
  if (!f) die("loop: cannot open %s", cfg.bin_path.c_str());
  BinHeader h{};
  if (std::fread(&h, sizeof(h), 1, f) != 1 || h.magic != 0x504F4F4Cu || h.version != 1)
    die("loop: bad header in %s", cfg.bin_path.c_str());
  if (h.core_start != kCoreStart || h.core_end != kCoreEnd || h.hidden != kDim || h.hc_mult != kHc)
    die("loop: shape mismatch in %s", cfg.bin_path.c_str());
  if (h.lora_rank > 16) die("loop: lora_rank=%d > 16", h.lora_rank);
  core_start = h.core_start;
  core_end = h.core_end;
  trained_passes = h.passes;
  entry_rank = h.entry_rank;
  lora_rank = h.lora_rank;
  lora_scale = h.lora_scale;

  auto read_vec = [&](size_t count) {
    std::vector<float> v(count);
    if (std::fread(v.data(), sizeof(float), count, f) != count) die("loop: truncated read in %s", cfg.bin_path.c_str());
    return v;
  };
  auto slice_cols = [&](const std::vector<float>& src, int rows, int total_cols, int col0, int part_cols) {
    std::vector<float> dst((size_t)rows * part_cols);
    for (int r = 0; r < rows; ++r)
      std::memcpy(&dst[(size_t)r * part_cols], &src[(size_t)r * total_cols + col0], (size_t)part_cols * sizeof(float));
    return dst;
  };

  entries.resize(std::max(0, trained_passes - 1));
  for (int q = 0; q < (int)entries.size(); ++q) {
    auto gs = read_vec((size_t)kHc * kDim);
    auto gm = read_vec((size_t)kHc * kDim);
    auto a = read_vec((size_t)(2 * kDim) * entry_rank);
    auto b = read_vec((size_t)entry_rank * kDim);
    if (cfg.zero) {
      std::fill(gs.begin(), gs.end(), 0.f);
      std::fill(gm.begin(), gm.end(), 0.f);
      std::fill(b.begin(), b.end(), 0.f);
    }
    bool all_zero = true;
    for (float v : gs)
      if (v != 0.f) {
        all_zero = false;
        break;
      }
    if (all_zero)
      for (float v : gm)
        if (v != 0.f) {
          all_zero = false;
          break;
        }
    entries[q].is_zero = all_zero;
    entries[q].gs = dupload(gs.data(), gs.size());
    entries[q].gm = dupload(gm.data(), gm.size());
    entries[q].a = dupload(a.data(), a.size());
    entries[q].b = dupload(b.data(), b.size());
  }

  const int r = lora_rank;
  layers.resize(h.n_layers);
  for (int i = 0; i < h.n_layers; ++i) {
    LoopLayer& ll = layers[i];
    auto zero_if = [&](std::vector<float>& v) {
      if (cfg.zero) std::fill(v.begin(), v.end(), 0.f);
    };
    auto wqa_A = read_vec((size_t)kDim * r);
    auto wqa_B = read_vec((size_t)r * kQLora);
    zero_if(wqa_B);
    auto wqa_B_s = slice_cols(wqa_B, r, kQLora, rank * kQaPart, kQaPart);
    ll.wqa_A = dupload(wqa_A.data(), wqa_A.size());
    ll.wqa_B_full = dupload(wqa_B.data(), wqa_B.size());
    ll.wqa_B_shard = dupload(wqa_B_s.data(), wqa_B_s.size());

    auto wkv_A = read_vec((size_t)kDim * r);
    auto wkv_B = read_vec((size_t)r * kHead);
    zero_if(wkv_B);
    auto wkv_B_s = slice_cols(wkv_B, r, kHead, rank * kKvPart, kKvPart);
    ll.wkv_A = dupload(wkv_A.data(), wkv_A.size());
    ll.wkv_B_full = dupload(wkv_B.data(), wkv_B.size());
    ll.wkv_B_shard = dupload(wkv_B_s.data(), wkv_B_s.size());

    auto wqb_A = read_vec((size_t)kQLora * r);
    auto wqb_B = read_vec((size_t)r * (kRanks * kQ));
    zero_if(wqb_B);
    auto wqb_B_s = slice_cols(wqb_B, r, kRanks * kQ, rank * kQ, kQ);
    ll.wqb_A = dupload(wqb_A.data(), wqb_A.size());
    ll.wqb_B_shard = dupload(wqb_B_s.data(), wqb_B_s.size());

    auto woa_A = read_vec((size_t)8 * kWoaK * r);
    auto woa_B = read_vec((size_t)8 * r * kOGroupRows);
    zero_if(woa_B);
    const size_t ag_sz = (size_t)2 * kWoaK * r, bg_sz = (size_t)2 * r * kOGroupRows;
    ll.woa_A_2g = dupload(woa_A.data() + (size_t)rank * ag_sz, ag_sz);
    ll.woa_B_2g = dupload(woa_B.data() + (size_t)rank * bg_sz, bg_sz);

    auto wob_A = read_vec((size_t)(kRanks * kOPart) * r);
    auto wob_B = read_vec((size_t)r * kDim);
    zero_if(wob_B);
    ll.wob_A_shard = dupload(wob_A.data() + (size_t)(rank * kOPart) * r, (size_t)kOPart * r);
    ll.wob_B = dupload(wob_B.data(), wob_B.size());

    auto sh1_A = read_vec((size_t)kDim * r);
    auto sh1_B = read_vec((size_t)r * (kRanks * kInterPart));
    zero_if(sh1_B);
    auto sh1_B_s = slice_cols(sh1_B, r, kRanks * kInterPart, rank * kInterPart, kInterPart);
    ll.sh1_A = dupload(sh1_A.data(), sh1_A.size());
    ll.sh1_B_shard = dupload(sh1_B_s.data(), sh1_B_s.size());

    auto sh3_A = read_vec((size_t)kDim * r);
    auto sh3_B = read_vec((size_t)r * (kRanks * kInterPart));
    zero_if(sh3_B);
    auto sh3_B_s = slice_cols(sh3_B, r, kRanks * kInterPart, rank * kInterPart, kInterPart);
    ll.sh3_A = dupload(sh3_A.data(), sh3_A.size());
    ll.sh3_B_shard = dupload(sh3_B_s.data(), sh3_B_s.size());

    auto sh2_A = read_vec((size_t)(kRanks * kInterPart) * r);
    auto sh2_B = read_vec((size_t)r * kDim);
    zero_if(sh2_B);
    ll.sh2_A_shard = dupload(sh2_A.data() + (size_t)(rank * kInterPart) * r, (size_t)kInterPart * r);
    ll.sh2_B = dupload(sh2_B.data(), sh2_B.size());
  }
  std::fclose(f);

  anchor_x = dalloc_local<bf16>((size_t)kMaxRows * kHcDim);
  prev_x = dalloc_local<bf16>((size_t)kMaxRows * kHcDim);
  anchor_pm = dalloc_local<float>((size_t)kMaxRows * kHc);
  entry_pair = dalloc_local<float>((size_t)kMaxRows * kHc * 2 * kDim);
  entry_sscale = dalloc_local<float>((size_t)kMaxRows * kHc);
  entry_part = dalloc_local<float>((size_t)kMaxRows * kHc * kEntrySlices * entry_rank);
  entry_mid = dalloc_local<float>((size_t)kMaxRows * kHc * entry_rank);
  lora_mid = dalloc_local<float>((size_t)kMaxRows * 32);
  lora_mid2 = dalloc_local<float>((size_t)kMaxRows * 32);
  qr_bf16 = dalloc_local<bf16>((size_t)kMaxRows * kQLora);
  z_bf16 = dalloc_local<bf16>((size_t)kMaxRows * kOPart);
  sh1 = dalloc_local<bf16>((size_t)kMaxRows * kInterPart);
  sh3 = dalloc_local<bf16>((size_t)kMaxRows * kInterPart);
  sh_act = dalloc_local<bf16>((size_t)kMaxRows * kInterPart);
  sh_out = dalloc_local<bf16>((size_t)kMaxRows * kDim);
  sh_q = dalloc_local<uint8_t>((size_t)kMaxRows * kInterPart);
  sh_s = dalloc_local<uint8_t>((size_t)kMaxRows * (kInterPart / 32));

  if (rank == 0) {
    const int nrings = kLayers + (cfg.depth - 1) * kCoreLen;
    std::printf("loop: loaded %s (depth=%d, omega=%g, zero=%d, rings=%d, e_rank=%d, l_rank=%d, scale=%g)\n",
                cfg.bin_path.c_str(), cfg.depth, cfg.omega, (int)cfg.zero, nrings, entry_rank, lora_rank, lora_scale);
  }
}

void loop_entry_apply(const bf16* anchor, const bf16* s, const LoopEntry& e, int entry_rank, bf16* out, int R,
                      float* pair_ws, float* sscale_ws, float* part_ws, float* mid_ws, cudaStream_t st) {
  if (R <= 0) return;
  if (e.is_zero) {
    if (out != anchor)
      CUDA_CHECK(cudaMemcpyAsync(out, anchor, (size_t)R * kHcDim * sizeof(bf16), cudaMemcpyDeviceToDevice, st));
    return;
  }
  for (int r0 = 0; r0 < R; r0 += kMaxRows) {
    const int m = std::min(R - r0, kMaxRows);
    const size_t off = (size_t)r0 * kHcDim;
    k_entry_prep<<<m * kHc, 256, 0, st>>>(anchor + off, s + off, pair_ws, sscale_ws, m);
    k_entry_a_part<<<dim3(m * kHc, kEntrySlices), entry_rank, 0, st>>>(pair_ws, e.a, part_ws, m * kHc, entry_rank);
    k_entry_a_reduce<<<m * kHc, entry_rank, 0, st>>>(part_ws, mid_ws, m * kHc, entry_rank);
    k_entry_finish<<<dim3(m * kHc, kDim / 256), 256, 0, st>>>(anchor + off, pair_ws, sscale_ws, mid_ws, e.b, e.gs,
                                                              e.gm, out + off, m, entry_rank);
  }
}

void loop_cd_hidden(const bf16* final_x, const bf16* ref_x, float omega, bf16* out, int R, cudaStream_t st) {
  if (R <= 0 || omega == 0.f) return;
  k_loop_cd<<<R * kHc, 256, 0, st>>>(final_x, ref_x, omega, out, R);
}

void lora_project_a(const bf16* x, const float* A, float* mid, int R, int in_dim, int rank, cudaStream_t st) {
  if (R <= 0) return;
  k_lora_a<<<R, 256, 0, st>>>(x, A, mid, R, in_dim, rank);
}

void lora_add_b_bf16(const float* mid, const float* B, float scale, bf16* out, int R, int out_dim, int rank,
                     cudaStream_t st) {
  if (R <= 0) return;
  k_lora_add_b<<<dim3((out_dim + 255) / 256, R), 256, 0, st>>>(mid, B, scale, out, R, out_dim, rank);
}

void lora_add_bf16(const bf16* x, const float* A, const float* B, float scale, bf16* out, float* mid_ws, int R,
                   int in_dim, int out_dim, int rank, cudaStream_t st) {
  if (R <= 0) return;
  lora_project_a(x, A, mid_ws, R, in_dim, rank, st);
  lora_add_b_bf16(mid_ws, B, scale, out, R, out_dim, rank, st);
}

void lora_add_woa_grouped(const bf16* o, const float* A_2g, const float* B_2g, float scale, bf16* z, float* mid_ws,
                          int R, int rank, cudaStream_t st) {
  if (R <= 0) return;
  k_lora_add_woa_a<<<dim3(R, 2), 256, 0, st>>>(o, A_2g, mid_ws, R, rank);
  k_lora_add_woa_b<<<dim3((kOPart + 255) / 256, R), 256, 0, st>>>(mid_ws, B_2g, scale, z, R, rank);
}

void lora_sum4_add_b_bf16(int self_rank, const float* src_self, const float* src_a2a, int q_stride, const float* B,
                          float scale, bf16* out, int n, int out_dim, int rank, cudaStream_t st) {
  if (n <= 0) return;
  k_lora_sum4_add_b<<<dim3((out_dim + 255) / 256, n), 256, 0, st>>>(self_rank, src_self, src_a2a, q_stride, B, scale,
                                                                    out, n, out_dim, rank);
}

void loop_swiglu_quant(const bf16* h1, const bf16* h3, int R, int inter, bf16* act_bf16, uint8_t* hq, uint8_t* hs,
                       cudaStream_t st) {
  if (R <= 0) return;
  const size_t n = (size_t)R * inter;
  k_swiglu_bf16<<<(n + 255) / 256, 256, 0, st>>>(h1, h3, act_bf16, n);
  dsk::act_quant(act_bf16, R, inter, hq, hs, st);
}

void loop_add_bf16_to_f32(const bf16* src, float* dst, int count, cudaStream_t st) {
  if (count <= 0) return;
  k_add_bf16_to_f32<<<(count + 255) / 256, 256, 0, st>>>(src, dst, count);
}

}  // namespace model::detail

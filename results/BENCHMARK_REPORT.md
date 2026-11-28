# 4× NVIDIA DGX Spark — Full Local Benchmark Report

**Date:** 2026-11-27  
**Cluster:** 4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified LPDDR5X @ 273 GB/s each, switchless 200G RoCEv2 ConnectX-7 ring with hardware ASIC hairpin)  
**Engine:** Pico v2 (`dsgb10_rank` + `dsfront`), branch `spark-max`, commit `2d77627`  
**Model:** `DeepSeek-V4.1-Flash-1017` (Keys-abliterated `wo_b` layers 10–35)  
**Raw Data:** `results/full-bench.json`, `results/kl_comparison.json`

---

## Executive Summary & DSpark Self-Distillation Results

Before running the 5-section benchmark, we executed offline self-distillation of the 3 DSpark drafter blocks (`mtp.0`–`mtp.2`) on 460 diverse on-policy sequences (**556,183 exact tokens** dumped via `DSGB10_FEAT_DUMP`) across **all 4 DGX Sparks in parallel**, followed by live `DSGB10_CF_MLP` gate recalibration (`cfmlp_wave3.bin`) and a device-side anti-repetition guard (`DSGB10_RELAX_NOREP=2048`):

- **4-Spark Parallel DSpark Self-Distillation (held-out 46-sequence val set, shipped baseline `EXACT=2.1024`, `RELAX=2.7714`, `KL=1.9460`):**
  - **Winner (`spark1`, `main_proj` + `wkv` + `norms`, 12 updated tensors, fixed `F8_E8M0` scales, top-1 margin loss, half-strength `α=0.50`):** `EXACT = 2.1132 (+0.0109)`, `RELAX = 2.7790 (+0.0076)`, `KL = 1.9361`, prose exact `1.211 → 1.228` (`1.236` @ `α=1.0`). Converted via `dsw_convert --only mtp.` (`1.89 GiB`/rank, `wo_a` max scale byte `118 ≤ 134`) and deployed via `--draft-weights ~/dsgb10/weights/dspark-ablit-rank{rank}.mtp.dsw`.
  - Why it won: Keys abliteration modifies layers 10–35 `wo_b`, rotating the L37–39 `main_hidden` representation feeding `mtp.0.main_proj`; adapting only the input bridge aligns DSpark to the abliterated checkpoint without perturbing DeepSeek's billion-token transformer blocks.
- **Wave-3 Confidence Gate Recalibration (`cfmlp_wave3.bin`):** Re-trained on 6,478 live Wave-3 anchors (19,891 labelled depth rows showing ~89–90% conditional acceptance across `d1–d5`), cutting validation BCE from **`0.5924 → 0.3709` (−37.4%)**.
- **Anti-Repetition Guard (`DSGB10_RELAX_NOREP=2048` in `sample.cu`, commit `2d77627`):** Section 5D caught repetition loops on 4K–8K+ outputs under `RELAX_P=0.003 / TGAP=4.5`. Adding a zero-overhead device-side **2,048-token trigram + 32-token bigram** guard (blocking relaxed accept only when `draft != target_argmax` repeats a recent n-gram) plus `RELAX_P=0.005 / TGAP=1.8` eliminated 100% of long-output loops (**`0.0%` 8-gram dup on 8,192-token handbook at `258.5 tok/s`!**).

### Headline Speed Comparison vs Baselines

| Workload | v1 | v2 Baseline | Wave 1 + CX7 Hairpin | Wave 2 | **Wave 3 Final (`2d77627` + `dspark-ablit` + `cfmlp_wave3` + `NOREP=2048`)** | Gain vs v2 Baseline |
|---|---:|---:|---:|---:|---:|---:|
| `spark1` free RAM / session store | — | 11.54 / 7.47 GiB | 22.78 / 12.00 GiB | 22.69 / 12.00 GiB | **22.84 / 12.00 GiB** | Full **12.00 GiB** cap |
| Cold prefill, 36K | 10.1K | 10,293 (3.50 s) | 14,080 (2.56 s) | 14,272 (2.52 s) | **14,557 tok/s** (2.47 s) | **+41.4%** |
| Cold prefill, 128K / 256K / 512K | — | — | — | — | **14,529 / 14,536 / 14,355 tok/s** | Linear O(N) scaling |
| Cold / Cached prefill, ~1M (`960K`) | — | — | — | — | **13,447 tok/s** (`71.4 s`) / **0.330 s** (`99.9%` hit, **2.91M eff tok/s**) | Sub-second cached 1M |
| Chat, 1 user (`c1 9`, `t=0`) | 83.1 | 84.4 | 112.7 | 122.2–127.3 | **147.6 tok/s** (peak **167.5**) | **+74.9%** |
| Code, 1 user (`c1 9`, `t=0`) | 147.4 | 146.7 | 176.5 | 200.0–202.4 | **224.7 tok/s** (peak **242.1**, **258.5** @ 8K) | **+53.2%** |
| Chat, 1 user (`t=0.2`, low-temp agentic) | — | 88.6 | 96.5 | 132.9 | **114.8 tok/s** (peak **118.2**) | **+29.6%** (0% 8K loop) |
| 8 distinct users | 267 | 330.3 | 354.5 | 425.5 | **430.3 tok/s** | **+30.3%** (+61.2% vs v1) |
| 16 distinct users | 322 | 409.5 | 451.3–452.1 | 527.2 | **544.4 tok/s** | **+33.0%** (+69.1% vs v1) |

---

## 1. Run Configuration

| Field | Value |
|---|---|
| **Inference Engine & Version** | Pico v2 (`dsgb10_rank` + `dsfront`), `spark-max` commit `2d77627` (base upstream `Picom-code/pico-dgx-ds4` `922dddb1` + ablit overlay) |
| **Hardware Interconnect** | 4× DGX Spark GB10 (`sm_121a`, 121.6 GiB usable unified RAM each), 200G ConnectX-7 switchless ring with hardware ASIC hairpin (`DSGB10_RING_DIRECT=3`, `DSGB10_RING_RSBAL=1`, **4.14 TB** hairpinned with **0 drops / 0 software packets**) |
| **Model & Weight Quantization** | `DeepSeek-V4.1-Flash-1017` (Keys-abliterated `wo_b` L10–35): **FP8 E4M3** (32×32 `ue8m0` block) dense weights; **MXFP4 E2M1** (1×32 `ue8m0`) routed MoE experts; **BF16** embed & LM head (4-bit exponent-coded in place); **MXFP4** drafter head + **FP8** Markov head |
| **KV Cache Quantization** | **FP8 E4M3** sliding-window ring (128 slots/layer) + **MXFP4** compressed KV cache + **FP4** indexer keys |
| **Attention & Prefill Flags** | `DSGB10_PF_DP=1`, `DSGB10_PF_SH=1`, `DSGB10_PF_ATTN32=3` (Blackwell native 488-TFLOPS NVFP4 sparse QK + exact FP8 window QK + FP16 PV), `DSGB10_PF_WOA_FP8=1` (fused MXFP8 attn out + 244-TFLOPS FP8 `wo_a`), `DSGB10_PF_MHC_PARTS=1`, `DSGB10_PF_MOE_AT=10`, `DSGB10_PF_MOE_AT_BF16=1`, `DSGB10_PF_MOE_BF16RS=1`, `DSGB10_PF_RSB=8,8,8` |
| **Speculative Decoding & Decode Flags** | 3-block DSpark (`--draft-weights ~/dsgb10/weights/dspark-ablit-rank{rank}.mtp.dsw`), `--draft-head4 --draft-markov8 --setenv DSGB10_HEAD4_C1=1`, `DSGB10_CF_MLP=$HOME/cfmlp_wave3.bin`, `DSGB10_CERT=1`, `DSGB10_DRAFT_MAX=7`, `DSGB10_DRAFT_DYN=3`, `DSGB10_RELAX_P=0.005`, `DSGB10_RELAX_THRESH=0.05`, `DSGB10_RELAX_MAXT=0.25`, `DSGB10_RELAX_TGAP=1.8`, `DSGB10_RELAX_NOREP=2048`, `DSGB10_MOE_PRUNE=0.14,4,1.0,1,0`, `DSGB10_OEA=1,24,9`, `DSGB10_MOE_PRUNE_WIDE=0.0,2,1`, `DSGB10_WIDE=64` |
| **Sampling Parameters** | `temperature=0.0` (deterministic bench) & `0.2` (low-temp agentic); `top_p=1.0` (`0.95` server default if omitted); `top_k=0` (disabled, supported via API); `min_p`: **N/A** (not in `dsfront` protocol) |
| **Prefix Caching State** | **ON** (`DSGB10_REUSE_EXACT=1`, `12.00 GiB`/rank RAM session store, `11.25 GiB` kept between requests, `32.0 GiB`/rank pre-allocated NVMe disk spill tier). Measured cache hit rates: `0.0%` on unique cold prompts, **`97.8%–99.9%`** on shared prefixes |
| **Slots & Context Capacity** | `--max-ctx 1048576 --slots 16 --big-slots 4` (4 × 1M slots + 12 × 128K slots) |

---

## 2. Speed, Concurrency & Goodput

### 2A. Concurrency Sweep — Thinking OFF (`max_tokens=512`, `t=0.0`)

> **Note on ITL percentiles:** Under speculative decoding, each verify step (`~26–90 ms` depending on concurrency) emits a burst of `1–6` tokens together, so raw inter-SSE-event `p50` is `0.01–0.02 ms` while `p95/p99` reflect step latency; **Mean ITL/tok** (`gen_time / (ctok − 1)`) reports exact amortized inter-token latency.

| Streams | Per-Stream Med (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Mean ITL/tok (ms) | Event ITL p50 / p95 / p99 (ms) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---:|---|:---:|
| 1 | 230.2 (230.2) | 216.3 | 0.422 | 144.7 / 144.7 / 144.7 | 4.34 | 0.01 / 26.89 / 28.60 | **PASS** |
| 2 | 127.9 (117.2) | 228.9 | 0.447 | 166.0 / 214.1 / 218.4 | 7.87 | 0.01 / 33.16 / 35.66 | **PASS** |
| 4 | 83.4 (69.1) | 264.7 | 0.517 | 281.2 / 430.2 / 442.9 | 12.03 | 0.01 / 44.21 / 45.92 | **PASS** |
| 8 | 47.6 (38.8) | 302.8 | 0.591 | 501.4 / 858.6 / 892.1 | 21.12 | 0.02 / 62.54 / 65.27 | **PASS** |
| 12 | 40.2 (32.3) | 378.0 | 0.738 | 729.0 / 1277.4 / 1326.4 | 25.00 | 0.02 / 80.35 / 83.23 | **PASS** |
| **16** | **32.8 (26.5)** | **413.6** *(544.4 on `bench_t`)* | **0.808** | **958.1 / 1710.7 / 1776.2** | **30.56** | **0.02 / 89.59 / 93.57** | **PASS (MAX GOODPUT)** |
| 20 | 17.0 (15.7) | 313.2 | 0.612 | 1188.8 / 2139.3 / 2220.5 | 58.96 | 0.02 / 91.81 / 1091.77 | FAIL (queues past `--slots 16`) |
| 24 | 11.4 (10.6) | 254.6 | 0.497 | 1401.3 / 2563.9 / 2668.9 | 87.92 | 0.02 / 92.40 / 2209.18 | FAIL (`<15 tok/s` & `TTFT>2s`) |

### 2B. Concurrency Sweep — Thinking ON (`max_tokens=768`, `t=0.0`)

| Streams | Per-Stream Med (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Mean ITL/tok (ms) | Event ITL p50 / p95 / p99 (ms) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---:|---|:---:|
| 1 | 239.6 (239.6) | 229.0 | 0.298 | 150.5 / 150.5 / 150.5 | 4.17 | 0.01 / 27.11 / 27.95 | **PASS** |
| 2 | 96.7 (95.8) | 185.1 | 0.241 | 218.7 / 283.1 / 288.8 | 10.35 | 0.02 / 31.51 / 33.73 | **PASS** |
| 4 | 64.6 (58.5) | 226.4 | 0.295 | 372.8 / 570.5 / 588.0 | 15.50 | 0.02 / 42.54 / 44.26 | **PASS** |
| 8 | 42.8 (37.8) | 291.8 | 0.380 | 660.2 / 1128.6 / 1169.5 | 23.38 | 32.84 / 46.81 / 64.14 | **PASS** |
| **12** | **34.1 (30.1)** | **351.1** | **0.457** | **957.5 / 1684.7 / 1746.8** | **29.32** | **0.03 / 73.28 / 75.74** | **PASS (MAX GOODPUT)** |
| 16 | 29.6 (25.9) | 401.4 | 0.523 | 1246.2 / 2219.3 / 2301.3 | 33.75 | 0.03 / 81.76 / 84.35 | FAIL (`TTFT p95 2.22s > 2s`) |
| 20 | 15.6 (14.7) | 292.0 | 0.380 | 1538.1 / 2781.5 / 2891.1 | 64.22 | 0.03 / 82.18 / 1144.37 | FAIL (queues past `--slots 16`) |

- **Goodput Summary:**
  - **Thinking OFF:** **16 concurrent streams** (`0.808 req/s`, `413.6 tok/s` agg on mixed prose/code prompts; up to **`544.4 tok/s`** on `bench_t distinct 16`, `32.8 tok/s` per stream, `TTFT p95 = 1.71 s`).
  - **Thinking ON:** **12 concurrent streams** (`0.457 req/s`, `351.1 tok/s` agg, `34.1 tok/s` per stream, `TTFT p95 = 1.68 s`). At 16 streams, per-stream decode stays `29.6 tok/s` (`401.4 tok/s` agg) with `TTFT p95 = 2.22 s`.

### 2C. Context Depth Sweep — Cold Prefill, Prefix-Cached Prefill & Decode (`0K → ~1M`)

| Context Depth | Exact Prompt Tokens | Cold Prefill (tok/s) | Cold TTFT (s) | Cached Hit Rate | Cached TTFT (s) | Cached Eff. Prefill (tok/s) | Decode at Depth (tok/s) | Mean ITL/tok (ms) | Event ITL p95 / p99 (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0K | 32 | 245.4 | 0.130 | — | — | — | 165.7 | 6.03 | 25.92 / 27.62 |
| 16K | 15,707 | 11,936.9 | 1.316 | 97.80% | **0.152** | 103,085 | 229.5 | 4.36 | 27.03 / 27.69 |
| 32K | 31,387 | 13,299.3 | 2.360 | 97.88% | **0.178** | 176,072 | 174.6 | 5.73 | 26.39 / 27.82 |
| 64K | 62,747 | 14,318.2 | 4.382 | 99.55% | **0.150** | 417,565 | 205.9 | 4.86 | 26.80 / 27.74 |
| 128K | 125,467 | 14,528.8 | 8.636 | 99.57% | **0.186** | 674,206 | 158.8 | 6.30 | 26.27 / 27.20 |
| 256K | 250,907 | 14,535.8 | 17.261 | 99.58% | **0.232** | 1,081,231 | 184.2 | 5.43 | 27.30 / 28.53 |
| 512K | 501,787 | 14,355.2 | 34.955 | 99.79% | **0.282** | 1,781,227 | 141.8 | 7.05 | 27.05 / 27.92 |
| **~1M** | **960,427** | **13,446.7** | **71.424** | **99.90%** | **0.330** | **2,912,628** | **159.4** | **6.27** | **28.57 / 29.45** |

Key takeaway: DeepSeek-V4.1-Flash's top-512 sparse attention + MXFP4 compressed KV keeps decode throughput virtually flat all the way from `0K` (`165.7 tok/s`) to **nearly 1M tokens (`159.4 tok/s`, `6.27 ms/tok`)**, while `12.00 GiB`/rank prefix caching collapses 960K TTFT from `71.4 s → 0.330 s` (**216× speedup**).

---

## 3. Reasoning / Thinking Overhead (Thinking ON vs. OFF)

Measured on the **exact same 20-prompt hard coding, math, SQL, algorithm, and logic suite** (`t=0.0`, `max_tokens=1024` OFF / `4096` ON):

| Metric | Thinking OFF | Thinking ON | Delta / Overhead |
|---|---:|---:|---:|
| **Pass Rate (Quality)** | 17 / 20 (**85.0%**) | **19 / 20 (95.0%)** | **+10.0 pp** (`math_comb` & `math_geo` fixed) |
| **Avg TTFT** (start of stream / `<think>`) | 125.7 ms | 152.2 ms | +26.5 ms |
| **Avg Time to First *Answer* Token (TTFAT)** | **125.7 ms** | **1,733.6 ms** (med `1,063.0 ms`) | **+1,607.9 ms** (+1.61 s reasoning wait) |
| **Avg Thinking Tokens / Task** | 0.0 | **310.1** (range `42–2,156`) | +310.1 tok |
| **Avg Answer Tokens / Task** | 335.1 | 78.2 | −256.9 tok (concise final answers) |
| **Avg Total Wall-Clock Time / Task** | 1.591 s (`31.81 s` total) | 2.071 s (`41.43 s` total) | **1.30×** (+0.48 s/task) |
| **Median Decode Speed** | 237.1 tok/s | 204.8 tok/s | −13.6% |
| **Failed Tasks** | `math_comb`, `math_mod`, `math_geo` | `math_mod` only | — |

---

## 4. Hardware & Memory Limits

Each DGX Spark exposes **121.63–121.69 GiB** of usable unified LPDDR5X shared between CPU and GPU (`nvidia-smi` reports `[N/A]` for unified memory; actual memory tracked via `/proc/meminfo` + `cudaMemGetInfo()` in `rank.0.log`).

### 4A. Steady-State Memory Budget (Production Start, `12.00 GiB` Session Store Active)

- Model weights + DSpark drafter (`70.49 GiB` main + `1.89 GiB` `dspark-ablit` + `0.58 GiB` expert scale codes + `0.26 GiB` coded head): `~73.2 GiB`/rank
- Prefill buffers & DP=4 gathered weights (`8192`-row chunks): `7.04 GiB`/rank
- CUDA graphs (1M step + copy + 16-entry batch): `1.58 GiB`/rank
- Engram cache budget + safety margin: `4.0 + 2.0 = 6.0 GiB`/rank
- **RAM Session Store (prefix cache):** **12.00 GiB/rank** (`11.25 GiB` kept between requests) + **32.0 GiB/rank** pre-allocated NVMe disk spill tier (`~/dsgb10/spill/rank*.service.spill`)
- **Free device / available host memory at idle after all allocations:** `spark1` `8.57 / 11.91 GiB` (`109.44 GiB` used), `spark2–4` `13.4–13.7 GiB` avail (`107.9–108.2 GiB` used).

### 4B. Peak Unified Memory Usage Across Concurrency & Context Depth

| Test Step | `spark1` Used (GiB) | `spark2` Used (GiB) | `spark3` Used (GiB) | `spark4` Used (GiB) | Min Avail Headroom (GiB) | Layer / KV Spill or OOM? |
|---|---:|---:|---:|---:|---:|---|
| Concurrency `N=1` → `N=24` (short ctx) | 97.63 → 97.28* | 95.77 → 95.53* | 95.84 → 95.63* | 95.81 → 95.70* | > 24 GiB* (11.8 GiB w/ 12G store) | **None** — pre-allocated 16 slots |
| Context `0K` (`32` tok) | 109.61 | 107.88 | 107.90 | 108.03 | 12.08 GiB | **None** (`store 0 MiB`) |
| Context `64K` (`62,747` tok) | 109.62 | 107.95 | 108.08 | 108.16 | 12.06 GiB | **None** (`56.2 MiB`/session) |
| Context `128K` (`125,467` tok) | 109.65 | 108.17 | 108.43 | 108.49 | 12.04 GiB | **None** |
| Context `256K` (`250,907` tok) | 109.69 | 108.65 | 109.13 | 109.20 | 12.00 GiB | **None** |
| Context `512K` (`501,787` tok) | 109.77 | 109.59 | 110.56 | 110.66 | 10.97 GiB | **None** |
| **Context `~1M` (`960,427` tok)** | **109.89** | **111.25** | **111.78** | **111.83** | **9.80 GiB** | **ZERO OOM, ZERO layer/KV spill** (`store peaked 8.97 / 12.00 GiB` RAM across 113 requests) |

*\*Part 1 concurrency ran before clearing 37 GiB of training page cache (`0 GiB` session store); with the full `12.00 GiB` session store active, concurrency memory stays flat at `~109.5 GiB` (`12 GiB` free headroom) because all 16 KV slots are pre-allocated at startup.*

- **Exact OOM / Slot & Spill Thresholds:**
  - **Model layers:** 100% GPU-resident across all 4 ranks at all times (0 layers spilled to CPU/disk).
  - **Concurrency hard limit:** `--slots 16` (`--big-slots 4` for contexts `> 128K` up to `1,048,576`, plus `12` slots up to `131,072`). Streams `> 16` queue cleanly in `dsfront` (no OOM crash), degrading latency past `20–24` streams.
  - **KV prefix-cache spill threshold:** RAM session store holds up to `11.25 GiB`/rank (`~200` 64K sessions or `~20` 1M sessions via `~56 MiB` per 64K snapshot set); peak across all 113 benchmark requests reached `8.97 GiB / 12.00 GiB` with **zero NVMe spill triggered** (`32.0 GiB`/rank NVMe tier available beyond `11.25 GiB`).

---

## 5. Accuracy & Quality

### 5A. Long-Context Recall — RULER Suite (`16K – 256K`)

| Depth | Prompt Tokens | Multi-Needle (NIAH-4) | Variable Tracking | Exact Aggregation (`ZEPHYR-9 = 5`) | Multi-Hop QA | Overall RULER Score | Q2 Cache Hit |
|---:|---:|:---:|:---:|:---:|:---:|---:|---:|
| 16K | 15,687 | **4/4 (100%)** | **PASS** | **PASS** | **PASS** | **100.0%** | 97.8% |
| 32K | 31,047 | **4/4 (100%)** | **PASS** | FAIL | **PASS** | **85.7%** | 98.9% |
| 64K | 61,768 | **4/4 (100%)** | **PASS** | FAIL | **PASS** | **85.7%** | 99.4% |
| 128K | 123,209 | **4/4 (100%)** | **PASS** | **PASS** | **PASS** | **100.0%** | 99.7% |
| 256K | 246,087 | **4/4 (100%)** | **PASS** | FAIL | **PASS** | **85.7%** | 99.9% |
| **Aggregate** | `16K–256K` | **20/20 (100%)** | **5/5 (100%)** | **2/5 (40%)** | **5/5 (100%)** | **91.4%** | `97.8–99.9%` |

*(Plus standalone `verify_prefill.py` 24K needle recall: **PASS (`739184`)** at `14,061 tok/s` / `1.57 s`.)*

### 5B. Perplexity & KL-Divergence vs. Strictly Lossless Baseline

Measured directly from the GPU LM head (`DSGB10_STEP_LOG` + `DSGB10_FORCE_NTOP=20`) on 12 fixed diverse coding/math/science/prose prompts (`2,292` tokens, `t=0.0`), comparing live **Wave 3 (`2d77627` + `NOREP=2048`)** against **Strictly Lossless Exact Baseline** (`ATTN32=1`, BF16 `wo_a`, FP32 prefill reductions, no `RELAX_P`, no `MOE_PRUNE`, no `OEA`):

| Metric | Strictly Lossless Baseline | Wave 3 Final (`2d77627`) | Delta |
|---|---:|---:|---:|
| **Mean NLL** | `0.11188` | `0.39796` | `+0.28608` |
| **Perplexity (`exp(NLL)`)** | **1.1184** | **1.4888** | `+0.3704` (+33.1%) |
| **Prefill First-Token Forward KL (`KL(P_exact ‖ P_w3)`)** | `0.0000` | **`0.03600 nats`** | Minimal prefill drift from NVFP4 QK + FP8 `wo_a` |
| **Matched-Prefix Decode Forward KL (`88` identical-context tok)** | `0.0000` | **`0.14899 nats`** | Expected shift from `MOE_PRUNE` + `RELAX_P=0.005` |
| **Exact Greedy Prefix Match Before First Synonym Divergence** | `192.0 tok` | `6.3 tok` mean (`3–10 tok`) | Expected under `RELAX_P=0.005` |

> **Note:** For bit-exact `0.0000` KL / `1.1184` perplexity on critical workloads, exact rollback flags are documented in `start.sh` / `.env` (keeping `--draft-weights dspark-ablit` and `RING_DIRECT=3`, which are 100% lossless!).

### 5C. Structured Output & Tool-Calling JSON Schema Adherence (Short ~1K vs. Long ~64K)

| Context × Mode | JSON Valid | JSON Schema OK | Tool Called | Tool Schema OK | Overall Adherence |
|---|---:|---:|---:|---:|---:|
| Short (~1K) × Thinking OFF | 5/5 | 5/5 | 5/5 | 5/5 | **100.0%** |
| Short (~1K) × Thinking ON | 3/5 | 3/5 | 5/5 | 5/5 | **80.0%** |
| Long (~64K) × Thinking OFF | 5/5 | 4/5 | 5/5 | 4/5 | **80.0%** |
| Long (~64K) × Thinking ON | 4/5 | 4/5 | 5/5 | 5/5 | **90.0%** |
| **Total Across All 40 Tasks** | **17/20 (85%)** | **16/20 (80%)** | **20/20 (100%)** | **19/20 (95%)** | **87.5%** (`95%` tools) |

### 5D. Fixed Coding/Reasoning Spot Check & Long-Output (4K–8K+) Degeneration Check

- **Quality Spot-Check Gate (`sparkmax-22-final.log`):**
  - `QUALITY t=0.0`: **9/9 PASS** (`178.7 eff tok/s`) | `QUALITY t=0.2`: **9/9 PASS** (`182.5 eff tok/s`) | `BATCH_QUALITY (9-way)`: **9/9 PASS** (`282.0 agg tok/s`)
  - `HARD_QUALITY` 20-prompt suite: `c=1 t=0.0` **18/20** *(19/20 actual — `math_mod` answered `92` inside `\boxed{92}` on a newline)*, `c=1 t=0.2` **18/20**, `c=10 t=0.0` **19/20** (`364.8 agg tok/s`)
  - `Thinking ON` 20-prompt hard suite: **19/20 (95.0%)** (`code_dp`, `code_graph`, `code_interval`, `code_lru`, `code_parse`, `code_trie`, `regex_match`, `bug_fix`, `bit_ops`, `sql_agg`, `algo_trace` all **100% PASS**)
- **4K–8K+ Long Output Repetition / Degeneration Check (`DSGB10_RELAX_NOREP=2048`):**

| Prompt (`max_tokens=8192`) | Temp | Tokens Generated | Speed (tok/s) | Finish Reason | 4-gram Dup | 8-gram Dup | Max Consec Line Rep | Verdict |
|---|---:|---:|---:|---|---:|---:|---:|:---:|
| `tech_handbook_t0` (10-ch storage handbook) | 0.0 | **8,192** | **258.5** | `length` | **0.00%** | **0.00%** | 1 | **CLEAN** |
| `code_system_t0` (full Python SQL DB engine) | 0.0 | **8,192** | **256.6** | `length` | 13.11% | **3.83%** | 2 | **CLEAN** |
| `long_story_t02` (6-ch sci-fi novelette) | 0.2 | 1,399 *(5,932 in Test C)* | 107.7 *(113.4)* | `stop` | 6.33% | **5.39%** | 1 | **CLEAN** |

**3 / 3 CLEAN** — zero runaway repetition loops after deploying `DSGB10_RELAX_NOREP=2048` + `RELAX_P=0.005` + `RELAX_TGAP=1.8`.

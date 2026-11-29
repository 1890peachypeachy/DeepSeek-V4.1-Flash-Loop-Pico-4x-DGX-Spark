# 4× NVIDIA DGX Spark — Wave 5 Full Local Benchmark & IQ Report

**Date:** 2026-11-29  
**Cluster:** 4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified LPDDR5X @ 273 GB/s each, 512 GiB aggregate, switchless 200G RoCEv2 ConnectX-7 ring with hardware ASIC hairpin)  
**Engine:** Pico v2 (`dsgb10_rank` + `dsfront`), branch `spark-max`, Wave 5 commit `9bed77c` (17 commits on `Picom-code/pico-dgx-ds4@922dddb1`)  
**Model:** `DeepSeek-V4.1-Flash-1017` (Keys-abliterated `wo_b` layers 10–35 overlay)  
**Raw Data:** `results/full-bench.json`, `results/kl_comparison.json`

---

## Executive Summary — Wave 5 Engineering Highlights

Wave 5 stacks three more hardware-level Blackwell optimizations on top of Wave 4 (`ec71fb7`), improving cold prefill, 1-user decode, 1M-context decode, multi-user Goodput (especially Thinking ON & batch prefill TTFT), cluster VRAM headroom, **and** cutting exact KL vs lossless nearly in half (`0.0467 → 0.0241 nats`):

1. **Wave 5A (`3adc5c3`) — 100% Lossless Multi-User Engine (`kWideEnts=32`, `kFlagNoHead`, Single-Read Wide Drafter GEMMs):**
   - Raises `kWideEnts=32` (`RingComm::kBlock=262144`) so 32-user batches execute `draft_batch_wide` in a single pass instead of two 16-entry passes, replaces 11-iteration GEMV loops with single-read `gemm_fp8_p(wq_a+wkv)` and `gemm_bf16_p(gate_all)`, and adds `kFlagNoHead` / `ops::stamp_nohead` to skip the 129,280-vocab LM head & sampler collective on intermediate `batch_tf_loop` prefill steps (`-10%` to `-22%` batch prefill latency).
   - Lifts 32-stream Goodput Thinking ON from `674.7 →` **`698.8 tok/s`** (`1.66 s` TTFT p95, **SLO PASS**), 12-stream OFF from `494.8 →` **`556.3 tok/s`**, 24-stream OFF from `613.8 →` **`646.7 tok/s`**, and 8-user distinct (`bench_t`) from `448.6 →` **`453.2 tok/s`**.
2. **Wave 5B (`f70efe4`) — `sO`-Coalesced MoE Atomics, Vectorized FP4 `wo_a` Epilogue & 488-TFLOPS MXFP4 `wo_b` Prefill (`DSGB10_PF_DENSE_FP4=4`):**
   - Coalesces `k_moe_down_g_at_fp4` BF16 strip atomics through shared memory (`sO`, 1 warp per row = 16× fewer L2 cache-line atomic transactions, 100% lossless), fuses vectorized 4-thread subwarp `uint4` FP4 activation quantization directly into `gemm_woa_fp8_p` (`kEpiActQuantFp4`, halving `wo_a` DRAM writes), and introduces zero-spill 3-CTA/SM L2-cached 488-TFLOPS `k_gemm_mxf4_k64_p` (`REG:140 STACK:0`) for `wo_b` prefill (L2..19, freeing `~0.4 GiB`/rank FP8 `wob_all`).
   - Lifts peak cold prefill to **`16,495 tok/s`** (`36K`, `2.18 s`), **`16,295 tok/s`** (`64K ON`), **`15,977 tok/s`** (`64K OFF`), **`15,866 tok/s`** (`256K OFF`), **`15,659 tok/s`** (`512K OFF`), **`14,872 tok/s`** (`813K OFF`), and **`14,595 tok/s`** at **961K (`65.84 s`)** with **`0.273 s` cached TTFT (`3.52M` eff tok/s, `241.4×` speedup)**.
3. **Wave 5C (`9bed77c`) + `DSGB10_COPY=0` — FP8 Decode Router Gate (L2..38), Lossless MXFP4 DSpark Shared Expert & Copy-Graph Fix:**
   - Adds startup GPU `quant_bf16_l2_to_fp8_l1` for `DSGB10_DEC_GATE=1` guarded to layers `L2..38` (keeping `L0/L1/L39` exact BF16, `-73 MB`/step) and 100% output-lossless `DSGB10_DRAFT_FP4=1` (MXFP4 DSpark shared experts).
   - Disabling the unused solo copy-step graph (`DSGB10_COPY=0`) eliminates a prompt-echo switch hang on thinking requests that quote `>=32` prompt tokens verbatim, frees **`~1.5 GiB` cluster VRAM** (`450.55 GiB` peak @ 961K, `0.0 MiB` swap), and lifts single-user OFF decode to **`253.8 tok/s`** (`standard_bench` `c=1`), **`266.4–284.1 tok/s`** (`bench_t` code), **`274.5 tok/s`** (`4K` long-out), **`277.9 tok/s`** (`8K` code), and **`213.1 tok/s` at 961K (~1M) context (`+13.8 tok/s` over Wave 4, `232.7 tok/s` @ 256K)**!
   - Exact KL vs strictly lossless improved substantially: prefill 1st-tok KL dropped from `0.0467 →` **`0.0241 nats`** (`-48%`), matched-prefix decode KL dropped from `0.2455 →` **`0.1800 nats`** (`-27%`).

### Headline Progression vs Baselines

| Workload | Pico v1 | Pico v2 Base (`922dddb1`) | Wave 3 (`2d77627`) | Wave 4 (`ec71fb7`) | **Wave 5 (`9bed77c`)** | Gain vs v2 Base |
|---|---:|---:|---:|---:|---:|---:|
| Rank 0 free RAM / RAM session store | — | 11.54 / 7.47 GiB | 22.84 / 12.00 GiB | 22.63 / 12.00 GiB | **22.55 / 12.00 GiB** (`32` slots, `-1.5 GiB` peak) | Full **12.00 GiB** cap |
| Cold prefill, 36K (`verify_prefill`) | 10.1K | 10,293 (3.50 s) | 14,557 (2.47 s) | 16,380 (2.20 s) | **16,495 tok/s** (`2.18 s`) | **+60.3%** |
| Cold prefill, 64K / 128K / 256K / 512K | — | — | 14.3–14.5K | 16.1K / 15.9K / 15.6K / 15.3K | **16.3K / 15.8K / 15.9K / 15.7K tok/s** | Linear O(N) scaling |
| Cold / Cached prefill, ~1M (`961K`) | — | — | 13,447 (`71.4 s`) / `0.330 s` | 14,399 (`66.7 s`) / `0.274 s` | **14,595 (`65.8 s`) / 0.273 s (3.52M eff tok/s)** | **241.4×** cached |
| Decode @ ~1M (`961K`) | — | — | 159.4 tok/s | 199.3 tok/s | **213.1 tok/s** (`232.7` @ 256K) | **+33.7%** vs W3 |
| 1-user Std OFF (`c=1` / `4K` / `8K`) | — | — | — / 233.1 / 258.5 | 235.7 / 267.7 / 269.2 | **253.8 / 274.5 / 277.9 tok/s** | **+18.1** over W4 |
| 1-user Code (`c1 9`, `t=0`) | 147.4 | 146.7 | 224.7 (pk 242.1) | 259.0 (pk 287.5) | **266.4–267.4 tok/s** (pk **284.1**) | **+82.3%** |
| 8 distinct users (`bench_t` / `std`) | 267 | 330.3 | 430.3 | 448.6 (`405.9` std) | **453.2 tok/s** (`438.8` std) | **+37.2%** |
| **32 streams Goodput OFF (`standard_bench`)** | — | — *(16-slot cap)* | — *(FAIL >16)* | 708.6 (`25.0`/s, `1.18 s` p95) | **702.2–725.7 tok/s** (`25.1–26.0`/s, `1.22 s` p95) | **PASS @ 32u** |
| **32 streams Goodput ON (`standard_bench`)** | — | — *(16-slot cap)* | — *(12u cap)* | 674.7 (`23.2`/s, `1.77 s` p95) | **698.8 tok/s** (`23.6`/s, `1.66 s` p95) | **PASS @ 32u (+24.1 vs W4)** |

---

## 1. Run Configuration

| Field | Value |
|---|---|
| **Inference Engine & Version** | Pico v2 (`dsgb10_rank` + `dsfront`), `spark-max` Wave 5 commit `9bed77c` |
| **Hardware & Interconnect** | 4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified LPDDR5X each, 512 GiB aggregate), 200G ConnectX-7 switchless ring with hardware ASIC hairpin (`DSGB10_RING_DIRECT=3`, `DSGB10_RING_RSBAL=1`) |
| **Model & Weight Quantization** | `DeepSeek-V4.1-Flash-1017` (Keys `wo_b` L10–35 overlay): **FP8 E4M3** (32×32 `ue8m0`) prefill/wide dense + startup 488T **MXFP4** `wo_b` prefill (`L=2..19`); startup GPU MSE-optimal **MXFP4 L3** decode dense (`L=2..38`; `L=0,1,39` exact FP8) + **FP8-L1** decode router gate (`L=2..38`; `L=0,1,39` exact BF16); **MXFP4 E2M1** routed MoE; **BF16** embed/LM head (4-bit exponent-coded); **MXFP4** drafter head & shared experts (`DSGB10_DRAFT_FP4=1`, 100% output-lossless) + **FP8** Markov head |
| **KV Cache Quantization** | **FP8 E4M3** sliding-window ring (128 slots/layer) + **MXFP4** compressed KV cache + **FP4** indexer keys |
| **Attention & Prefill Flags** | `DSGB10_PF_DP=1`, `DSGB10_PF_SH=1`, `DSGB10_PF_ATTN32=3` (488T NVFP4 sparse QK + FP8 window QK + FP16 PV), `DSGB10_PF_WOA_FP8=1` (fused MXFP8 out + 244T FP8 `wo_a` w/ FP4 epilogue), `DSGB10_PF_DENSE_FP4=4` (488T MXFP4 `wo_b`), `DSGB10_PF_MOE_FP4=1` (`sO`-coalesced 488T MXFP4 MoE prefill + half-size `agF`), `DSGB10_PF_MHC_PARTS=1`, `DSGB10_PF_MOE_AT=10`, `DSGB10_PF_MOE_AT_BF16=1`, `DSGB10_PF_MOE_BF16RS=1`, `DSGB10_PF_RSB=8,8,8` |
| **Decode, Spec & Concurrency Flags** | `--max-ctx 1048576 --slots 32 --big-slots 4`, `DSGB10_WIDE=128` (`kWideEnts=32`), `DSGB10_BATCH_PREFILL=512,4` (`kFlagNoHead`), `DSGB10_DEC_FP4=15`, `DSGB10_DEC_FP4_SKIP=2`, `DSGB10_DEC_GATE=1`, `DSGB10_DRAFT_FP4=1`, `DSGB10_COPY=0`, 3-block DSpark (`dspark-ablit`), `cfmlp_wave3.bin`, `DSGB10_CERT=1`, `DSGB10_DRAFT_MAX=7`, `DSGB10_DRAFT_DYN=3`, `DSGB10_RELAX_P=0.005`, `DSGB10_RELAX_THRESH=0.05`, `DSGB10_RELAX_MAXT=0.25`, `DSGB10_RELAX_TGAP=1.8`, `DSGB10_RELAX_NOREP=2048`, `DSGB10_MOE_PRUNE=0.14,4,1.0,1,0`, `DSGB10_OEA=1,24,9`, `DSGB10_MOE_PRUNE_WIDE=0.0,2,1` |
| **Sampling Parameters** | `temperature=0.0`, `top_p=1.0`, `top_k=0`, `min_p=N/A` |
| **Prefix Caching State** | **ON** (`DSGB10_REUSE_EXACT=1`, `12.00 GiB`/rank RAM store + `32.0 GiB`/rank NVMe spill tier; `96%–99.96%` hit rate) |

---

## 2. Speed, Concurrency & Goodput

### 2A. Concurrency Sweep — Thinking OFF (`max_tokens=512`, `t=0.0`)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Cluster RAM (GiB) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|:---:|
| 1 | 253.8 (253.8) | 235.1 | 0.459 | 149.1 / 149.1 / 149.1 | 3.32 / 7.39 | 441.9 | **PASS** |
| 2 | 124.5 (124.4) | 232.9 | 0.455 | 209.6 / 271.2 / 276.7 | 5.87 / 19.20 | 441.9 | **PASS** |
| 4 | 76.4 (74.2) | 290.1 | 0.567 | 341.4 / 528.1 / 544.9 | 9.98 / 36.11 | 441.9 | **PASS** |
| 8 | 60.1 (57.7) | 438.8 | 0.857 | 512.5 / 513.9 / 514.1 | 12.41 / 40.95 | 441.9 | **PASS** |
| 12 | 52.1 (47.4) | 556.3 | 1.087 | 632.3 / 633.7 / 634.0 | 13.99 / 38.31 | 442.1 | **PASS** |
| 16 | 40.1 (34.6) | 527.7 *(633.6 peak)* | 1.031 | 730.5 / 735.5 / 735.8 | 17.12 / 69.26 | 442.2 | **PASS** |
| 20 | 34.8 (32.0) | 607.1 | 1.186 | 866.1 / 870.8 / 872.2 | 19.04 / 70.80 | 442.2 | **PASS** |
| 24 | 30.8 (28.4) | 646.7 | 1.263 | 1014.6 / 1020.8 / 1022.0 | 22.57 / 75.88 | 442.3 | **PASS** |
| **32** | **25.1 (23.1)** | **702.2** *(725.7–825.9 peak)* | **1.371** | **1208.8 / 1216.1 / 1216.6** | **29.28 / 85.31** | **442.3** | **PASS (MAX GOODPUT)** |

### 2B. Concurrency Sweep — Thinking ON (`max_tokens=768`, `t=0.0`)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Cluster RAM (GiB) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|:---:|
| 1 | 207.8 (207.8) | 198.4 | 0.258 | 165.0 / 165.0 / 165.0 | 4.01 / 10.21 | 442.4 | **PASS** |
| 2 | 110.1 (106.7) | 208.3 | 0.271 | 246.6 / 319.0 / 325.5 | 7.46 / 21.79 | 442.4 | **PASS** |
| 4 | 66.2 (65.0) | 252.6 | 0.329 | 408.0 / 630.8 / 650.8 | 12.48 / 37.42 | 442.4 | **PASS** |
| 8 | 43.4 (41.8) | 322.9 | 0.420 | 646.4 / 647.9 / 648.0 | 20.81 / 43.49 | 442.4 | **PASS** |
| 12 | 38.3 (36.0) | 416.0 | 0.542 | 827.6 / 830.8 / 831.0 | 21.45 / 61.55 | 442.6 | **PASS** |
| 16 | 35.3 (33.2) | 510.0 | 0.664 | 955.6 / 957.8 / 958.1 | 23.35 / 70.45 | 442.6 | **PASS** |
| 20 | 32.4 (31.1) | 593.5 | 0.773 | 1176.9 / 1183.1 / 1183.8 | 25.54 / 75.39 | 442.6 | **PASS** |
| 24 | 28.9 (27.4) | 636.8 | 0.829 | 1368.5 / 1375.1 / 1375.4 | 27.99 / 82.42 | 442.7 | **PASS** |
| **32** | **23.6 (22.2)** | **698.8** | **0.910** | **1654.5 / 1662.7 / 1662.9** | **33.95 / 95.82** | **442.8** | **PASS (MAX GOODPUT)** |

### 2C. Context Depth Sweep — Cold Prefill, Prefix-Cached Prefill & Decode (`0K → ~1M`)

| Context Depth | Exact Prompt Tokens | Cold Prefill (tok/s) | Cold TTFT (s) | Cache Hit | Cached TTFT (s) | Cached Eff. Prefill (tok/s) | Decode at Depth (tok/s) | Cluster RAM (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0K (OFF) | 37 | 304.2 | 0.122 | — | — | — | **202.4** | 442.9 |
| 16K (OFF) | 13,794 | 14,006.8 | 0.985 | 96.5% | **0.205** | 67,182 | **197.8** | 443.0 |
| 32K (OFF) | 27,655 | 14,183.1 | 1.950 | 96.3% | **0.252** | 109,717 | **207.4** | 443.1 |
| 64K (OFF / ON) | 55,477 / 55,502 | **15,976.7 / 16,295.1** | 3.472 / 3.406 | 99.7% | **0.191 / 0.195** | 289,870 | **212.3 / 205.0** | 443.2 |
| 128K (OFF) | 110,800 | **15,847.1** | 6.992 | 99.8% | **0.195** | 568,765 | **223.2** | 443.3 |
| 256K (OFF) | 221,580 | **15,866.1** | 13.966 | 99.8% | **0.216** | 1,024,446 | **232.7** | 443.5 |
| 512K (OFF) | 443,622 | **15,658.9** | 28.330 | 99.95% | **0.225** | 1,975,651 | **204.1** | 443.9 |
| 813K (OFF) | 812,771 | **14,871.9** | 54.652 | 99.91% | **0.292** | 2,786,221 | **200.8** | 444.4 |
| **~1M (OFF)** | **960,944** | **14,594.6** | **65.843** | **99.96%** | **0.273** | **3,523,684** | **213.1** | **450.55** |

---

## 3. Reasoning / Thinking Overhead (`standard_bench` Solo & Paired MMLU-Pro 100)

| Metric | Thinking OFF | Thinking ON | Delta / Overhead |
|---|---:|---:|---:|
| **Solo Avg TTFT** (start of stream / `<think>`) | 111.7 ms | 149.7 ms | +38.0 ms |
| **Solo Avg Time to First *Answer* Token (TTFAT)** | **111.7 ms** | **707.6 ms** | +0.60 s |
| **Solo Avg Thinking / Answer Tokens** | `0.0` / `554.6` | `910.4` / `87.4` | +910.4 think tok |
| **Solo Avg Wall-Clock Time** | 2.509 s | 5.447 s | **2.17×** |
| **Paired MMLU-Pro 100 Accuracy** | **85.0%** (`85/100`, `2` cut) | **81.0%** (`81/100`, `11` cut) | `-4.0 pp` (budget cuts) |

---

## 4. Hardware & Memory Limits

- **Steady-state per-rank allocation (`--slots 32 --big-slots 4`, `60` units, `DSGB10_WIDE=128`, `DSGB10_DEC_FP4=15`, `DSGB10_DEC_GATE=1`, `DSGB10_PF_DENSE_FP4=4`, `DSGB10_DRAFT_FP4=1`, `DSGB10_COPY=0`):**
  - Model weights + DSpark drafter + expert scale codes + coded head + MXFP4 L3 dense + FP8 router gate: `~74.1 GiB`/rank
  - Prefill buffers & DP=4 gathered weights (`8192`-row chunks, `-0.4 GiB`/rank after FP8 `wob_all` free): **`6.76 GiB`/rank**
  - CUDA graphs (1M step + 32-entry / 128-row wide batch, no copy graph): **`1.61 GiB`/rank**
  - RAM session store: full **`12.00 GiB`/rank (`48 GiB` cluster)** + `32.0 GiB`/rank NVMe spill tier
  - Idle headroom after all allocations: **`9.5–11.0 GiB` available per Spark** (`0 MiB` swap).
- **Peak cluster memory across the full suite:**
  - Concurrency `1 → 32` (OFF & ON): `441.9 – 442.8 GiB / 512 GiB` (`0.0 MiB` swap)
  - Context `0K → 813K`: `442.9 – 444.4 GiB / 512 GiB` (`0.0 MiB` swap)
  - Context **~1M (`960,944` tok)**: **`450.55 GiB / 512 GiB`** (`-1.52 GiB` vs Wave 4, `0.0 MiB` swap delta, **ZERO OOM / ZERO layer or KV spill**).

---

## 5. Accuracy, IQ Grading & Quality

### 5A. IQ Grading Leaderboard (`t=0.0`, Thinking OFF)

| Suite | Score | Tokens | Wall Time | Aggregate Speed | Wave 4 Baseline |
|---|---:|---:|---:|---:|---:|
| **MMLU-Pro (200 balanced)** | **83.0% (166 / 200)** | 68,514 | 166.2 s | **412.2 tok/s** | 83.0% (166/200) @ 404.1 |
| **GSM8K (200)** | **97.5% (195 / 200)** | 38,270 | 84.8 s | **451.3 tok/s** | 97.5% (195/200) @ 430.9 |
| **HumanEval (full 164)** | **95.1% (156 / 164)** | 27,001 | 71.1 s | **379.6 tok/s** | 95.7% (157/164) @ 367.0 |

### 5B. Long-Context Recall — RULER Suite (`16K – 256K`)

| Depth | Multi-Needle (NIAH-4) | Aggregation (Exact / Near) | Multi-Hop QA | Overall RULER |
|---:|:---:|:---:|:---:|---:|
| 16K | **4/4 (100%)** | 0/3 (3/3 near) | **PASS** | 66.7% |
| 32K | **4/4 (100%)** | 2/3 (3/3 near) | **PASS** | 88.9% |
| 64K | **4/4 (100%)** | 1/3 (3/3 near) | **PASS** | 77.8% |
| 128K | **4/4 (100%)** | 0/3 (3/3 near) | **PASS** | 66.7% |
| 256K | **4/4 (100%)** | 0/3 (3/3 near) | **PASS** | 66.7% |
| **Aggregate** | **20/20 (100%)** | **3/15 exact (15/15 near)** | **5/5 (100%)** | **73.3%** (`100%` MN, QA & near-AGG) |

*(Standalone `verify_prefill.py` 24K needle recall: **PASS (`739184`)** at **`15,700 tok/s`** / `1.40 s`; 36K prefill **`16,495 tok/s`** / `2.18 s`.)*

### 5C. Exact Perplexity & KL-Divergence vs. Strictly Lossless Baseline

Measured directly from the GPU LM head (`DSGB10_STEP_LOG` + `DSGB10_FORCE_NTOP=20`) on 12 fixed prompts (`2,292` lossless tokens, `t=0.0`):

| Metric | Strictly Lossless Baseline | Wave 4 (`ec71fb7`) | **Wave 5 (`9bed77c`)** |
|---|---:|---:|---:|
| **Mean NLL** | `0.11188` | `0.49596` | **`0.48916`** |
| **Perplexity (`exp(NLL)`)** | **1.1184** | 1.6421 | **`1.6310`** |
| **Prefill First-Token Forward KL** | `0.0000` | `0.04668 nats` | **`0.02410 nats`** (`-48%`) |
| **Matched-Prefix Decode Forward KL** | `0.0000` | `0.24551 nats` | **`0.18002 nats`** (`-27%`) |
| **Mean Exact Greedy Prefix Match** | `192.0 tok` | `8.4 tok` | `7.4 tok` |

### 5D. Structured Output, Tool Calling, Spot Checks & 4K–8K+ Degeneration

- **Structured JSON & Tool Calling (`short` & `long`, Thinking OFF & ON):** **100% Tools** across all 4 cells (`8/8`); **91.7% JSON** (`11/12`: `3/3` in `off_long`, `on_short`, `on_long`; `2/3` in `off_short`).
- **Spot Checks & Concurrent Isolation:**
  - `standard_bench` Spot Check: **5/6 OFF** (`eigen_trace` off by 4) & **6/6 ON**.
  - `HARD_QUALITY (c=20, t=0.0)`: **20/20 PASS** (`424.2 agg tok/s`); `BATCH_QUALITY (9-way)`: **9/9 PASS**.
- **4K–8K+ Anti-Degeneration (`DSGB10_RELAX_NOREP=2048`):**
  - 4K Long-Out OFF: **PASS** (`4,096 tok` @ **`274.5 tok/s`**, `rep16 = 0.0047`).
  - 4K Long-Out ON: **PASS** (`4,096 tok` @ **`241.2 tok/s`**, `rep16 = 0.0077`).
  - 8K Stress (`handbook_8k` / `code_8k`): `8,132 tok` clean `stop` @ **`227.8 tok/s`** (`9.29%` 8-gram dup) / `8,192 tok` @ **`277.9 tok/s`** (`14.17%` 8-gram dup).

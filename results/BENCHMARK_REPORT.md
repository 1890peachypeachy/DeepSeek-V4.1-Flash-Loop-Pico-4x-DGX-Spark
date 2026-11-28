# 4× NVIDIA DGX Spark — Wave 4 Full Local Benchmark & IQ Report

**Date:** 2026-11-28  
**Cluster:** 4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified LPDDR5X @ 273 GB/s each, 512 GiB aggregate, switchless 200G RoCEv2 ConnectX-7 ring with hardware ASIC hairpin)  
**Engine:** Pico v2 (`dsgb10_rank` + `dsfront`), branch `spark-max`, Wave 4 commit `ec71fb7` (14 commits on `Picom-code/pico-dgx-ds4@922dddb1`)  
**Model:** `DeepSeek-V4.1-Flash-1017` (Keys-abliterated `wo_b` layers 10–35 overlay)  
**Raw Data:** `results/full-bench.json`, `results/kl_comparison.json`

---

## Executive Summary — Wave 4 Engineering Highlights

Wave 4 delivers three orthogonal Blackwell engine breakthroughs on top of Wave 1–3 (`2d77627`), pushing 4× DGX Spark simultaneously to peak cold prefill, peak single-user decode, and **32-stream Goodput SLO PASS on both Thinking OFF and Thinking ON** without sacrificing IQ or long-context recall:

1. **Wave 4B (`13050b4`) — Blackwell 488-TFLOPS MXFP4 MoE Prefill & Half-Size `agF` (`DSGB10_PF_MOE_FP4=1`):**
   - Implements `mma_mxf4_k64`, linear-nibble `k_quant_mxf4_perm` (matching `tile_fp4`), zero-spill `k_moe_up_p_fp4` (`REG:238 STACK:0`) and `k_moe_down_g_at_fp4` (`REG:140 STACK:0`), plus half-size MXFP4 `agF` All-Gather (`40 → 20 MB/layer`) overlapped behind DP shared expert.
   - Lifts cold prefill from `14.5K →` **`16,380 tok/s` (`36K`) / `16,125 tok/s` (`64K ON`) / `15,886 tok/s` (`128K OFF`) / `14,399 tok/s` (`961K`)** (`+16.4%` vs Wave 3, `+59.1%` vs Pico v2 baseline).
2. **Wave 4C (`4914b76`) — Startup GPU MSE-Optimal MXFP4 L3 Decode Dense Weights (`DSGB10_DEC_FP4=15`, `DSGB10_DEC_FP4_SKIP=2`):**
   - Quantizes `sh`, `wo_b`, `wo_a`, and `wq_b` to L3 MXFP4 on GPU at startup (~7 ms, ~0.79 GiB/rank) with `{e0, e0-1}` block-32 MSE search while keeping layers `0, 1, 39` in exact FP8 and keeping prefill & wide batches 100% FP8.
   - Cuts 8-row verify step by `-3.9 ms` (`26.7 → 22.8 ms`), lifting 1-user chat `147.6 →` **`158.0 tok/s` (peak `178.3`)**, 1-user code `224.7 →` **`259.0 tok/s` (peak `287.5`)**, 4K long-out `233.1 →` **`267.7 tok/s`**, and 961K decode `159.4 →` **`199.3 tok/s` (`+25.1%`)**.
3. **Wave 4A (`ec71fb7`) — 32 Slots, 128-Row Wide Spec Graph, 64-Bit `ctl` & Parallel Short-Prompt Prefill (`DSGB10_BATCH_PREFILL=512,4`):**
   - Raises `kMaxSlots=32` (`4× 1M + 28× 128K = 60` units), `ops::kMaxSess=32`, `kMaxRows=128` (`DSGB10_WIDE=128`, 12 wide buckets, 64-row LM-head chunking, 2-pass `draft_batch_wide` for `S=17..32`), packs 64-bit `ctl` into the existing 16-byte header, and batches simultaneous cold short prompts (including cold `base_session_id` forks) through `kCmdBatchTf`.
   - Expands Goodput SLO (`TTFT p95 < 2s` & `per-stream > 15 tok/s`) to **32 streams on BOTH Thinking OFF (`708.6 tok/s`, `25.0`/s, `1.18 s` TTFT p95) and Thinking ON (`674.7 tok/s`, `23.2`/s, `1.77 s` TTFT p95)** — **2.67× Wave 3 Goodput**, cutting multi-user TTFT by up to `3.0×`.

### Headline Progression vs Baselines

| Workload | Pico v1 | Pico v2 Base (`922dddb1`) | Wave 1 + Hairpin | Wave 3 (`2d77627`) | **Wave 4 (`ec71fb7`)** | Gain vs v2 Base |
|---|---:|---:|---:|---:|---:|---:|
| Rank 0 free RAM / RAM session store | — | 11.54 / 7.47 GiB | 22.78 / 12.00 GiB | 22.84 / 12.00 GiB | **22.63 / 12.00 GiB** (`32` slots) | Full **12.00 GiB** cap |
| Cold prefill, 36K (`verify_prefill`) | 10.1K | 10,293 (3.50 s) | 14,080 (2.56 s) | 14,557 (2.47 s) | **16,380 tok/s** (2.20 s) | **+59.1%** |
| Cold prefill, 64K / 128K / 256K / 512K | — | — | — | 14.3–14.5K | **16.1K / 15.9K / 15.6K / 15.3K tok/s** | Linear O(N) scaling |
| Cold / Cached prefill, ~1M (`961K`) | — | — | — | 13,447 (`71.4 s`) / `0.330 s` | **14,399 (`66.7 s`) / 0.274 s (3.51M eff tok/s)** | **243.5×** cached |
| Decode @ ~1M (`961K`) | — | — | — | 159.4 tok/s | **199.3 tok/s** | **+25.1%** vs W3 |
| 1-user Chat (`c1 9`, `t=0`) | 83.1 | 84.4 | 112.7 | 147.6 (pk 167.5) | **158.0 tok/s** (peak **178.3**) | **+87.2%** |
| 1-user Code (`c1 9`, `t=0`) | 147.4 | 146.7 | 176.5 | 224.7 (pk 242.1) | **259.0 tok/s** (peak **287.5**) | **+76.5%** |
| 8 distinct users (`bench_t`) | 267 | 330.3 | 354.5 | 430.3 | **448.6 tok/s** (`405.9` std) | **+35.8%** |
| 16 concurrent streams (`standard_bench` OFF) | 322 | 409.5 | 451.3 | 413.6 (`544.4` `bench_t`) | **544.7 tok/s** (`774 ms` p95) | **+33.0%** |
| **32 streams Goodput OFF (`standard_bench`)** | — | — | — | — *(FAIL >16)* | **708.6 tok/s** (`25.0`/s, `1.18 s` p95) | **PASS @ 32u** |
| **32 streams Goodput ON (`standard_bench`)** | — | — | — | — *(12u cap)* | **674.7 tok/s** (`23.2`/s, `1.77 s` p95) | **PASS @ 32u** |

---

## 1. Run Configuration

| Field | Value |
|---|---|
| **Inference Engine & Version** | Pico v2 (`dsgb10_rank` + `dsfront`), `spark-max` Wave 4 commit `ec71fb7` |
| **Hardware & Interconnect** | 4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified LPDDR5X each, 512 GiB aggregate), 200G ConnectX-7 switchless ring with hardware ASIC hairpin (`DSGB10_RING_DIRECT=3`, `DSGB10_RING_RSBAL=1`) |
| **Model & Weight Quantization** | `DeepSeek-V4.1-Flash-1017` (Keys `wo_b` L10–35 overlay): **FP8 E4M3** (32×32 `ue8m0`) prefill/wide dense; startup GPU MSE-optimal **MXFP4 L3** decode dense (`L=2..38`; `L=0,1,39` exact FP8); **MXFP4 E2M1** routed MoE; **BF16** embed/LM head (4-bit exponent-coded); **MXFP4** drafter head + **FP8** Markov head |
| **KV Cache Quantization** | **FP8 E4M3** sliding-window ring (128 slots/layer) + **MXFP4** compressed KV cache + **FP4** indexer keys |
| **Attention & Prefill Flags** | `DSGB10_PF_DP=1`, `DSGB10_PF_SH=1`, `DSGB10_PF_ATTN32=3` (488T NVFP4 sparse QK + FP8 window QK + FP16 PV), `DSGB10_PF_WOA_FP8=1` (fused MXFP8 out + 244T FP8 `wo_a`), `DSGB10_PF_MOE_FP4=1` (488T MXFP4 MoE prefill + half-size `agF`), `DSGB10_PF_MHC_PARTS=1`, `DSGB10_PF_MOE_AT=10`, `DSGB10_PF_MOE_AT_BF16=1`, `DSGB10_PF_MOE_BF16RS=1`, `DSGB10_PF_RSB=8,8,8` |
| **Decode, Spec & Concurrency Flags** | `--max-ctx 1048576 --slots 32 --big-slots 4`, `DSGB10_WIDE=128`, `DSGB10_BATCH_PREFILL=512,4`, `DSGB10_DEC_FP4=15`, `DSGB10_DEC_FP4_SKIP=2`, 3-block DSpark (`dspark-ablit`), `cfmlp_wave3.bin`, `DSGB10_CERT=1`, `DSGB10_DRAFT_MAX=7`, `DSGB10_DRAFT_DYN=3`, `DSGB10_RELAX_P=0.005`, `DSGB10_RELAX_THRESH=0.05`, `DSGB10_RELAX_MAXT=0.25`, `DSGB10_RELAX_TGAP=1.8`, `DSGB10_RELAX_NOREP=2048`, `DSGB10_MOE_PRUNE=0.14,4,1.0,1,0`, `DSGB10_OEA=1,24,9`, `DSGB10_MOE_PRUNE_WIDE=0.0,2,1` |
| **Sampling Parameters** | `temperature=0.0`, `top_p=1.0`, `top_k=0`, `min_p=N/A` |
| **Prefix Caching State** | **ON** (`DSGB10_REUSE_EXACT=1`, `12.00 GiB`/rank RAM store + `32.0 GiB`/rank NVMe spill tier; `96%–99.96%` hit rate) |

---

## 2. Speed, Concurrency & Goodput

### 2A. Concurrency Sweep — Thinking OFF (`max_tokens=512`, `t=0.0`)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Cluster RAM (GiB) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|:---:|
| 1 | 235.7 (235.7) | 220.2 | 0.430 | 141.4 / 141.4 / 141.4 | 3.38 / 10.36 | 445.1 | **PASS** |
| 2 | 124.0 (120.9) | 233.4 | 0.456 | 212.4 / 275.7 / 281.3 | 6.27 / 15.79 | 445.1 | **PASS** |
| 4 | 76.7 (72.1) | 276.0 | 0.539 | 314.4 / 314.9 / 315.0 | 9.95 / 39.59 | 445.2 | **PASS** |
| 8 | 55.0 (52.8) | 405.9 | 0.793 | 405.1 / 406.0 / 406.0 | 13.34 / 42.76 | 445.3 | **PASS** |
| 12 | 45.8 (43.7) | 494.8 | 0.966 | 691.2 / 693.7 / 694.0 | 14.71 / 54.64 | 445.6 | **PASS** |
| 16 | 38.4 (35.9) | 544.7 | 1.064 | 771.2 / 773.7 / 773.8 | 17.82 / 68.76 | 445.6 | **PASS** |
| 20 | 32.1 (30.0) | 570.0 | 1.113 | 895.2 / 899.4 / 900.8 | 22.87 / 75.65 | 445.6 | **PASS** |
| 24 | 29.2 (27.0) | 613.8 | 1.199 | 1079.5 / 1085.7 / 1087.7 | 24.68 / 81.14 | 445.6 | **PASS** |
| **32** | **25.0 (23.3)** | **708.6** | **1.384** | **1171.1 / 1176.7 / 1177.6** | **29.51 / 88.92** | **445.6** | **PASS (MAX GOODPUT)** |

### 2B. Concurrency Sweep — Thinking ON (`max_tokens=768`, `t=0.0`)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Cluster RAM (GiB) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|:---:|
| 1 | 197.8 (197.8) | 189.2 | 0.246 | 166.9 / 166.9 / 166.9 | 4.06 / 10.51 | 445.7 | **PASS** |
| 2 | 105.0 (100.8) | 197.2 | 0.257 | 249.2 / 323.6 / 330.2 | 7.72 / 22.51 | 445.7 | **PASS** |
| 4 | 66.7 (66.0) | 253.1 | 0.330 | 416.0 / 637.7 / 657.6 | 12.14 / 37.35 | 445.7 | **PASS** |
| 8 | 43.4 (42.3) | 326.5 | 0.425 | 661.1 / 661.8 / 661.9 | 20.61 / 42.95 | 445.7 | **PASS** |
| 12 | 38.1 (36.4) | 422.7 | 0.550 | 684.1 / 686.2 / 686.3 | 21.58 / 61.56 | 445.9 | **PASS** |
| 16 | 34.1 (32.0) | 491.7 | 0.640 | 1005.7 / 1010.8 / 1011.7 | 23.44 / 69.76 | 445.9 | **PASS** |
| 20 | 30.8 (29.1) | 572.5 | 0.746 | 1263.2 / 1268.2 / 1268.2 | 26.66 / 78.19 | 445.9 | **PASS** |
| 24 | 28.0 (26.7) | 610.3 | 0.795 | 1463.6 / 1467.9 / 1468.5 | 29.12 / 84.87 | 446.0 | **PASS** |
| **32** | **23.2 (22.2)** | **674.7** | **0.879** | **1763.7 / 1770.4 / 1770.9** | **34.29 / 98.20** | **446.1** | **PASS (MAX GOODPUT)** |

### 2C. Context Depth Sweep — Cold Prefill, Prefix-Cached Prefill & Decode (`0K → ~1M`)

| Context Depth | Exact Prompt Tokens | Cold Prefill (tok/s) | Cold TTFT (s) | Cache Hit | Cached TTFT (s) | Cached Eff. Prefill (tok/s) | Decode at Depth (tok/s) | Cluster RAM (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0K (OFF) | 37 | 300.0 | 0.123 | — | — | — | **200.5** | 446.1 |
| 16K (OFF) | 13,794 | 14,000.2 | 0.985 | 97% | **0.204** | 67,551 | **216.4** | 446.1 |
| 32K (OFF) | 27,655 | 14,060.7 | 1.967 | 96% | **0.248** | 111,557 | **216.0** | 446.2 |
| 64K (OFF / ON) | 55,477 / 55,502 | **15,646.0 / 16,124.5** | 3.546 / 3.442 | 100% | **0.194 / 0.192** | 286,111 | **212.7 / 190.5** | 446.3 |
| 128K (OFF) | 110,800 | **15,886.1** | 6.975 | 100% | **0.198** | 560,729 | **205.0** | 446.5 |
| 256K (OFF) | 221,580 | **15,552.6** | 14.247 | 100% | **0.217** | 1,019,227 | **199.8** | 446.7 |
| 512K (OFF) | 443,622 | **15,339.5** | 28.920 | 100% | **0.222** | 2,001,001 | **209.8** | 447.1 |
| 813K (OFF) | 812,771 | **14,656.7** | 55.454 | 100% | **0.289** | 2,809,440 | **201.9** | 447.7 |
| **~1M (OFF)** | **960,944** | **14,399.2** | **66.736** | **99.96%** | **0.274** | **3,505,869** | **199.3** | **452.1** |

---

## 3. Reasoning / Thinking Overhead (`standard_bench` Solo & Paired MMLU-Pro 100)

| Metric | Thinking OFF | Thinking ON | Delta / Overhead |
|---|---:|---:|---:|
| **Solo Avg TTFT** (start of stream / `<think>`) | 115.2 ms | 150.9 ms | +35.7 ms |
| **Solo Avg Time to First *Answer* Token (TTFAT)** | **115.2 ms** | **4,037.0 ms** | +3.92 s reasoning wait |
| **Solo Avg Thinking / Answer Tokens** | `0.0` / `555.0` | `731.2` / `200.4` | +731.2 think tok |
| **Solo Avg Wall-Clock Time** | 2.611 s | 5.048 s | **1.93×** |
| **Paired MMLU-Pro 100 Accuracy** | **84.0%** (`84/100`, `1` cut) | **84.0%** (`84/100`, `9` cut) | `0.0 pp` (`p=1.0`) |

---

## 4. Hardware & Memory Limits

- **Steady-state per-rank allocation (`--slots 32 --big-slots 4`, `60` units, `DSGB10_WIDE=128`, `DSGB10_DEC_FP4=15`):**
  - Model weights + DSpark drafter + expert scale codes + coded head + MXFP4 L3 dense copies (~0.79 GiB): `~74.0 GiB`/rank
  - Prefill buffers & DP=4 gathered weights (`8192`-row chunks): `7.07 GiB`/rank
  - CUDA graphs (1M step + copy + 32-entry / 128-row wide batch): `1.86 GiB`/rank
  - RAM session store: full **`12.00 GiB`/rank (`48 GiB` cluster)** + `32.0 GiB`/rank NVMe spill tier
  - Idle headroom after all allocations: **`9–10 GiB` available per Spark** (`0 MiB` swap).
- **Peak cluster memory across the full suite:**
  - Concurrency `1 → 32` (OFF & ON): `445.1 – 446.1 GiB / 512 GiB` (`0.0 MiB` swap)
  - Context `0K → 813K`: `446.1 – 447.7 GiB / 512 GiB` (`0.0 MiB` swap)
  - Context **~1M (`960,944` tok)**: **`452.07 GiB / 512 GiB`** (`0.0 MiB` swap delta, **ZERO OOM / ZERO layer or KV spill**).

---

## 5. Accuracy, IQ Grading & Quality

### 5A. IQ Grading Leaderboard (`t=0.0`, Thinking OFF)

| Suite | Score | Tokens | Wall Time | Aggregate Speed | Wave 3 Baseline |
|---|---:|---:|---:|---:|---:|
| **MMLU-Pro (200 balanced)** | **83.0% (166 / 200)** | 65,787 | 162.8 s | 404.1 tok/s | 83.0% (166/200) |
| **GSM8K (200)** | **97.5% (195 / 200)** | 37,972 | 88.1 s | 430.9 tok/s | 98.0% (196/200) |
| **HumanEval (full 164)** | **95.7% (157 / 164)** | 27,654 | 75.3 s | 367.0 tok/s | 95.7% (157/164) |

### 5B. Long-Context Recall — RULER Suite (`16K – 256K`)

| Depth | Multi-Needle (NIAH-4) | Aggregation (Exact / Near) | Multi-Hop QA | Overall RULER |
|---:|:---:|:---:|:---:|---:|
| 16K | **4/4 (100%)** | 1/3 (3/3 near) | **PASS** | 77.8% |
| 32K | **4/4 (100%)** | 2/3 (3/3 near) | **PASS** | 88.9% |
| 64K | **4/4 (100%)** | 1/3 (3/3 near) | **PASS** | 77.8% |
| 128K | **4/4 (100%)** | 2/3 (3/3 near) | **PASS** | 88.9% |
| **256K** | **4/4 (100%)** | **3/3 (3/3 near)** | **PASS** | **100.0%** |
| **Aggregate** | **20/20 (100%)** | **9/15 exact (15/15 near)** | **5/5 (100%)** | **86.7%** (`100%` MN & QA) |

*(Standalone `verify_prefill.py` 24K needle recall: **PASS (`739184`)** at `15,274 tok/s` / `1.44 s`.)*

### 5C. Exact Perplexity & KL-Divergence vs. Strictly Lossless Baseline

Measured directly from the GPU LM head (`DSGB10_STEP_LOG` + `DSGB10_FORCE_NTOP=20`) on 12 fixed prompts (`2,292` lossless tokens, `t=0.0`):

| Metric | Strictly Lossless Baseline | Wave 3 (`2d77627`) | **Wave 4 (`ec71fb7`)** |
|---|---:|---:|---:|
| **Mean NLL** | `0.11188` | `0.39796` | `0.49596` |
| **Perplexity (`exp(NLL)`)** | **1.1184** | 1.4888 | 1.6421 |
| **Prefill First-Token Forward KL** | `0.0000` | `0.03600 nats` | **`0.04668 nats`** |
| **Matched-Prefix Decode Forward KL** | `0.0000` | `0.14899 nats` | `0.24551 nats` |
| **Mean Exact Greedy Prefix Match** | `192.0 tok` | `6.3 tok` | **`8.4 tok`** |

### 5D. Structured Output, Tool Calling, Spot Checks & 4K–8K+ Degeneration

- **Structured JSON & Tool Calling (`short` & `long`, Thinking OFF & ON):** **100%** across all 4 cells (`3/3 JSON` & `2/2 Tools` in `off_short`, `off_long`, `on_short`, `on_long`).
- **Spot Checks & Concurrent Isolation:**
  - `standard_bench` Spot Check: **6/6 OFF** & **6/6 ON** (up from 4/6 OFF in Wave 3).
  - `HARD_QUALITY (c=10, t=0.0)`: **20/20 PASS** (`344.1 agg tok/s`); `HARD_QUALITY (c=20)`: **18/20** (`375.7 agg tok/s`).
  - `BATCH_QUALITY (9-way)`: **9/9 PASS** (`276.4 agg tok/s`); 32-way concurrent slot-tag isolation: **32/32 exact tags** (0 cross-slot leakage).
- **4K–8K+ Anti-Degeneration (`DSGB10_RELAX_NOREP=2048`):**
  - 4K Long-Out OFF: **PASS** (`4,096 tok` @ **`267.7 tok/s`**, `rep16 = 0.0`).
  - 4K Long-Out ON: **PASS** (`4,096 tok` @ **`251.0 tok/s`**, `rep16 = 0.0173`).
  - 8K Stress (`handbook_8k` / `code_8k`): `6,448 tok` clean `stop` @ `209.0 tok/s` (`2.94%` 8-gram dup) / `8,192 tok` @ **`269.2 tok/s`** (`8.35%` 8-gram dup).

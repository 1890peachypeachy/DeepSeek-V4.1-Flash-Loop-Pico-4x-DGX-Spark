# DeepSeek-V4.1-Flash-1017 on 4× NVIDIA DGX Spark (Pico v2 `spark-max`)

<p align="center">
  <img src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash--1017-0f172a?style=flat-square&labelColor=000000" alt="Model">
  <img src="https://img.shields.io/badge/hardware-4x%20NVIDIA%20DGX%20Spark%20(GB10)-76b900?style=flat-square&labelColor=000000" alt="Hardware">
  <img src="https://img.shields.io/badge/prefill-16.4K%20tok%2Fs%20cold%20%7C%203.51M%20cached-2563eb?style=flat-square&labelColor=000000" alt="Prefill">
  <img src="https://img.shields.io/badge/decode-288%20tok%2Fs%201u%20%7C%20709%20tok%2Fs%2032u-16a34a?style=flat-square&labelColor=000000" alt="Decode">
  <img src="https://img.shields.io/badge/context-1M%20tokens%20(0%20spill)-7c3aed?style=flat-square&labelColor=000000" alt="Context">
  <img src="https://img.shields.io/badge/license-MIT-f59e0b?style=flat-square&labelColor=000000" alt="License">
</p>

Complete, reproducible **4× NVIDIA DGX Spark** recipe and standalone **Pico v2 (`spark-max` Wave 4)** fork for **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** (official or Keys-abliterated `wo_b` L10–35 overlay) over a **switchless 200G ConnectX-7 RoCEv2 ring**:

- **16,380 tok/s** cold prefill at 36K (`16,125` at 64K ON, `15,886` at 128K OFF), **14,657 tok/s** at 813K, and **14,399 tok/s** at **~1M (`960,944` tokens in 66.7 s)** — **0.274 s cached TTFT** (`99.96%` prefix hit, **3.51M eff tok/s**, **243.5× speedup**).
- **158.0 tok/s** single-user chat (peak **178.3**), **259.0 tok/s** single-user code (peak **287.5**, **267.7 tok/s** @ 4K, **269.2 tok/s** @ 8K), **448.6 tok/s** across 8 distinct users, **544.7 tok/s** at 16 streams, and **708.6 tok/s OFF / 674.7 tok/s ON across 32 concurrent streams — both passing Goodput SLO (`TTFT p95 < 2s` & `>15 tok/s`)!**
- **Flat ~200 tok/s 1M-context decode:** **200.5 tok/s** at 0K, **201.9 tok/s** at 813K, and **199.3 tok/s** at **960,944 tokens** with **zero OOM and zero layer or KV disk spill** (`452.1 / 512 GiB` peak cluster unified RAM, `0.0 MiB` swap).
- **Hardware ConnectX-7 ASIC Hairpin (`DSGB10_RING_DIRECT=3`):** Eliminates CPU relays on a switchless 4-Spark ring (`2.30 µs` 2-hop RDMA latency, `13.0 GB/s` per domain, `4.14 TB` hairpinned with **0 drops / 0 software packets**).
- **4-Spark Parallel DSpark Self-Distillation (`training/`) & Wave-3 Gate (`cfmlp_wave3.bin`):** Built-in FP8-STE training scripts to adapt the 3 DSpark drafter blocks (`mtp.0`–`mtp.2`) to any fine-tune or abliterated overlay, paired with a device-side 2,048-token trigram + 32-token bigram anti-repetition guard (`DSGB10_RELAX_NOREP=2048`) delivering loop-free 4K–8K+ outputs (**267.7 tok/s** OFF / **251.0 tok/s** ON @ 4K).
- **Two one-line profiles in `.env`:** `PROFILE=max-speed` (default — Wave 4 maximum TPS, prefill & 32-stream goodput) and `PROFILE=lossless` (strictly exact FP16/BF16 attention & decode, `0.0000` KL, keeping lossless ConnectX-7 hairpin, 32 slots, batch prefill & drafter).

Full benchmark report & raw telemetry: [results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md) · [results/full-bench.json](results/full-bench.json) · [results/kl_comparison.json](results/kl_comparison.json).  
Upstream Pico v2 documentation: [docs/UPSTREAM_PICO_README.md](docs/UPSTREAM_PICO_README.md) · [ds41f-4xgx10-switchless/README.md](ds41f-4xgx10-switchless/README.md).

---

## Headline Performance Progression

| Workload | Pico v1 | Pico v2 Base (`922dddb1`) | Wave 1 + Hairpin | Wave 3 (`2d77627`) | **Wave 4 `spark-max` (`ec71fb7`)** | Gain vs v2 Base |
|---|---:|---:|---:|---:|---:|---:|
| Rank 0 free RAM / RAM session store | — | 11.54 / 7.47 GiB | 22.78 / 12.00 GiB | 22.84 / 12.00 GiB | **22.63 / 12.00 GiB** (`32` slots) | Full **12.00 GiB** cap |
| Cold prefill, 36K (`verify_prefill`) | 10.1K | 10,293 (3.50 s) | 14,080 (2.56 s) | 14,557 (2.47 s) | **16,380 tok/s** (2.20 s) | **+59.1%** |
| Cold prefill, 64K / 128K / 256K / 512K | — | — | — | 14.3–14.5K | **16.1K / 15.9K / 15.6K / 15.3K tok/s** | Linear O(N) scaling |
| Cold / Cached prefill, ~1M (`961K`) | — | — | — | 13,447 (`71.4 s`) / `0.330 s` | **14,399 (`66.7 s`) / 0.274 s (3.51M eff tok/s)** | **243.5×** cached |
| Decode @ ~1M (`961K` context) | — | — | — | 159.4 tok/s | **199.3 tok/s** | **+25.1%** vs W3 |
| 1-user Chat (`c1 9`, `t=0`) | 83.1 | 84.4 | 112.7 | 147.6 (pk 167.5) | **158.0 tok/s** (peak **178.3**) | **+87.2%** |
| 1-user Code (`c1 9`, `t=0`) | 147.4 | 146.7 | 176.5 | 224.7 (pk 242.1) | **259.0 tok/s** (peak **287.5**) | **+76.5%** |
| 8 distinct users (`bench_t`) | 267 | 330.3 | 354.5 | 430.3 | **448.6 tok/s** (`405.9` std) | **+35.8%** (+68.0% vs v1) |
| 16 concurrent streams (`standard_bench` OFF) | 322 | 409.5 | 451.3 | 413.6 (`544.4` `bench_t`) | **544.7 tok/s** (`774 ms` TTFT p95) | **+33.0%** |
| **32 concurrent streams — Goodput OFF** | — | — *(16-slot cap)* | — | — *(FAIL >16)* | **708.6 tok/s** (`25.0`/s, `1.18s` p95, **PASS**) | **2× Goodput cap** |
| **32 concurrent streams — Goodput ON** | — | — *(16-slot cap)* | — | — *(12u cap)* | **674.7 tok/s** (`23.2`/s, `1.77s` p95, **PASS**) | **2.67× Goodput cap** |

---

## Hardware Requirements & Ring Wiring

- **4× NVIDIA DGX Spark** (GB10 `sm_121a`, 128 GiB unified LPDDR5X each, CUDA 13.0+, Ubuntu / DGX OS).
- **4× 200G QSFP112 DAC/AOC cables** wired in a closed switchless ring across both ConnectX-7 domains (`rocep1s0f0`/`f1` and `roceP2p1s0f0`/`f1`) — **no switch required**:
  - `rank 0 f0 ↔ rank 1 f1`, `rank 1 f0 ↔ rank 2 f1`, `rank 2 f0 ↔ rank 3 f1`, `rank 3 f0 ↔ rank 0 f1` (on both Domain 0 and Domain 1).
- Passwordless SSH (`BatchMode=yes`) from rank 0 to ranks 1–3, plus `libibverbs-dev` / `libmlx5-dev` / `iproute2` / `ethtool` for hardware ConnectX-7 hairpin.
- ~200 GiB free NVMe on rank 0 (checkpoint + converted shards) and ~110 GiB free NVMe on ranks 1–3 (72 GiB `rank{r}.dsw` + 3 GiB Engram + 32 GiB spill reserve).

---

## Quick Start

Run every step from **rank 0** (`spark1`) unless noted otherwise.

### 1. Clone & Configure

```bash
git clone https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark.git
cd DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark

cp .env.example .env
cp fleet.conf.example fleet.conf
```

Edit `fleet.conf` with your 4 hostnames, SSH targets (`RANK1_SSH`..`RANK3_SSH`), and ring IPs (`10.20.x.y`).  
Edit `.env` to pick your profile (`PROFILE=max-speed` or `PROFILE=lossless`) and checkpoint variant (`MODEL_VARIANT=official` or `abliterated`).

### 2. Build Engine, Front End & Hairpin Tagger

```bash
./build.sh                  # Adds --with-vision if you want image/video support
```

Builds `dsgb10_rank`, `dsw_convert`, `engram_pack`, `ring_test` (CUDA 13 `sm_121a`), `dsfront` (Rust OpenAI server), and `networking/cx7_tx_tag` (`mlx5dv` RDMA-TX tagger).

### 3. Download, Convert & Distribute Weights

```bash
# Official DeepSeek-V4.1-Flash-1017:
./prepare-weights.sh --official

# Or official + Keys abliterated wo_b L10-35 overlay (drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated):
./prepare-weights.sh --abliterated
```

This downloads the checkpoint, builds `rank0.dsw`–`rank3.dsw` (~72 GiB each), packs Engram shards (`engram-l1/l14`), installs `cfmlp_wave3.bin` + `cfmlp_cml.bin`, generates `$HOME/api-key` if absent, and distributes rank shards to ranks 1–3 over the 200G ring.

### 4. Enable ConnectX-7 Hardware ASIC Hairpin (Recommended, Lossless)

Auto-discover all 16 ConnectX-7 MACs & ring IPs from `fleet.conf`, copy the hairpin bundle to all 4 Sparks, and bring hardware hairpin up (see [docs/HAIRPIN.md](docs/HAIRPIN.md) for systemd persistence and `ring_test` verification):

```bash
bash networking/generate-hairpin-conf.sh ./fleet.conf

# Copy networking/{setup-nic-hairpin.sh,hairpin.conf,cx7_tx_tag} to ~/dsgb10/ on all 4 Sparks, then on each Spark:
sudo bash ~/dsgb10/setup-nic-hairpin.sh up
sudo bash ~/dsgb10/setup-nic-hairpin.sh status   # verify skip_sw in_hw rules + hairpin_queue_size=8192
```

*(Prefer CPU-relay ring without sudo NIC changes? Simply set `USE_HAIRPIN=0` in `.env`.)*

### 5. Start & Verify

```bash
./start.sh
./status.sh
./smoke.sh
```

OpenAI-compatible endpoint: **`http://<RANK0_IP>:8888/v1`** (Bearer token in `$HOME/api-key`, served model ID `DeepSeek-V4.1-Flash-1017`, `1,048,576` max context).

Day-to-day controls:
- `./status.sh` — service health, `/v1/models`, 4-node unified RAM, ConnectX-7 hardware counters.
- `./stop.sh` (or `./stop.sh --forget` to clear kept KV sessions).
- `PROFILE=lossless ./start.sh` — switch to strictly exact FP16/BF16 mode without editing `.env`.

---

## Full 5-Section Local Benchmark & IQ Summary

All numbers below were measured on a 4× NVIDIA DGX Spark cluster running `PROFILE=max-speed` (**Wave 4**, commit `ec71fb7` + self-distilled `dspark-ablit` + `cfmlp_wave3.bin` + `DSGB10_RING_DIRECT=3` + `DSGB10_RELAX_NOREP=2048`). Full details live in [results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md).

### 1. Run Configuration

| Field | Value |
|---|---|
| **Engine & Branch** | Pico v2 (`dsgb10_rank` + `dsfront`), `spark-max` Wave 4 commit `ec71fb7` (14 commits on `Picom-code/pico-dgx-ds4@922dddb1`) |
| **Model & Weight Quant** | `DeepSeek-V4.1-Flash-1017` (Keys abliterated `wo_b` L10–35): **FP8 E4M3** (32×32 `ue8m0`) prefill/wide dense, startup GPU MSE-optimal **MXFP4 L3** decode dense (`L=2..38`; `L=0,1,39` exact FP8), **MXFP4 E2M1** routed MoE, **BF16** embed/head, **MXFP4** drafter head + **FP8** Markov head |
| **KV Cache Quantization** | **FP8 E4M3** sliding window (128 slots/layer) + **MXFP4** compressed KV + **FP4** indexer keys |
| **Wave 4 Prefill / Decode / Concurrency Flags** | `PF_DP=1`, `PF_SH=1`, `PF_ATTN32=3` (488T NVFP4 QK), `PF_WOA_FP8=1` (244T FP8 `wo_a`), `PF_MOE_FP4=1` (488T MXFP4 MoE prefill + half-size `agF`), `PF_MHC_PARTS=1`, `PF_MOE_AT=10`, `DEC_FP4=15`, `DEC_FP4_SKIP=2`, `--slots 32 --big-slots 4`, `WIDE=128`, `BATCH_PREFILL=512,4`, `CF_MLP=cfmlp_wave3.bin`, `CERT=1`, `RELAX_P=0.005`, `RELAX_TGAP=1.8`, `RELAX_NOREP=2048`, `MOE_PRUNE=0.14,4,1.0,1,0`, `OEA=1,24,9`, `MOE_PRUNE_WIDE=0.0,2,1`, `RING_DIRECT=3`, `RING_RSBAL=1` |
| **Sampling / Prefix Cache** | `t=0.0`, `top_p=1.0`, `top_k=0`, `min_p=N/A` · Prefix cache **ON** (`12.00 GiB`/rank RAM + `32.0 GiB`/rank NVMe spill; `96–99.96%` hit rate) |

### 2. Speed, Concurrency, Goodput & 0K → ~1M Context Scaling

#### Concurrency & Goodput — Thinking OFF (`max_tokens=512`, `t=0.0`)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|
| 1 | 235.7 (235.7) | 220.2 | 0.430 | 141.4 / 141.4 / 141.4 | 3.38 / 10.36 | **PASS** |
| 2 | 124.0 (120.9) | 233.4 | 0.456 | 212.4 / 275.7 / 281.3 | 6.27 / 15.79 | **PASS** |
| 4 | 76.7 (72.1) | 276.0 | 0.539 | 314.4 / 314.9 / 315.0 | 9.95 / 39.59 | **PASS** |
| 8 | 55.0 (52.8) | 405.9 *(448.6 `bench_t`)* | 0.793 | 405.1 / 406.0 / 406.0 | 13.34 / 42.76 | **PASS** |
| 12 | 45.8 (43.7) | 494.8 | 0.966 | 691.2 / 693.7 / 694.0 | 14.71 / 54.64 | **PASS** |
| 16 | 38.4 (35.9) | 544.7 | 1.064 | 771.2 / 773.7 / 773.8 | 17.82 / 68.76 | **PASS** |
| 20 | 32.1 (30.0) | 570.0 | 1.113 | 895.2 / 899.4 / 900.8 | 22.87 / 75.65 | **PASS** |
| 24 | 29.2 (27.0) | 613.8 | 1.199 | 1079.5 / 1085.7 / 1087.7 | 24.68 / 81.14 | **PASS** |
| **32** | **25.0 (23.3)** | **708.6** | **1.384** | **1171.1 / 1176.7 / 1177.6** | **29.51 / 88.92** | **MAX GOODPUT (PASS)** |

#### Concurrency & Goodput — Thinking ON (`max_tokens=768`, `t=0.0`)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|
| 1 | 197.8 (197.8) | 189.2 | 0.246 | 166.9 / 166.9 / 166.9 | 4.06 / 10.51 | **PASS** |
| 2 | 105.0 (100.8) | 197.2 | 0.257 | 249.2 / 323.6 / 330.2 | 7.72 / 22.51 | **PASS** |
| 4 | 66.7 (66.0) | 253.1 | 0.330 | 416.0 / 637.7 / 657.6 | 12.14 / 37.35 | **PASS** |
| 8 | 43.4 (42.3) | 326.5 | 0.425 | 661.1 / 661.8 / 661.9 | 20.61 / 42.95 | **PASS** |
| 12 | 38.1 (36.4) | 422.7 | 0.550 | 684.1 / 686.2 / 686.3 | 21.58 / 61.56 | **PASS** |
| 16 | 34.1 (32.0) | 491.7 | 0.640 | 1005.7 / 1010.8 / 1011.7 | 23.44 / 69.76 | **PASS** |
| 20 | 30.8 (29.1) | 572.5 | 0.746 | 1263.2 / 1268.2 / 1268.2 | 26.66 / 78.19 | **PASS** |
| 24 | 28.0 (26.7) | 610.3 | 0.795 | 1463.6 / 1467.9 / 1468.5 | 29.12 / 84.87 | **PASS** |
| **32** | **23.2 (22.2)** | **674.7** | **0.879** | **1763.7 / 1770.4 / 1770.9** | **34.29 / 98.20** | **MAX GOODPUT (PASS)** |

#### Prefill (Cold vs Prefix-Cached) & Decode at Depth (`0K → ~1M`, Thinking OFF)

| Context | Prompt Tokens | Cold Prefill (tok/s) | Cold TTFT (s) | Cache Hit | Cached TTFT (s) | Cached Eff. Prefill (tok/s) | Decode at Depth (tok/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0K | 37 | 300.0 | 0.123 | — | — | — | 200.5 |
| 16K | 13,794 | 14,000.2 | 0.985 | 97% | **0.204** | 67,551 | 216.4 |
| 32K | 27,655 | 14,060.7 | 1.967 | 96% | **0.248** | 111,557 | 216.0 |
| 64K | 55,477 | **15,646.0** *(16,125 ON)* | 3.546 | 100% | **0.194** | 286,111 | 212.7 |
| 128K | 110,800 | **15,886.1** | 6.975 | 100% | **0.198** | 560,729 | 205.0 |
| 256K | 221,580 | **15,552.6** | 14.247 | 100% | **0.217** | 1,019,227 | 199.8 |
| 512K | 443,622 | **15,339.5** | 28.920 | 100% | **0.222** | 2,001,001 | 209.8 |
| 813K | 812,771 | **14,656.7** | 55.454 | 100% | **0.289** | 2,809,440 | **201.9** |
| **~1M** | **960,944** | **14,399.2** | **66.736** | **99.96%** | **0.274** | **3,505,869** | **199.3** |

### 3. Reasoning / Thinking Overhead (`standard_bench` Solo + Paired MMLU-Pro 100)

| Metric | Thinking OFF | Thinking ON | Delta |
|---|---:|---:|---:|
| **Solo TTFT → TTFAT** | `115.2 ms` → `115.2 ms` | `150.9 ms` → **`4,037 ms`** | +3.92 s reasoning wait |
| **Solo Thinking / Answer Tokens** | `0.0` / `555.0` | `731.2` / `200.4` | +731.2 think tok |
| **Solo Wall-Clock Time** | `2.611 s` | `5.048 s` | `1.93×` |
| **Paired MMLU-Pro 100 Accuracy** | **84.0%** (`84/100`, `1` cut) | **84.0%** (`84/100`, `9` cut) | `0.0 pp` (`p=1.0`) |

### 4. Hardware & Memory Limits

| Step | Peak Cluster RAM (GiB / 512) | Swap Delta | OOM / Spill |
|---|---:|---:|---|
| Concurrency `1 → 32` (OFF & ON) | `445.1 – 446.1` | **0.0 MiB** | **None** (`--slots 32`, `60` units pre-allocated) |
| Context `0K → 813K` | `446.1 – 447.7` | **0.0 MiB** | **None** |
| **Context `~1M` (`960,944` tok)** | **`452.1`** (~`113.0`/node) | **0.0 MiB** | **ZERO OOM / ZERO layer or NVMe spill** (`12.00 GiB`/rank RAM store) |

### 5. Accuracy, IQ Grading & Quality

| Benchmark | Result |
|---|---|
| **MMLU-Pro (200 balanced, `t=0`, OFF)** | **83.0%** (`166/200`, `404.1 tok/s`, exact match to Wave 3) |
| **GSM8K (200, `t=0`, OFF)** | **97.5%** (`195/200`, `430.9 tok/s`) |
| **HumanEval (full 164, `t=0`, OFF)** | **95.7%** (`157/164`, `367.0 tok/s`, exact match to Wave 3) |
| **RULER (`16K–256K`)** | **20/20 (100%)** Multi-Needle · **5/5 (100%)** QA · **100.0% overall @ 256K** (`MN=4/4 AGG=3/3 QA=PASS`) |
| **Exact KL & Perplexity vs Strictly Lossless** | Prefill 1st-tok KL **`0.0467 nats`** · Matched-prefix decode KL **`0.2455 nats`** · Exact prefix match **`8.4 tok`** (up from `6.3` in W3) · PPL `1.6421` vs `1.1184` |
| **Structured JSON & Tool Calling (`short` & `long`, ON/OFF)** | **100%** across all 4 cells (`3/3 JSON` & `2/2 Tools` in `off_short`, `off_long`, `on_short`, `on_long`) |
| **Spot Checks & 4K–8K+ Degeneration (`NOREP=2048`)** | **6/6** Spot OFF & **6/6** Spot ON · **20/20** `HARD_QUALITY (c=10)` · **9/9** `BATCH_QUALITY` · **4K Long-Out PASS** OFF (`267.7 tok/s`, `rep16=0.0`) & ON (`251.0 tok/s`) · **8K `code_8k`** @ `269.2 tok/s` |

---

## Optional: 4-Spark DSpark Self-Distillation & Benchmarking

- **Self-Distill DSpark Drafter (`training/`):** If you serve an abliterated or fine-tuned checkpoint, `training/` provides the full 4-Spark parallel FP8-STE distillation and `cfmlp` recalibration pipeline (improving held-out exact & Wave-3 acceptance on the Keys abliterated checkpoint). See [training/README.md](training/README.md).
- **Re-run the 5-Section Benchmark (`bench/`):**
  ```bash
  FLEET=./fleet.conf python3 bench/full_bench.py --out results/my-bench.json --sections all
  ```

---

## Repository Map

| Path | Purpose |
|---|---|
| `.env.example`, `fleet.conf.example` | Cluster, profile (`max-speed` / `lossless`), and 4-Spark ring topology templates |
| `build.sh`, `prepare-weights.sh` | Compile engine/frontend/tagger; download, convert (`--official` / `--abliterated`), and distribute shards |
| `start.sh`, `stop.sh`, `status.sh`, `smoke.sh` | Cluster lifecycle, health/memory/hairpin status, and live smoke checks |
| `vision-enc.sh`, `vision.Dockerfile` | Optional multimodal image & video encoder sidecar (`dsgx10-vision:v2`) |
| `cfmlp_wave3.bin` | Recalibrated Wave-3 speculative confidence MLP gate (`Val BCE 0.592 → 0.371`) |
| `networking/` | ConnectX-7 hardware ASIC hairpin kit (`cx7_tx_tag.c`, `generate-hairpin-conf.sh`, `setup-nic-hairpin.sh`, `cx7-hairpin.service`) |
| `training/` | 4-Spark parallel FP8-STE DSpark drafter self-distillation & CF_MLP recalibration scripts |
| `bench/`, `results/` | 5-section local benchmark harness, GPU LM-head KL evaluator, and verified results |
| `docs/` | [PATCHES.md](docs/PATCHES.md) (`spark-max` commits), [HAIRPIN.md](docs/HAIRPIN.md), [TUNING.md](docs/TUNING.md), [UPSTREAM_PICO_README.md](docs/UPSTREAM_PICO_README.md) |
| `ds41f-4xgx10-switchless/` | Full Pico v2 C++/CUDA/Rust engine with all 14 `spark-max` commits (Waves 1–4) baked in |

---

## Troubleshooting

- **Rank 0 has less free RAM than ranks 1–3 (smaller session store):** Commit `262fccd` automatically evicts Linux page cache from `~/dsgb10` (`engram-src`), `~/.cache/huggingface`, and `ckpt-ablit` at startup. If you store large extra training dumps on rank 0, remove them or `sync && echo 3 | sudo tee /proc/sys/vm/drop_caches` before `./start.sh` so all 4 ranks allocate the full `12.00 GiB` RAM session store.
- **Hairpin `status` shows 0 hardware packets or `ring_test` fails:** Verify `sudo bash setup-nic-hairpin.sh status` shows `in_hw`, `skip_sw`, `hairpin_queue_size=8192`, and `cx7_tx_tag` running on **all 4 Sparks**, and test with Pico stopped:
  ```bash
  cd ds41f-4xgx10-switchless
  DSGB10_RING_DIRECT=3 DSGB10_RING_RSBAL=1 FLEET=../fleet.conf engine/comm/run4.sh engine/build/comm/ring_test
  ```
- **Need bit-exact zero-KL reproducibility:** Run `PROFILE=lossless ./start.sh` (see [docs/TUNING.md](docs/TUNING.md)).

---

## Credits

Full attributions & license notes: [CREDITS.md](CREDITS.md) · [NOTICE](NOTICE).

- **[Andy Shu (`blaesus`)](https://github.com/blaesus/dsgx10)** — Author of **`dsgx10`** (MIT), the from-scratch GB10 C++/CUDA/Rust inference engine (`dsgb10_rank` + `dsfront`), switchless 4× ConnectX-7 RoCE ring runtime, MXFP4/FP8 Blackwell kernels, Engram storage, and DSpark speculative decoding engine that powers everything here.
- **[Patrick Moorhead (`@Picom-code`)](https://github.com/Picom-code/pico-dgx-ds4)** — Author of **`pico-dgx-ds4` (Pico v2)** (MIT), the fork adding 1M context, 16-user concurrency, copy drafts, `DSGB10_OEA`, `DSGB10_CF_MLP`, `DSGB10_CERT`, `DSGB10_END_EARLY`, Gumbel-coupled drafts, L2 prefetch planning, and multimodal vision/video integration. If this repo helps you, please star [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) and [`blaesus/dsgx10`](https://github.com/blaesus/dsgx10)!
- **[DeepSeek AI](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)** — Authors of **`DeepSeek-V4.1-Flash-1017`** (MIT), top-512 sparse attention, Engram memory tables, and the 3-block DSpark MTP speculative drafter.
- **[drowzeys ("Keys")](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated)** — Author of the optional abliterated `wo_b` L10–35 overlay (`keys-DeepSeek-V4.1-Flash-1017-Abliterated`) and foundational DGX Spark DSpark community work.
- **[MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark)** — Recipe structure, transparent benchmark layout, and DGX Spark community leadership (alongside **Tony D (`tonyd2wild`)**, **Rafael Caricio**, **Fraser Price**, **@u1tra_instinct**, and **Anemll** in the broader DGX Spark DeepSeek-V4 ecosystem).
- **[NVIDIA](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)** — DGX Spark (GB10 `sm_121a`), CUDA 13 Blackwell NVFP4/FP8 Tensor Cores, ConnectX-7 `mlx5dv` RDMA-TX flow steering & `tc flower` hardware hairpin offloads, and PyTorch `26.07-py3` container.
- **[Michael De Blok (`@michaeldeblok`)](https://github.com/michaeldeblok) / [Bonelli Systems](https://github.com/bonellisystems)** — `spark-max` Wave 1–4 CUDA/C++ optimizations (14 commits: DP=4 row-sharded prefill, 488-TFLOPS NVFP4 sparse QK `ATTN32=3`, 244-TFLOPS FP8 `wo_a`, 488-TFLOPS MXFP4 MoE prefill + half-size `agF` `PF_MOE_FP4=1`, startup MSE-optimal MXFP4 L3 decode dense weights `DEC_FP4=15,SKIP=2`, 32 slots / 128-row wide spec / 64-bit `ctl` / `BATCH_PREFILL=512,4`, L2 BF16 atomic MoE strip combine, `CERT+RELAX_P`, singleton-aware solo MoE pruning, `kMaxP=24` wide OEA, `NOREP=2048` anti-repetition guard, rank-0 cache eviction), ConnectX-7 hardware ASIC hairpin kit (`cx7_tx_tag` + auto-discovery scripts), 4-Spark parallel FP8-STE DSpark self-distillation pipeline, `cfmlp_wave3.bin`, and 5-section 0K–1M + IQ benchmark suite.

License: **MIT** ([LICENSE](LICENSE)). Third-party notices and model weights retain their respective upstream licenses ([NOTICE](NOTICE)).

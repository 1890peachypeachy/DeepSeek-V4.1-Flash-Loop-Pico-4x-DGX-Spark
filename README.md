# DeepSeek-V4.1-Flash-1017 on 4× NVIDIA DGX Spark (Pico v2 `spark-max`)

<p align="center">
  <img src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash--1017-0f172a?style=flat-square&labelColor=000000" alt="Model">
  <img src="https://img.shields.io/badge/hardware-4x%20NVIDIA%20DGX%20Spark%20(GB10)-76b900?style=flat-square&labelColor=000000" alt="Hardware">
  <img src="https://img.shields.io/badge/prefill-16.5K%20tok%2Fs%20cold%20%7C%203.52M%20cached-2563eb?style=flat-square&labelColor=000000" alt="Prefill">
  <img src="https://img.shields.io/badge/decode-284%20tok%2Fs%201u%20%7C%20702--726%20tok%2Fs%2032u-16a34a?style=flat-square&labelColor=000000" alt="Decode">
  <img src="https://img.shields.io/badge/context-1M%20tokens%20(213%20tok%2Fs,%200%20spill)-7c3aed?style=flat-square&labelColor=000000" alt="Context">
  <img src="https://img.shields.io/badge/license-MIT-f59e0b?style=flat-square&labelColor=000000" alt="License">
</p>

Complete, reproducible **4× NVIDIA DGX Spark** recipe and standalone **Pico v2 (`spark-max` Wave 5)** fork for **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** (official or Keys-abliterated `wo_b` L10–35 overlay) over a **switchless 200G ConnectX-7 RoCEv2 ring**:

- **16,495 tok/s** cold prefill at 36K (`16,295` at 64K ON, `15,977` at 64K OFF, `15,866` at 256K OFF, `15,659` at 512K OFF), **14,872 tok/s** at 813K, and **14,595 tok/s** at **~1M (`960,944` tokens in 65.8 s)** — **0.273 s cached TTFT** (`99.96%` prefix hit, **3.52M eff tok/s**, **241.4× speedup**).
- **253.8 tok/s** single-user standard decode (`266.4–267.4 tok/s` code median, peak **284.1**, **274.5 tok/s** @ 4K, **277.9 tok/s** @ 8K), **453.2 tok/s** across 8 distinct users (`556.3` @ 12u, `646.7` @ 24u), and **702.2–725.7 tok/s OFF / 698.8 tok/s ON across 32 concurrent streams — both passing Goodput SLO (`TTFT p95 < 2s` & `>15 tok/s`)!**
- **Flat 200–233 tok/s 1M-context decode:** **202.4 tok/s** at 0K, **232.7 tok/s** at 256K, **200.8 tok/s** at 813K, and **213.1 tok/s** at **960,944 tokens** with **zero OOM and zero layer or KV disk spill** (`450.55 / 512 GiB` peak cluster unified RAM, `0.0 MiB` swap).
- **Hardware ConnectX-7 ASIC Hairpin (`DSGB10_RING_DIRECT=3`):** Eliminates CPU relays on a switchless 4-Spark ring (`2.30 µs` 2-hop RDMA latency, `13.0 GB/s` per domain, `4.14 TB` hairpinned with **0 drops / 0 software packets**).
- **4-Spark Parallel DSpark Self-Distillation (`training/`), Lossless MXFP4 Drafter (`DRAFT_FP4=1`) & Wave-3 Gate (`cfmlp_wave3.bin`):** Built-in FP8-STE training scripts to adapt the 3 DSpark drafter blocks (`mtp.0`–`mtp.2`) to any fine-tune or abliterated overlay, paired with a device-side 2,048-token trigram + 32-token bigram anti-repetition guard (`DSGB10_RELAX_NOREP=2048`) delivering loop-free 4K–8K+ outputs (**274.5 tok/s** OFF / **241.2 tok/s** ON @ 4K; **277.9 tok/s** @ 8K).
- **Two one-line profiles in `.env`:** `PROFILE=max-speed` (default — Wave 5 maximum TPS, prefill & 32-stream goodput, `0.0241` nats prefill KL) and `PROFILE=lossless` (strictly exact FP16/BF16 attention & decode, `0.0000` KL, keeping lossless ConnectX-7 hairpin, `DSGB10_DRAFT_FP4=1`, 32 slots, single-pass 32-entry wide drafter & `kFlagNoHead` batch prefill).

Full benchmark report & raw telemetry: [results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md) · [results/full-bench.json](results/full-bench.json) · [results/kl_comparison.json](results/kl_comparison.json).  
Upstream Pico v2 documentation: [docs/UPSTREAM_PICO_README.md](docs/UPSTREAM_PICO_README.md) · [ds41f-4xgx10-switchless/README.md](ds41f-4xgx10-switchless/README.md).

---

## Headline Performance Progression

| Workload | Pico v1 | Pico v2 Base (`922dddb1`) | Wave 3 (`2d77627`) | Wave 4 (`ec71fb7`) | **Wave 5 `spark-max` (`9bed77c`)** | Gain vs v2 Base |
|---|---:|---:|---:|---:|---:|---:|
| Rank 0 free RAM / RAM session store | — | 11.54 / 7.47 GiB | 22.84 / 12.00 GiB | 22.63 / 12.00 GiB | **22.55 / 12.00 GiB** (`32` slots, `-1.5 GiB` peak) | Full **12.00 GiB** cap |
| Cold prefill, 36K (`verify_prefill`) | 10.1K | 10,293 (3.50 s) | 14,557 (2.47 s) | 16,380 (2.20 s) | **16,495 tok/s** (2.18 s) | **+60.3%** |
| Cold prefill, 64K / 128K / 256K / 512K | — | — | 14.3–14.5K | 16.1K / 15.9K / 15.6K / 15.3K | **16.3K / 15.8K / 15.9K / 15.7K tok/s** | Linear O(N) scaling |
| Cold / Cached prefill, ~1M (`961K`) | — | — | 13,447 (`71.4 s`) / `0.330 s` | 14,399 (`66.7 s`) / `0.274 s` | **14,595 (`65.8 s`) / 0.273 s (3.52M eff tok/s)** | **241.4×** cached |
| Decode @ ~1M (`961K` context) | — | — | 159.4 tok/s | 199.3 tok/s | **213.1 tok/s** (`232.7` @ 256K) | **+33.7%** vs W3 |
| 1-user Std OFF (`c=1` / `4K` / `8K`) | — | — | — / 233.1 / 258.5 | 235.7 / 267.7 / 269.2 | **253.8 / 274.5 / 277.9 tok/s** | **+18.1** over W4 |
| 1-user Code (`c1 9`, `t=0`) | 147.4 | 146.7 | 224.7 (pk 242.1) | 259.0 (pk 287.5) | **266.4–267.4 tok/s** (peak **284.1**) | **+82.3%** |
| 8 distinct users (`bench_t` / `std`) | 267 | 330.3 | 430.3 | 448.6 (`405.9` std) | **453.2 tok/s** (`438.8` std) | **+37.2%** |
| **32 concurrent streams — Goodput OFF** | — | — *(16-slot cap)* | — *(FAIL >16)* | 708.6 (`25.0`/s, `1.18s` p95) | **702.2–725.7 tok/s** (`25.1–26.0`/s, `1.22s` p95, **PASS**) | **2× Goodput cap** |
| **32 concurrent streams — Goodput ON** | — | — *(16-slot cap)* | — *(12u cap)* | 674.7 (`23.2`/s, `1.77s` p95) | **698.8 tok/s** (`23.6`/s, `1.66s` p95, **PASS**) | **2.67× Goodput cap** |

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

All numbers below were measured on a 4× NVIDIA DGX Spark cluster running `PROFILE=max-speed` (**Wave 5**, commit `9bed77c` + self-distilled `dspark-ablit` + `cfmlp_wave3.bin` + `DSGB10_RING_DIRECT=3` + `DSGB10_RELAX_NOREP=2048` + `DSGB10_COPY=0`). Full details live in [results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md).

### 1. Run Configuration

| Field | Value |
|---|---|
| **Engine & Branch** | Pico v2 (`dsgb10_rank` + `dsfront`), `spark-max` Wave 5 commit `9bed77c` (17 commits on `Picom-code/pico-dgx-ds4@922dddb1`) |
| **Model & Weight Quant** | `DeepSeek-V4.1-Flash-1017` (Keys abliterated `wo_b` L10–35): **FP8 E4M3** (32×32 `ue8m0`) prefill/wide dense + **MXFP4** `wo_b` prefill (`L=2..19`), startup GPU MSE-optimal **MXFP4 L3** decode dense (`L=2..38`; `L=0,1,39` exact FP8) + **FP8-L1** decode router gate (`L=2..38`), **MXFP4 E2M1** routed MoE, **BF16** embed/head, **MXFP4** drafter head & shared experts (`DSGB10_DRAFT_FP4=1`) + **FP8** Markov head |
| **KV Cache Quantization** | **FP8 E4M3** sliding window (128 slots/layer) + **MXFP4** compressed KV + **FP4** indexer keys |
| **Wave 5 Prefill / Decode / Concurrency Flags** | `PF_DP=1`, `PF_SH=1`, `PF_ATTN32=3` (488T NVFP4 QK), `PF_WOA_FP8=1` (244T FP8 `wo_a` w/ FP4 epilogue), `PF_DENSE_FP4=4` (488T MXFP4 `wo_b`), `PF_MOE_FP4=1` (`sO`-coalesced 488T MXFP4 MoE + half-size `agF`), `PF_MHC_PARTS=1`, `PF_MOE_AT=10`, `DEC_FP4=15`, `DEC_FP4_SKIP=2`, `DEC_GATE=1`, `DRAFT_FP4=1`, `COPY=0`, `--slots 32 --big-slots 4`, `WIDE=128` (`kWideEnts=32`), `BATCH_PREFILL=512,4` (`kFlagNoHead`), `CF_MLP=cfmlp_wave3.bin`, `CERT=1`, `RELAX_P=0.005`, `RELAX_TGAP=1.8`, `RELAX_NOREP=2048`, `MOE_PRUNE=0.14,4,1.0,1,0`, `OEA=1,24,9`, `MOE_PRUNE_WIDE=0.0,2,1`, `RING_DIRECT=3`, `RING_RSBAL=1` |
| **Sampling / Prefix Cache** | `t=0.0`, `top_p=1.0`, `top_k=0`, `min_p=N/A` · Prefix cache **ON** (`12.00 GiB`/rank RAM + `32.0 GiB`/rank NVMe spill; `96–99.96%` hit rate) |

### 2. Speed, Concurrency, Goodput & 0K → ~1M Context Scaling

#### Concurrency & Goodput — Thinking OFF (`max_tokens=512`, `t=0.0`)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|
| 1 | 253.8 (253.8) | 235.1 | 0.459 | 149.1 / 149.1 / 149.1 | 3.32 / 7.39 | **PASS** |
| 2 | 124.5 (124.4) | 232.9 | 0.455 | 209.6 / 271.2 / 276.7 | 5.87 / 19.20 | **PASS** |
| 4 | 76.4 (74.2) | 290.1 | 0.567 | 341.4 / 528.1 / 544.9 | 9.98 / 36.11 | **PASS** |
| 8 | 60.1 (57.7) | 438.8 *(453.2 `bench_t`)* | 0.857 | 512.5 / 513.9 / 514.1 | 12.41 / 40.95 | **PASS** |
| 12 | 52.1 (47.4) | 556.3 | 1.087 | 632.3 / 633.7 / 634.0 | 13.99 / 38.31 | **PASS** |
| 16 | 40.1 (34.6) | 527.7 *(633.6 peak)* | 1.031 | 730.5 / 735.5 / 735.8 | 17.12 / 69.26 | **PASS** |
| 20 | 34.8 (32.0) | 607.1 | 1.186 | 866.1 / 870.8 / 872.2 | 19.04 / 70.80 | **PASS** |
| 24 | 30.8 (28.4) | 646.7 | 1.263 | 1014.6 / 1020.8 / 1022.0 | 22.57 / 75.88 | **PASS** |
| **32** | **25.1 (23.1)** | **702.2** *(725.7–825.9 peak)* | **1.371** | **1208.8 / 1216.1 / 1216.6** | **29.28 / 85.31** | **MAX GOODPUT (PASS)** |

#### Concurrency & Goodput — Thinking ON (`max_tokens=768`, `t=0.0`)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Event ITL p50 / p95 (ms) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|
| 1 | 207.8 (207.8) | 198.4 | 0.258 | 165.0 / 165.0 / 165.0 | 4.01 / 10.21 | **PASS** |
| 2 | 110.1 (106.7) | 208.3 | 0.271 | 246.6 / 319.0 / 325.5 | 7.46 / 21.79 | **PASS** |
| 4 | 66.2 (65.0) | 252.6 | 0.329 | 408.0 / 630.8 / 650.8 | 12.48 / 37.42 | **PASS** |
| 8 | 43.4 (41.8) | 322.9 | 0.420 | 646.4 / 647.9 / 648.0 | 20.81 / 43.49 | **PASS** |
| 12 | 38.3 (36.0) | 416.0 | 0.542 | 827.6 / 830.8 / 831.0 | 21.45 / 61.55 | **PASS** |
| 16 | 35.3 (33.2) | 510.0 | 0.664 | 955.6 / 957.8 / 958.1 | 23.35 / 70.45 | **PASS** |
| 20 | 32.4 (31.1) | 593.5 | 0.773 | 1176.9 / 1183.1 / 1183.8 | 25.54 / 75.39 | **PASS** |
| 24 | 28.9 (27.4) | 636.8 | 0.829 | 1368.5 / 1375.1 / 1375.4 | 27.99 / 82.42 | **PASS** |
| **32** | **23.6 (22.2)** | **698.8** | **0.910** | **1654.5 / 1662.7 / 1662.9** | **33.95 / 95.82** | **MAX GOODPUT (PASS)** |

#### Prefill (Cold vs Prefix-Cached) & Decode at Depth (`0K → ~1M`, Thinking OFF)

| Context | Prompt Tokens | Cold Prefill (tok/s) | Cold TTFT (s) | Cache Hit | Cached TTFT (s) | Cached Eff. Prefill (tok/s) | Decode at Depth (tok/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0K | 37 | 304.2 | 0.122 | — | — | — | 202.4 |
| 16K | 13,794 | 14,006.8 | 0.985 | 96.5% | **0.205** | 67,182 | 197.8 |
| 32K | 27,655 | 14,183.1 | 1.950 | 96.3% | **0.252** | 109,717 | 207.4 |
| 64K | 55,477 | **15,976.7** *(16,295 ON)* | 3.472 | 99.7% | **0.191** | 289,870 | 212.3 |
| 128K | 110,800 | **15,847.1** | 6.992 | 99.8% | **0.195** | 568,765 | 223.2 |
| 256K | 221,580 | **15,866.1** | 13.966 | 99.8% | **0.216** | 1,024,446 | **232.7** |
| 512K | 443,622 | **15,658.9** | 28.330 | 99.95% | **0.225** | 1,975,651 | 204.1 |
| 813K | 812,771 | **14,871.9** | 54.652 | 99.91% | **0.292** | 2,786,221 | **200.8** |
| **~1M** | **960,944** | **14,594.6** | **65.843** | **99.96%** | **0.273** | **3,523,684** | **213.1** |

### 3. Reasoning / Thinking Overhead (`standard_bench` Solo + Paired MMLU-Pro 100)

| Metric | Thinking OFF | Thinking ON | Delta |
|---|---:|---:|---:|
| **Solo TTFT → TTFAT** | `111.7 ms` → `111.7 ms` | `149.7 ms` → **`707.6 ms`** | +0.60 s |
| **Solo Thinking / Answer Tokens** | `0.0` / `554.6` | `910.4` / `87.4` | +910.4 think tok |
| **Solo Wall-Clock Time** | `2.509 s` | `5.447 s` | `2.17×` |
| **Paired MMLU-Pro 100 Accuracy** | **85.0%** (`85/100`, `2` cut) | **81.0%** (`81/100`, `11` cut) | `-4.0 pp` |

### 4. Hardware & Memory Limits

| Step | Peak Cluster RAM (GiB / 512) | Swap Delta | OOM / Spill |
|---|---:|---:|---|
| Concurrency `1 → 32` (OFF & ON) | `441.9 – 442.8` | **0.0 MiB** | **None** (`--slots 32`, `60` units, `DSGB10_COPY=0`) |
| Context `0K → 813K` | `442.9 – 444.4` | **0.0 MiB** | **None** |
| **Context `~1M` (`960,944` tok)** | **`450.55`** (~`112.6`/node) | **0.0 MiB** | **ZERO OOM / ZERO layer or NVMe spill** (`12.00 GiB`/rank RAM store) |

### 5. Accuracy, IQ Grading & Quality

| Benchmark | Result |
|---|---|
| **MMLU-Pro (200 balanced, `t=0`, OFF)** | **83.0%** (`166/200`, **`412.2 tok/s`**, exact match to Wave 3 & Wave 4) |
| **GSM8K (200, `t=0`, OFF)** | **97.5%** (`195/200`, **`451.3 tok/s`**, exact match to Wave 4) |
| **HumanEval (full 164, `t=0`, OFF)** | **95.1%** (`156/164`, **`379.6 tok/s`**) |
| **RULER (`16K–256K`)** | **20/20 (100%)** Multi-Needle · **5/5 (100%)** QA · **15/15 (100%)** near-AGG |
| **Exact KL & Perplexity vs Strictly Lossless** | Prefill 1st-tok KL **`0.0241 nats`** (`-48%` vs W4) · Matched-prefix decode KL **`0.1800 nats`** (`-27%` vs W4) · PPL **`1.6310`** vs `1.1184` |
| **Structured JSON & Tool Calling (`short` & `long`, ON/OFF)** | **100% Tools** (`8/8`) · **91.7% JSON** (`11/12`: `3/3` in `off_long`, `on_short`, `on_long`; `2/3` `off_short`) |
| **Spot Checks & 4K–8K+ Degeneration (`NOREP=2048`)** | **5/6** Spot OFF & **6/6** Spot ON · **20/20** `HARD_QUALITY (c=20)` (`424.2 tok/s`) · **9/9** `BATCH_QUALITY` · **4K Long-Out PASS** OFF (`274.5 tok/s`) & ON (`241.2 tok/s`) · **8K `code_8k`** @ **`277.9 tok/s`** |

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
| `ds41f-4xgx10-switchless/` | Full Pico v2 C++/CUDA/Rust engine with all 17 `spark-max` commits (Waves 1–5) baked in |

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

See [CREDITS.md](CREDITS.md) and [NOTICE](NOTICE) for full attributions to DeepSeek AI, Pico (`Picom-code/pico-dgx-ds4`), and Keys (`drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated`).

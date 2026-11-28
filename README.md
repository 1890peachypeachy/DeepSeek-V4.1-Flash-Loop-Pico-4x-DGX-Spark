# DeepSeek-V4.1-Flash-1017 on 4× NVIDIA DGX Spark (Pico v2 `spark-max`)

<p align="center">
  <img src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash--1017-0f172a?style=flat-square&labelColor=000000" alt="Model">
  <img src="https://img.shields.io/badge/hardware-4x%20NVIDIA%20DGX%20Spark%20(GB10)-76b900?style=flat-square&labelColor=000000" alt="Hardware">
  <img src="https://img.shields.io/badge/prefill-14.5K%20tok%2Fs%20cold%20%7C%202.91M%20cached-2563eb?style=flat-square&labelColor=000000" alt="Prefill">
  <img src="https://img.shields.io/badge/decode-258%20tok%2Fs%201u%20%7C%20544%20tok%2Fs%2016u-16a34a?style=flat-square&labelColor=000000" alt="Decode">
  <img src="https://img.shields.io/badge/context-1M%20tokens%20(0%20spill)-7c3aed?style=flat-square&labelColor=000000" alt="Context">
  <img src="https://img.shields.io/badge/license-MIT-f59e0b?style=flat-square&labelColor=000000" alt="License">
</p>

Complete, reproducible **4× NVIDIA DGX Spark** recipe and standalone **Pico v2 (`spark-max`)** fork for **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** (official or Keys-abliterated `wo_b` L10–35 overlay) over a **switchless 200G ConnectX-7 RoCEv2 ring**:

- **14,557 tok/s** cold prefill at 36K, flat **14.3–14.5K tok/s** through 512K, and **13,447 tok/s** at **~1M (`960,427` tokens in 71.4 s)** — **0.330 s cached TTFT** (`99.9%` prefix hit, **2.91M eff tok/s**, **216× speedup**).
- **147.6 tok/s** single-user chat (peak **167.5**), **224.7 tok/s** single-user code (peak **242.1**, **258.5 tok/s** at 8K), **430.3 tok/s** across 8 distinct users, and **544.4 tok/s** across 16 distinct users.
- **Flat 1M-context decode:** **159.4 tok/s** (`6.27 ms/tok`) at **960,427 tokens** with **zero OOM and zero layer or KV disk spill** (`111.83 / 121.63 GiB` peak unified RAM, `9.80 GiB` headroom).
- **Hardware ConnectX-7 ASIC Hairpin (`DSGB10_RING_DIRECT=3`):** Eliminates CPU relays on a switchless 4-Spark ring (`2.30 µs` 2-hop RDMA latency, `13.0 GB/s` per domain, `4.14 TB` hairpinned with **0 drops / 0 software packets**).
- **4-Spark Parallel DSpark Self-Distillation (`training/`) & Wave-3 Gate (`cfmlp_wave3.bin`):** Built-in FP8-STE training scripts to adapt the 3 DSpark drafter blocks (`mtp.0`–`mtp.2`) to any fine-tune or abliterated overlay, paired with a device-side 2,048-token trigram + 32-token bigram anti-repetition guard (`DSGB10_RELAX_NOREP=2048`) delivering **0.00% 8-gram duplication on 8,192-token outputs at 258.5 tok/s**.
- **Two one-line profiles in `.env`:** `PROFILE=max-speed` (default — maximum TPS & prefill) and `PROFILE=lossless` (strictly exact FP16/BF16 attention & decode, `0.0000` KL, keeping lossless ConnectX-7 hairpin + drafter).

Full benchmark report & raw telemetry: [results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md) · [results/full-bench.json](results/full-bench.json) · [results/kl_comparison.json](results/kl_comparison.json).  
Upstream Pico v2 documentation: [docs/UPSTREAM_PICO_README.md](docs/UPSTREAM_PICO_README.md) · [ds41f-4xgx10-switchless/README.md](ds41f-4xgx10-switchless/README.md).

---

## Headline Performance Progression

| Workload | Pico v1 | Pico v2 Baseline (`922dddb1`) | Wave 1 + CX7 Hairpin | Wave 2 | **Wave 3 `spark-max` (This Repo)** | Gain vs v2 Baseline |
|---|---:|---:|---:|---:|---:|---:|
| Rank 0 free RAM / RAM session store | — | 11.54 / 7.47 GiB | 22.78 / 12.00 GiB | 22.69 / 12.00 GiB | **22.84 / 12.00 GiB** | Full **12.00 GiB** cap |
| Cold prefill, 36K | 10.1K | 10,293 (3.50 s) | 14,080 (2.56 s) | 14,272 (2.52 s) | **14,557 tok/s** (2.47 s) | **+41.4%** |
| Cold prefill, 128K / 256K / 512K | — | — | — | — | **14,529 / 14,536 / 14,355 tok/s** | Linear O(N) scaling |
| Cold / Cached prefill, ~1M (`960K`) | — | — | — | — | **13,447 tok/s** (`71.4 s`) / **0.330 s** (**2.91M eff tok/s**) | **216×** cached |
| 1-user Chat (`c1 9`, `t=0`) | 83.1 | 84.4 | 112.7 | 122.2–127.3 | **147.6 tok/s** (peak **167.5**) | **+74.9%** |
| 1-user Code (`c1 9`, `t=0`) | 147.4 | 146.7 | 176.5 | 200.0–202.4 | **224.7 tok/s** (peak **242.1**, **258.5** @ 8K) | **+53.2%** |
| 1-user Chat (`t=0.2`, low-temp) | — | 88.6 | 96.5 | 132.9 | **114.8 tok/s** (peak **118.2**) | **+29.6%** (0% 8K loop) |
| 8 distinct users | 267 | 330.3 | 354.5 | 425.5 | **430.3 tok/s** | **+30.3%** (+61.2% vs v1) |
| 16 distinct users | 322 | 409.5 | 451.3 | 527.2 | **544.4 tok/s** | **+33.0%** (+69.1% vs v1) |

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

## Full 5-Section Local Benchmark Summary

All numbers below were measured on a 4× NVIDIA DGX Spark cluster running `PROFILE=max-speed` (`2d77627` + self-distilled `dspark-ablit` + `cfmlp_wave3.bin` + `DSGB10_RING_DIRECT=3` + `DSGB10_RELAX_NOREP=2048`). Full details live in [results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md).

### 1. Run Configuration

| Field | Value |
|---|---|
| **Engine & Branch** | Pico v2 (`dsgb10_rank` + `dsfront`), `spark-max` commit `2d77627` (fork of `Picom-code/pico-dgx-ds4@922dddb1`) |
| **Model & Weight Quant** | `DeepSeek-V4.1-Flash-1017` (Keys abliterated `wo_b` L10–35): **FP8 E4M3** (32×32 `ue8m0`) dense, **MXFP4 E2M1** routed MoE, **BF16** embed/head, **MXFP4** drafter head + **FP8** Markov head |
| **KV Cache Quantization** | **FP8 E4M3** sliding window (128 slots/layer) + **MXFP4** compressed KV + **FP4** indexer keys |
| **Prefill / Spec Flags** | `PF_DP=1`, `PF_SH=1`, `PF_ATTN32=3` (488-TFLOPS NVFP4 sparse QK), `PF_WOA_FP8=1` (244-TFLOPS FP8 `wo_a`), `PF_MHC_PARTS=1`, `PF_MOE_AT=10`, `CF_MLP=cfmlp_wave3.bin`, `CERT=1`, `RELAX_P=0.005`, `RELAX_TGAP=1.8`, `RELAX_NOREP=2048`, `MOE_PRUNE=0.14,4,1.0,1,0`, `OEA=1,24,9`, `MOE_PRUNE_WIDE=0.0,2,1`, `RING_DIRECT=3`, `RING_RSBAL=1` |
| **Sampling / Prefix Cache** | `t=0.0` & `0.2`, `top_p=1.0`, `top_k=0`, `min_p=N/A` · Prefix cache **ON** (`12.00 GiB`/rank RAM + `32.0 GiB`/rank NVMe spill; `97.8–99.9%` hit rate) |

### 2. Speed, Concurrency, Goodput & 0K → ~1M Context Scaling

#### Concurrency & Goodput — Thinking OFF (`max_tokens=512`, `t=0.0`)

| Streams | Per-Stream Med (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Mean ITL/tok (ms) | Event ITL p50 / p95 / p99 (ms) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---:|---|:---:|
| 1 | 230.2 (230.2) | 216.3 | 0.422 | 144.7 / 144.7 / 144.7 | 4.34 | 0.01 / 26.89 / 28.60 | **PASS** |
| 2 | 127.9 (117.2) | 228.9 | 0.447 | 166.0 / 214.1 / 218.4 | 7.87 | 0.01 / 33.16 / 35.66 | **PASS** |
| 4 | 83.4 (69.1) | 264.7 | 0.517 | 281.2 / 430.2 / 442.9 | 12.03 | 0.01 / 44.21 / 45.92 | **PASS** |
| 8 | 47.6 (38.8) | 302.8 | 0.591 | 501.4 / 858.6 / 892.1 | 21.12 | 0.02 / 62.54 / 65.27 | **PASS** |
| 12 | 40.2 (32.3) | 378.0 | 0.738 | 729.0 / 1277.4 / 1326.4 | 25.00 | 0.02 / 80.35 / 83.23 | **PASS** |
| **16** | **32.8 (26.5)** | **413.6** *(**544.4** `bench_t`)* | **0.808** | **958.1 / 1710.7 / 1776.2** | **30.56** | **0.02 / 89.59 / 93.57** | **MAX GOODPUT** |
| 20 | 17.0 (15.7) | 313.2 | 0.612 | 1188.8 / 2139.3 / 2220.5 | 58.96 | 0.02 / 91.81 / 1091.77 | FAIL (queues `>16` slots) |
| 24 | 11.4 (10.6) | 254.6 | 0.497 | 1401.3 / 2563.9 / 2668.9 | 87.92 | 0.02 / 92.40 / 2209.18 | FAIL (`<15 tok/s` & `TTFT>2s`) |

#### Concurrency & Goodput — Thinking ON (`max_tokens=768`, `t=0.0`)

| Streams | Per-Stream Med (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | Mean ITL/tok (ms) | Event ITL p50 / p95 / p99 (ms) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---:|---|:---:|
| 1 | 239.6 (239.6) | 229.0 | 0.298 | 150.5 / 150.5 / 150.5 | 4.17 | 0.01 / 27.11 / 27.95 | **PASS** |
| 2 | 96.7 (95.8) | 185.1 | 0.241 | 218.7 / 283.1 / 288.8 | 10.35 | 0.02 / 31.51 / 33.73 | **PASS** |
| 4 | 64.6 (58.5) | 226.4 | 0.295 | 372.8 / 570.5 / 588.0 | 15.50 | 0.02 / 42.54 / 44.26 | **PASS** |
| 8 | 42.8 (37.8) | 291.8 | 0.380 | 660.2 / 1128.6 / 1169.5 | 23.38 | 32.84 / 46.81 / 64.14 | **PASS** |
| **12** | **34.1 (30.1)** | **351.1** | **0.457** | **957.5 / 1684.7 / 1746.8** | **29.32** | **0.03 / 73.28 / 75.74** | **MAX GOODPUT** |
| 16 | 29.6 (25.9) | 401.4 | 0.523 | 1246.2 / 2219.3 / 2301.3 | 33.75 | 0.03 / 81.76 / 84.35 | FAIL (`TTFT p95 2.22s`) |
| 20 | 15.6 (14.7) | 292.0 | 0.380 | 1538.1 / 2781.5 / 2891.1 | 64.22 | 0.03 / 82.18 / 1144.37 | FAIL (queues `>16` slots) |

#### Prefill (Cold vs Prefix-Cached) & Decode at Depth (`0K → ~1M`)

| Context | Prompt Tokens | Cold Prefill (tok/s) | Cold TTFT (s) | Cache Hit | Cached TTFT (s) | Cached Eff. Prefill (tok/s) | Decode at Depth (tok/s) | Mean ITL/tok (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0K | 32 | 245.4 | 0.130 | — | — | — | 165.7 | 6.03 |
| 16K | 15,707 | 11,936.9 | 1.316 | 97.80% | **0.152** | 103,085 | 229.5 | 4.36 |
| 32K | 31,387 | 13,299.3 | 2.360 | 97.88% | **0.178** | 176,072 | 174.6 | 5.73 |
| 64K | 62,747 | 14,318.2 | 4.382 | 99.55% | **0.150** | 417,565 | 205.9 | 4.86 |
| 128K | 125,467 | 14,528.8 | 8.636 | 99.57% | **0.186** | 674,206 | 158.8 | 6.30 |
| 256K | 250,907 | 14,535.8 | 17.261 | 99.58% | **0.232** | 1,081,231 | 184.2 | 5.43 |
| 512K | 501,787 | 14,355.2 | 34.955 | 99.79% | **0.282** | 1,781,227 | 141.8 | 7.05 |
| **~1M** | **960,427** | **13,446.7** | **71.424** | **99.90%** | **0.330** | **2,912,628** | **159.4** | **6.27** |

### 3. Reasoning / Thinking Overhead (20-Prompt Hard Suite)

| Metric | Thinking OFF | Thinking ON | Delta |
|---|---:|---:|---:|
| **Pass Rate (Quality)** | 17 / 20 (**85.0%**) | **19 / 20 (95.0%)** | **+10.0 pp** |
| **Avg TTFT** (start of `<think>`) | 125.7 ms | 152.2 ms | +26.5 ms |
| **Avg Time to First *Answer* Token** | **125.7 ms** | **1,733.6 ms** (med `1,063 ms`) | **+1,607.9 ms** |
| **Avg Thinking / Answer Tokens** | `0.0` / `335.1` | `310.1` / `78.2` | +310.1 think tok |
| **Avg Total Wall-Clock Time** | 1.591 s | 2.071 s | **1.30×** (+0.48 s/task) |

### 4. Hardware & Memory Limits

| Step | Peak Node Used (GiB) | Min Available Headroom (GiB) | OOM / Spill |
|---|---:|---:|---|
| Concurrency `1 → 24` | 109.5 / 121.69 | ~12.0 | **None** (`--slots 16`, excess queues cleanly) |
| Context `0K → 256K` | 109.69 / 121.69 | 12.00 | **None** |
| Context `512K` | 110.66 / 121.63 | 10.97 | **None** |
| **Context `~1M` (`960,427` tok)** | **111.83 / 121.63** | **9.80** | **ZERO OOM / ZERO layer or NVMe spill** (`8.97 / 12.00 GiB` RAM store peak) |

### 5. Accuracy & Quality

| Benchmark | Result |
|---|---|
| **RULER (`16K–256K`)** | **20/20 (100%)** Multi-Needle NIAH-4 · **5/5 (100%)** Variable Tracking · **5/5 (100%)** Multi-Hop QA · `2/5` Exact Count Aggregation (**91.4% overall**) |
| **Exact KL & Perplexity vs Strictly Lossless** | Prefill 1st-tok KL **`0.0360 nats`** · Matched-prefix decode KL **`0.1490 nats`** · PPL `1.1184` (lossless) vs `1.4888` (`max-speed`) |
| **Structured JSON & Tool Calling (`1K` & `64K`, ON/OFF)** | **20/20 (100%)** tool calls emitted · **19/20 (95%)** strict tool schema adherence · **87.5%** combined across 40 tasks (`100%` Short-OFF, `90%` Long-ON) |
| **Spot Checks & 4K–8K+ Degeneration (`NOREP=2048`)** | `9/9` `t=0`, `9/9` `t=0.2`, `9/9` 9-way batch, `19/20` hard (`c=10` & Thinking ON) · **3/3 CLEAN @ 8K+** (`0.00%` 8-gram dup @ `258.5 tok/s`) |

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
| `ds41f-4xgx10-switchless/` | Full Pico v2 C++/CUDA/Rust engine with all 11 `spark-max` commits baked in |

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
- **[Michael De Blok (`@michaeldeblok`)](https://github.com/michaeldeblok) / [Bonelli Systems](https://github.com/bonellisystems)** — `spark-max` Wave 1–3 CUDA/C++ optimizations (11 commits: DP=4 row-sharded prefill, 488-TFLOPS NVFP4 sparse QK `ATTN32=3`, 244-TFLOPS FP8 `wo_a`, L2 BF16 atomic MoE strip combine, `CERT+RELAX_P`, singleton-aware solo MoE pruning, `kMaxP=24` wide OEA, `NOREP=2048` anti-repetition guard, rank-0 cache eviction), ConnectX-7 hardware ASIC hairpin kit (`cx7_tx_tag` + auto-discovery scripts), 4-Spark parallel FP8-STE DSpark self-distillation pipeline, `cfmlp_wave3.bin`, and 5-section 0K–1M benchmark suite.

License: **MIT** ([LICENSE](LICENSE)). Third-party notices and model weights retain their respective upstream licenses ([NOTICE](NOTICE)).

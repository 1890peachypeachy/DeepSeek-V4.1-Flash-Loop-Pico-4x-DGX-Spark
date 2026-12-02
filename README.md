# DeepSeek-V4.1-Flash-1017 + Native `R5-A@300` Looped Reasoning on 4× NVIDIA DGX Spark (Pico v2)

<p align="center">
  <img src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash--1017-0f172a?style=flat-square&labelColor=000000" alt="Model">
  <img src="https://img.shields.io/badge/loop-R5--A%40300%20depth%3D2%20LoopCD-0ea5e9?style=flat-square&labelColor=000000" alt="Looped Reasoning">
  <img src="https://img.shields.io/badge/hardware-4x%20NVIDIA%20DGX%20Spark%20(GB10)-76b900?style=flat-square&labelColor=000000" alt="Hardware">
  <img src="https://img.shields.io/badge/decode-74.6%20tok%2Fs%20C1%20%7C%20172.5%20tok%2Fs%20C4-16a34a?style=flat-square&labelColor=000000" alt="Decode">
  <img src="https://img.shields.io/badge/LCB%20smoke4-4%2F4%20(100%25)%20in%208.0m-2563eb?style=flat-square&labelColor=000000" alt="LCB smoke4">
  <img src="https://img.shields.io/badge/license-MIT-f59e0b?style=flat-square&labelColor=000000" alt="License">
</p>

Fork of [`bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark`](https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark) (`79577e6`, MIT) adding a **native C++/CUDA port of Jason Titus's [`R5-A@300`](https://github.com/jasontitus/dsv41-loop-eval) recurrent-depth loop**, a **float32 Gumbel `+INF` sampler fix**, and **zero-drop switched 200G RoCEv2 Priority 3 PFC (`DSGB10_RING_TC=106`)** on **4× NVIDIA DGX Spark (`TP=4`)**:

- **`74.6 tok/s` C1 decode** (`7.1×` faster than vLLM eager `10.5 tok/s`, `4.9×` faster than stock vLLM `15.3 tok/s`) and **`172.5 tok/s` C4 aggregate** (`9,776 tok/s` prefill at 13.5K) while running **2 recurrent passes over layers 24–35 + `LoopCD-Hidden` (`ω=0.3`)** with **CUDA graphs, fast NVMe Engram, and lossless DSpark speculative decoding intact**.
- **`4/4` (`100%`) on LiveCodeBench v6 `smoke4` (`0` cap hits, `15,996` mean tokens, `8.0 min` wall-clock)** — lifting stock Pico lossless (`3/4`, `10.7 min`, `27,405` mean tokens) to match `R5-A@300` vLLM (`4/4`) at **`5.2×` faster wall-clock time** (`8.0 min` vs `41.3 min`) and **`0` garbage tokens**.
- **Verified `C1–C8` Concurrency:** Smooth batch-graph scaling from `C1` (`74.6 tok/s`) up to `C8` (`138.9 agg tok/s` greedy OFF, `143.5 agg tok/s` sampled ON `temp=1.0`), `30/30` math & `19/20` instruction-following on `qbench`, `20/20` summary facts (`0` stale), and `23/24` `halluc_eval` (`think=off`).
- **Zero-Drop Switched 200G RoCEv2 (`DSGB10_RING_TC=106`):** Maps Pico's RDMA QPs to `DSCP 26` / Priority 3 (`PFC=1`) so switched ConnectX-7 fabrics see `+0` `rx_prio0_buf_discard`, `+0` `out_of_sequence`, and `+0` `packet_seq_err` across all 8 NIC ports.

Full `R5-A@300` loop + RoCEv2 benchmark report: **[results/loop-r5a-300/BENCHMARKS.md](results/loop-r5a-300/BENCHMARKS.md)** · Full credits: **[CREDITS.md](CREDITS.md)**.

---

## Speed, Intelligence & Concurrency Results (4× DGX Spark, TP=4)

### `R5-A@300` Loop vs. Stock Pico Lossless vs. vLLM Eager (`127.0.0.1` isolated benchmarks)

| Engine / Profile | C1 Decode | C4 Agg (`speed_probe`) | Prefill (13.5K) | `qbench` (`math` / `if` / `summary`) | `halluc_eval` (`off` / `on`) | LCB v6 `smoke4` | Mean Tok / Wall Time |
|---|---:|---:|---:|---|---|---:|---|
| **vLLM `T1`** (stock `depth=1`, eager) | `15.3 tok/s` | `45.3 tok/s` | `3,619 tok/s` | `30/30 · 18/20 · 20/20` | `24/24* · 23/24*` | `3/4` (`75%`) | `26,236 tok / 48.0m` |
| **vLLM `T2CD`** (`R5-A@300` `depth=2, ω=0.3`, eager) | `10.5 tok/s` | `33.1 tok/s` | `2,479 tok/s` | `30/30 · 18/20 · 20/20` | `24/24* · 23/24*` | **`4/4` (`100%`)** | `18,929 tok / 41.3m` |
| **Pico Lossless** *(pre-fix Gumbel `+INF`)* | `99.6 tok/s` | `187.9 tok/s` | `18,926 tok/s` | `30/30 · 18/20 · 20/20` | `24/24* · 21/24*` | `0/4` (`0%`) | `23,256 tok / 9.9m` |
| **Pico Max-Speed** *(Gumbel fixed)* | **`180.0 tok/s`** | **`208.7 tok/s`** | `149,500 tok/s` | `28/30 · 18/20 · 20/20` | `23/24 · 18/24` | `0/4` (`0%`) | `30,914 tok / 8.8m` |
| **Pico Lossless** *(Gumbel fixed)* | `100.9 tok/s` | `190.0 tok/s` | **`192,457 tok/s`** | `30/30 · 19/20 · 20/20` | `23/24 · 19/24` | `3/4` (`75%`) | `27,405 tok / 10.7m` |
| **Pico Lossless + `R5-A@300` Loop** (`depth=2, ω=0.3`) | **`74.6 tok/s`** | **`172.5 tok/s`** | `9,776 tok/s` | **`30/30 · 19/20 · 20/20`** | **`23/24 · 20/24`** | **`4/4` (`100%`)** | **`15,996 tok / 8.0m`** |

### Concurrency Scaling (`C1–C8`) — Pico Lossless + `R5-A@300`

| Concurrency | Prompt Workload | Streams OK | Aggregate | Per-Stream Mean |
|---|---|---:|---:|---:|
| `C1` (`speed_probe`, 512 tok) | Greedy `think=off` | `3/3` | `74.6 tok/s` | `74.6 tok/s` |
| `C2` (distinct 256 tok) | Greedy `think=off` | `2/2` | `97.2 tok/s` | `50.0 tok/s` |
| `C4` (distinct 256 tok) | Greedy `think=off` | `4/4` | `118.9 tok/s` (`172.5` shared) | `30.7 tok/s` |
| `C6` (distinct 256 tok) | Greedy `think=off` | `6/6` | `124.7 tok/s` | `24.1 tok/s` |
| `C8` (distinct 256 tok) | Greedy `think=off` | `8/8` | `138.9 tok/s` | `20.6 tok/s` |
| `C8` (distinct 256 tok, sampled) | `think=on`, `temp=1.0`, `seed=42` | `8/8` | **`143.5 tok/s`** | `19.0 tok/s` |

---

## What Changed From Upstream Pico v2 (`79577e6`)

1. **Float32 Gumbel `+INF` Sampler Fix (`engine/model/sample.cu`, `engine/dspark/dspark.cu`):**
   `((float)(h >> 40) + 0.5f) * (1.0f / 16777216.0f)` rounded values near `UINT64_MAX` to `1.0f` in `float32`, causing `-logf(1.0f - u) = +INF` (random garbage/collapse under sampled `temp=1.0` reasoning). Switching to 23-bit mantissa bucketing (`((float)(h >> 41) + 0.5f) * (1.0f / 8388608.0f)`) guarantees `u <= 0.99999994f < 1.0f` across all $2^{23}$ buckets and eliminates `+INF` completely.
2. **Native C++/CUDA `R5-A@300` Recurrent-Depth Loop (`engine/model/loop.h`, `engine/model/loop.cu`, `engine/model/model.cu`, `engine/model/prefill.cu`, `engine/model/state.cu`, `engine/kernels/moe.cu`):**
   - `WorkspaceEntry` fusion, `LoopCD-Hidden` (`ω=0.3`), and all 8 TP-sharded stem LoRAs across layers `24–39` (`wq_a`, `wkv`, `wq_b`, grouped `wo_a`, `wo_b`, `shexp_w1/w3/w2`) inside CUDA-graph-capturable FP32 kernels.
   - 52-ring per-pass sliding-window KV isolation (`40` base layers + `12` pass-1 core layers `L24–35`), including dynamic session snapshot save/restore (`state.cu`).
   - `has_sh` guards added to the three decode MoE epilogues in `engine/kernels/moe.cu` (`k_moe_down`, `k_moe_down_r16`, `k_moe_down_rg`) so disabling the base shared expert to run the LoRA-adapted shared expert never reads uninitialized shared memory.
   - Opt-in via `DSGB10_LOOP_BIN`: leaving it unset preserves stock `depth=1` bit-for-bit (`DSGB10_LOOP_ZERO=2` also verifies `3/3` bit-exact `depth=2` control parity against stock).
3. **Switched 200G RoCEv2 Lossless PFC QoS (`engine/comm/ring.cpp`):**
   Added `DSGB10_RING_TC` (`traffic_class` + `sl`, default `0`). Setting `DSGB10_RING_TC=106` (`DSCP 26`, `sl=3`) moves ConnectX-7 RDMA QPs onto Priority 3 PFC, eliminating Priority 0 tail drops (`+0` discards / `+0` OOS / `+0` seq errors across all 8 NIC ports under `C4` burst load).
4. **Standalone Loop Adapter Packer (`tools/pack_loop_adapter.py`, `tools/download_loop_adapter.sh`):**
   Downloads Jason Titus's `R5-A@300` adapter tarball and packs it into `r5a_loop.bin` (`141,623,344` bytes, FP32, `md5: e3a457e6132d3494288a55d7bda827a3`) with only `torch`, `safetensors`, and `numpy`.

---

## Upstream Base Engine (`bonellisystems` `spark-max` Wave 5)

Everything below from upstream Pico v2 `spark-max` (`79577e6`) remains intact — including `PROFILE=max-speed` and `PROFILE=lossless`, 1M-context slot scaling, DSpark self-distillation (`training/`), ConnectX-7 switchless ASIC hairpin (`networking/`), and the 5-section benchmark suite (`bench/`).

<details>
<summary>Original Upstream Pico v2 `spark-max` Wave 5 Highlights (`79577e6`)</summary>

Complete, reproducible **4× NVIDIA DGX Spark** recipe and standalone **Pico v2 (`spark-max` Wave 5)** fork for **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** (official or Keys-abliterated `wo_b` L10–35 overlay) over a **switchless 200G ConnectX-7 RoCEv2 ring**:

- **16,495 tok/s** cold prefill at 36K (`16,295` at 64K ON, `15,977` at 64K OFF, `15,866` at 256K OFF, `15,659` at 512K OFF), **14,872 tok/s** at 813K, and **14,595 tok/s** at **~1M (`960,944` tokens in 65.8 s)** — **0.273 s cached TTFT** (`99.96%` prefix hit, **3.52M eff tok/s**, **241.4× speedup**).
- **253.8 tok/s** single-user standard decode (`266.4–267.4 tok/s` code median, peak **284.1**, **274.5 tok/s** @ 4K, **277.9 tok/s** @ 8K), **453.2 tok/s** across 8 distinct users (`556.3` @ 12u, `646.7` @ 24u), and **702.2–725.7 tok/s OFF / 698.8 tok/s ON across 32 concurrent streams — both passing Goodput SLO (`TTFT p95 < 2s` & `>15 tok/s`)!**
- **Flat 200–233 tok/s 1M-context decode:** **202.4 tok/s** at 0K, **232.7 tok/s** at 256K, **200.8 tok/s** at 813K, and **213.1 tok/s** at **960,944 tokens** with **zero OOM and zero layer or KV disk spill** (`450.55 / 512 GiB` peak cluster unified RAM, `0.0 MiB` swap).
- **Hardware ConnectX-7 ASIC Hairpin (`DSGB10_RING_DIRECT=3`):** Eliminates CPU relays on a switchless 4-Spark ring (`2.30 µs` 2-hop RDMA latency, `13.0 GB/s` per domain, `4.14 TB` hairpinned with **0 drops / 0 software packets**).
- **4-Spark Parallel DSpark Self-Distillation (`training/`), Lossless MXFP4 Drafter (`DRAFT_FP4=1`) & Wave-3 Gate (`cfmlp_wave3.bin`):** Built-in FP8-STE training scripts to adapt the 3 DSpark drafter blocks (`mtp.0`–`mtp.2`) to any fine-tune or abliterated overlay, paired with a device-side 2,048-token trigram + 32-token bigram anti-repetition guard (`DSGB10_RELAX_NOREP=2048`).

</details>

Full upstream Wave 5 telemetry: [results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md) · [results/full-bench.json](results/full-bench.json) · [results/kl_comparison.json](results/kl_comparison.json).  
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
git clone https://github.com/1890peachypeachy/DeepSeek-V4.1-Flash-Loop-Pico-4x-DGX-Spark.git
cd DeepSeek-V4.1-Flash-Loop-Pico-4x-DGX-Spark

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

*(Prefer CPU-relay ring without sudo NIC changes, or running on a switched 200G RoCEv2 fabric? Set `USE_HAIRPIN=0` in `.env`. On switched ConnectX-7 fabrics with Priority 3 / DSCP 26 PFC, set `--setenv DSGB10_RING_TC=106` in `PICO_EXTRA`.)*

### 4B. Download & Pack the `R5-A@300` Looped Reasoning Adapter

```bash
# Requires torch, safetensors, numpy:
bash tools/download_loop_adapter.sh
# Writes /var/tmp/dsv41-loop/r5a_loop.bin (141,623,344 bytes, md5: e3a457e6132d3494288a55d7bda827a3)
```

Copy `r5a_loop.bin` to the exact same path on all 4 Sparks (e.g. `node1..node3`), then set `PROFILE=lossless` and add the loop flags in `.env`:

```bash
PROFILE=lossless
USE_HAIRPIN=0   # set 1 if using switchless hardware hairpin
PICO_EXTRA="--setenv DSGB10_LOOP_BIN=/var/tmp/dsv41-loop/r5a_loop.bin --setenv DSGB10_LOOP_DEPTH=2 --setenv DSGB10_LOOP_OMEGA=0.3 --setenv DSGB10_LOOP_ZERO=0 --setenv DSGB10_RING_TC=106"
```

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
| `tools/` | Standalone `R5-A@300` adapter downloader & FP32 binary packer (`download_loop_adapter.sh`, `pack_loop_adapter.py`) |
| `bench/`, `results/` | 5-section benchmark suite and verified telemetry (`results/loop-r5a-300/BENCHMARKS.md` + `results/BENCHMARK_REPORT.md`) |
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

See [CREDITS.md](CREDITS.md) and [NOTICE](NOTICE) for full attributions to **Jason Titus (`@jasontitus`)** (`dsv41-loop-eval` `R5-A@300` loop adapter, LoopCD `arXiv:2610.02185`), **Michael De Blok (`@michaeldeblok`) / Bonelli Systems** (`DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark`), **Patrick Moorhead (`@Picom-code`)** (`pico-dgx-ds4`), **Andy Shu (`@blaesus`)** (`dsgx10`), **DeepSeek AI**, **drowzeys ("Keys")**, **MiaAI-Lab**, and **NVIDIA**.

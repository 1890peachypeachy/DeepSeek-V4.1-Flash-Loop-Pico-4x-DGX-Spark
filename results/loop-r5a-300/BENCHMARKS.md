# `R5-A@300` Native Loop + Lossless Pico v2 Benchmarks (4× NVIDIA DGX Spark, TP=4)

Measured on a 4-node NVIDIA DGX Spark cluster (`4×` GB10 `sm_121a`, `128 GiB` unified LPDDR5X per node = `512 GiB` cluster) connected over a switched `200 GbE` ConnectX-7 RoCEv2 fabric (`rocep1s0f1` + `roceP2p1s0f1`, Priority 3 PFC / DSCP 26), serving **`DeepSeek-V4.1-Flash-1017`** (`wo_b` L10–35 abliterated overlay).

All experimental arms were evaluated on an isolated loopback endpoint using identical evaluation scripts and LiveCodeBench v6 `smoke4` parameters (`effort=high`, `max_tokens=32768`, `concurrency=4`, `temperature=1.0`, `top_p=1.0`, `seed=42`).

---

## 1. End-to-End Speed & Intelligence Comparison

| Configuration | C1 Decode | C4 Agg (`speed_probe`) | Prefill (13.5K) | `qbench` (`math` / `if` / `summary`) | `halluc_eval` (`off` / `on`) | LCB v6 `smoke4` | Mean Tok / Wall Time |
|---|---:|---:|---:|---|---|---:|---|
| **vLLM `T1`** (stock `depth=1`, eager) | `15.3 tok/s` | `45.3 tok/s` | `3,619 tok/s` | `30/30 · 18/20 · 20/20` | `24/24* · 23/24*` | `3/4` (`75%`) | `26,236 tok / 48.0 min` |
| **vLLM `T2CD`** (`R5-A@300` `depth=2, ω=0.3`, eager) | `10.5 tok/s` | `33.1 tok/s` | `2,479 tok/s` | `30/30 · 18/20 · 20/20` | `24/24* · 23/24*` | **`4/4` (`100%`)** | `18,929 tok / 41.3 min` |
| **Pico Lossless** (pre-fix Gumbel `+INF`) | `99.6 tok/s` | `187.9 tok/s` | `18,926 tok/s` | `30/30 · 18/20 · 20/20` | `24/24* · 21/24*` | `0/4` (`0%`) | `23,256 tok / 9.9 min` |
| **Pico Max-Speed (Gumbel Fixed)** | **`180.0 tok/s`** | **`208.7 tok/s`** | `149,500 tok/s` | `28/30 · 18/20 · 20/20` | `23/24 · 18/24` | `0/4` (`0%`) | `30,914 tok / 8.8 min` |
| **Pico Lossless (Gumbel Fixed)** | `100.9 tok/s` | `190.0 tok/s` | **`192,457 tok/s`** | `30/30 · 19/20 · 20/20` | `23/24 · 19/24` | `3/4` (`75%`) | `27,405 tok / 10.7 min` |
| **Pico Lossless + `R5-A@300` Loop** (`depth=2, ω=0.3`) | **`74.6 tok/s`** | **`172.5 tok/s`** | `9,776 tok/s` | **`30/30 · 19/20 · 20/20`** | **`23/24 · 20/24`** | **`4/4` (`100%`)** | **`15,996 tok / 8.0 min`** |

Notes:
- **Zero garbage tokens** across all post-fix Pico runs (`Gumbel +INF` eliminated).
- **Pico Lossless + `R5-A@300`** delivers **`7.1×` faster C1 decode** (`74.6` vs `10.5 tok/s`) and **`5.2×` faster C4 / LCB wall-clock** (`8.0m` vs `41.3m`) than vLLM `T2CD`, while matching `4/4` (`100%`) on `smoke4` with even more concise reasoning (`15,996` vs `18,929` mean tokens).
- `halluc_eval` `on` (`20/24`) notes: 4 unanswerable prompts hit `thinking` clarity / refusal style edge cases while `false_premise` scored **`8/8`** and `grounded_context` scored **`8/8`**. In `summary` (`off`: `20/20` facts kept, `0` stale, `0` invented).

---

## 2. LiveCodeBench v6 `smoke4` Per-Problem Breakdown

| Problem | Platform | Pico Lossless (Fixed) | vLLM `T2CD` (`R5-A@300`) | **Pico Lossless + `R5-A@300`** |
|---|---|---|---|---|
| `3674` | LeetCode | PASS (`23,435 tok`, `520.3 s`) | PASS | **PASS (`15,925 tok`, `444.0 s`)** |
| `arc190_d` | AtCoder | PASS (`23,562 tok`, `521.5 s`) | PASS | **PASS (`15,222 tok`, `427.5 s`)** |
| `arc196_b` | AtCoder | PASS (`29,853 tok`, `602.0 s`) | PASS | **PASS (`15,393 tok`, `431.8 s`)** |
| `arc193_b` | AtCoder | FAIL (`32,768` cap, `640.6 s`) | PASS | **PASS (`17,445 tok`, `474.7 s`)** |
| **Total** | **4 hard** | `3/4` (`75%`, `10.7 m` batch) | **`4/4`** (`100%`, `41.3 m`) | **`4/4` (`100%`, `8.0 m` batch)** |

---

## 3. Concurrency Scaling (`C1–C8`) on Pico Lossless + `R5-A@300`

Measured with distinct 256-token prompts per stream (no prefix collapse across streams; greedy `temperature=0.0` `think=off`, plus an 8-way `think=on` sampled batch `temperature=1.0, top_p=1.0, seed=42`):

| Concurrency | Mode | Streams OK | Wall (s) | Aggregate tok/s | Per-Stream Mean |
|---|---|---:|---:|---:|---:|
| `C1` (`speed_probe`, 512 tok) | `think=off`, `t=0` | `3/3` runs | `6.99 s` | `74.6 tok/s` | `74.6 tok/s` |
| `C2` (distinct 256 tok) | `think=off`, `t=0` | `2/2` | `5.27 s` | `97.2 tok/s` | `50.0 tok/s` |
| `C4` (distinct 256 tok) | `think=off`, `t=0` | `4/4` | `8.61 s` | `118.9 tok/s` | `30.7 tok/s` |
| `C4` (`speed_probe` shared prefix) | `think=off`, `t=0` | `4/4` | `5.94 s` | `172.5 tok/s` | `43.1 tok/s` |
| `C6` (distinct 256 tok) | `think=off`, `t=0` | `6/6` | `12.32 s` | `124.7 tok/s` | `24.1 tok/s` |
| `C8` (distinct 256 tok) | `think=off`, `t=0` | `8/8` | `14.74 s` | `138.9 tok/s` | `20.6 tok/s` |
| `C8` (distinct 256 tok, sampled) | `think=on`, `t=1.0` | `8/8` | `14.27 s` | `143.5 tok/s` | `19.0 tok/s` |

- **0** restarts, **0** watchdog aborts, and **0** malformed/weird-script tokens across the full sweep.
- Peak step graphs captured at startup: 1-session step graph (`25,008` nodes, `0.70 GiB`), batch step graph up to 32 entries (`55,588` nodes, `1.36–1.38 GiB`).

---

## 4. Correctness Verification: Offline Parity & Gate 0 Control

- **Exhaustive Float32 Gumbel Sampler Check** (`sample.cu`, `dspark.cu`): Checked all $2^{23}$ bins (`[0 .. 2^23 - 1]` and `UINT64_MAX`): `u in [5.9604645e-08, 0.99999994]` (strictly `< 1.0f`), Gumbel noise finite in `[-2.811541, 16.635532]`.
- **Offline CUDA Kernel Parity** (vs PyTorch `dsv41_loop/math_ops.py` on real `r5a_loop.bin` weights):
  - `loop_entry_apply`: `max_abs_diff = 0.000000` (max magnitude `2.2188`)
  - `loop_cd_hidden`: `max_abs_diff = 0.003906` (1 BF16 ULP at `2.1719`)
  - `wq_b_lora`: `max_abs_diff = 0.000004`
  - `wo_a_lora`: `max_abs_diff = 0.000002`
  - `loop_swiglu`: `max_abs_diff = 0.000000` (max magnitude `23.6250`)
- **Gate 0 Control (`DSGB10_LOOP_DEPTH=2`, `OMEGA=0.0`, `ZERO=2`):**
  - **3/3 bit-exact match** vs stock `depth=1` across greedy prompts + clean `1,279`-token prefill (`4,197 tok/s`), proving exact anchor/reset, 52-ring SWA KV isolation, and CUDA graph capture parity.

---

## 5. Switched 200G RoCEv2 Priority Flow Control Verification (`DSGB10_RING_TC=106`)

Before `DSGB10_RING_TC=106`, `ring.cpp` left `ah_attr.grh.traffic_class = 0`, routing all RDMA traffic through Priority 0 (19 KB RX buffer, `PFC=0`), causing `+11,685` `rx_prio0_buf_discard` and RDMA sequence retries over ~24s of active 202K-context serving.

With `DSGB10_RING_TC=106` (`DSCP 26`, `sl=3`, `PFC=1`, 523 KB RX buffer), under a live 1,024-token C4 burst (`129.2 agg tok/s`) across all 4 Sparks (`8×` active 200G ports):

| Counter (per Spark, sum across `enp1s0f1np1` & `enP2p1s0f1np1` / both HCAs) | Delta Before (`tc=0`, ~24s active) | Delta After (`DSGB10_RING_TC=106`, C4 burst) |
|---|---|---:|
| Priority 3 RX / TX packets per port | ~0 | **`+2,495,208` to `+2,496,034`** |
| `rx_prio0_buf_discard` | `+11,685` (observed on node 0 port 1) | **`+0`** (all 8 ports) |
| `rx_prio3_buf_discard` | `0` | **`+0`** (all 8 ports) |
| `rocep*` / `roceP*` `out_of_sequence` | `+2` to `+4` | **`+0`** (all 8 HCAs) |
| `rocep*` / `roceP*` `packet_seq_err` | `+2` to `+3` | **`+0`** (all 8 HCAs) |
| `rocep*` / `roceP*` `roce_adp_retrans` | ticking up | **`+0`** (all 8 HCAs) |

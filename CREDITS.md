# Credits & Lineage

This repository combines and builds directly on several open-source projects and community breakthroughs for **DeepSeek-V4.1-Flash** on **NVIDIA DGX Spark (GB10)**. Please credit the upstream authors when reusing this fork, scripts, patches, or benchmark numbers.

## Core Inference Engine Lineage

### Andy Shu (`blaesus`) — `dsgx10` (Original Engine)
- Repository: https://github.com/blaesus/dsgx10 (MIT)
- Built the from-scratch C++/CUDA/Rust inference engine (`dsgb10_rank` + `dsfront`), switchless 4× ConnectX-7 RoCEv2 ring runtime, GB10 `sm_121a` MXFP4/FP8 kernels, Engram NVMe tables, and DSpark speculative decoding engine.

### Patrick Moorhead (`@Picom-code`) — `pico-dgx-ds4` (Pico v2)
- Repository: https://github.com/Picom-code/pico-dgx-ds4 (MIT)
- Forked `blaesus/dsgx10` and engineered Pico v2: 1M context window, 16-user multi-stream batching, copy drafts, `DSGB10_OEA`, `DSGB10_CF_MLP`, `DSGB10_CERT`, `DSGB10_END_EARLY`, Gumbel-coupled drafts, L2 prefetch planning, and multimodal image/video encoder integration.
- This repository is forked directly from `Picom-code/pico-dgx-ds4` at commit `922dddb1` with full upstream git history preserved.

## Model & Checkpoint Authors

### DeepSeek AI — `DeepSeek-V4.1-Flash-1017`
- Model: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017 (MIT)
- Model weights, architecture, top-512 sparse attention, Engram tables, 3-block DSpark MTP speculative drafter, and reference encoding (`encoding-1017`).

### drowzeys ("Keys") — Abliterated `wo_b` L10–35 Overlay
- Model overlay: https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated
- GitHub: https://github.com/drowzeys/
- Created the `wo_b_l10_35_1017.safetensors` overlay supported by `./prepare-weights.sh --abliterated` and pioneered DSpark concurrency/abliteration tooling across the DGX Spark community.

## DGX Spark Recipe & Community Inspiration

### MiaAI-Lab
- Repository: https://github.com/MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark (MIT)
- Inspired this repository's clean operator recipe layout, reproducible scripts, and transparent benchmark reporting, plus `sparkDash` tooling for DGX Spark.
- Thanks also to the broader DGX Spark DeepSeek-V4 community contributors credited in MiaAI-Lab's lineage: **Tony D (`tonyd2wild`)**, **Rafael Caricio**, **Fraser Price**, **@u1tra_instinct**, and **Anemll**.

## Hardware & Systems Tooling

### NVIDIA
- NVIDIA DGX Spark (GB10 `sm_121a` Blackwell unified-memory workstation), CUDA 13 native NVFP4/FP8 MMA instructions, ConnectX-7 `mlx5dv` RDMA-TX flow steering & `tc flower skip_sw` hardware ASIC hairpin offloads, and `nvcr.io/nvidia/pytorch:26.07-py3`.

## `spark-max` Contributions (This Repository)

### Michael De Blok (`@michaeldeblok`) / Bonelli Systems (`bonellisystems`)
- **11 `spark-max` engine commits (`7734aab`..`2d77627`):**
  - Rank-0 page-cache eviction restoring the full `12.00 GiB`/rank RAM session store (`262fccd`)
  - DP=4 row-sharded prefill attention, L2 GEMM swizzle, and prefill profiler (`dcf7804`)
  - Overlapped DP shared expert, L2-resident BF16/FP32 atomic MoE strip combine, BF16 reduce-scatter (`904ba7b`)
  - Zero-spill 32-head fused DP sparse attention (`8a290d5`)
  - `CERT` + `RELAX_P` coexistence and low-temp `RELAX_MAXT` (`968bfc2`)
  - `DSGB10_RING_DIRECT=3` direct opposite-rank RDMA for hardware-hairpinned rings (`5791985`)
  - `RELAX_TGAP`, 1-part mHC boundary, and dynamic decode MoE tail pruning (`309c79f`)
  - Blackwell 488-TFLOPS NVFP4 sparse prefill QK (`ATTN32=3`) & wide core-only MoE pruning (`5e69b38`)
  - Fused MXFP8 attention output + 244-TFLOPS FP8 `wo_a` (`WOA_FP8=1`), singleton-aware solo MoE pruning, and `kMaxP=24` OEA (`ebbf1bc`)
  - Device-side 2,048-token trigram + 32-token bigram anti-repetition guard (`DSGB10_RELAX_NOREP=2048`) in `k_sample` (`2d77627`)
- **ConnectX-7 Hardware ASIC Hairpin Kit (`networking/`):** `cx7_tx_tag.c` RDMA-TX `0x88b5` tagger, auto-discovering `generate-hairpin-conf.sh`, `setup-nic-hairpin.sh`, and `cx7-hairpin.service`.
- **4-Spark DSpark Self-Distillation & Gate Recalibration (`training/`, `cfmlp_wave3.bin`):** Parallel FP8-STE input-bridge drafter distillation pipeline and Wave-3 confidence MLP (`Val BCE 0.592 → 0.371`).
- **5-Section 0K–1M Benchmark Suite (`bench/`, `results/`):** End-to-end speed/goodput, 0K–1M prefill/decode, Thinking ON/OFF, RULER 16K–256K, exact GPU LM-head KL/perplexity, JSON/tool adherence, and 8K+ degeneration verification.

## Looped Reasoning Adapter & Upstream Looped-Depth Lineage

### Jason Titus (`@jasontitus`) — `dsv41-loop-eval` & `mlx-stq-trainer`
- Repositories: https://github.com/jasontitus/dsv41-loop-eval · https://github.com/jasontitus/mlx-stq-trainer
- Trained and released the **`R5-A@300`** recurrent-depth loop adapter (`WorkspaceEntry` on layers 24–35, per-pass SWA KV isolation, 8 stem LoRA targets across layers 24–39, and `LoopCD-Hidden`), the reference PyTorch/vLLM implementation (`dsv41_loop/math_ops.py`), and the LiveCodeBench v6 / `qbench` / `halluc_eval` benchmark suite.
- **Looped-Reasoning & Trainer Lineage (credited upstream by `jasontitus`):**
  - **LoopCD** ([arXiv:2610.02185](https://arxiv.org/abs/2610.02185)) — contrastive hidden-state decoding across recurrent depth passes.
  - **`UnstableLlama/exl3-qlora`** (https://github.com/UnstableLlama/exl3-qlora) & **Turboderp's `ExLlamaV3`** (https://github.com/turboderp-org/exllamav3).
  - **`beamivalice/sushi`** (https://github.com/beamivalice/sushi, PR #280) and **`beamster`** (STQ packs).

## Native Loop Port, Sampler Fix & Switched 200G RoCEv2 Contributions (This Fork)

### `@1890peachypeachy` — [`1890peachypeachy/DeepSeek-V4.1-Flash-Loop-Pico-4x-DGX-Spark`](https://github.com/1890peachypeachy/DeepSeek-V4.1-Flash-Loop-Pico-4x-DGX-Spark)
- Forked directly from `bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark` (`79577e6`) with full upstream MIT git history preserved.
- **Float32 Gumbel `+INF` Sampler Fix (`sample.cu`, `dspark.cu`):** Fixed `((float)(h >> 40) + 0.5f) * (1.0f / 16777216.0f)` rounding to `1.0f` (`-log(1-u) = +INF`, driving `0/4` LCB `smoke4`) by switching to 23-bit mantissa bucketing (`h >> 41 / 8388608.0f`, strictly `< 1.0f` in float32), lifting lossless Pico `smoke4` from `0/4` to `3/4` with 0 garbage tokens.
- **Native C++/CUDA `R5-A@300` Recurrent-Depth Port (`loop.h`, `loop.cu`, `model.cu`, `prefill.cu`, `state.cu`, `moe.cu`, `tools/pack_loop_adapter.py`):** Full CUDA-graph-safe FP32 kernels for `WorkspaceEntry`, `LoopCD-Hidden`, all 8 TP-sharded stem LoRA projections on layers 24–39, 52-ring per-pass SWA KV cache isolation + session snapshot spill/restore, and `moe.cu` shared-expert epilogue `has_sh` guards — achieving **`74.6 tok/s` C1** (`7.1×` vLLM eager), **`172.5 tok/s` C4**, and **`4/4` (`100%`) LiveCodeBench v6 `smoke4` in `8.0 min`** (`5.2×` faster than vLLM).
- **Switched 200G RoCEv2 Lossless PFC QoS (`ring.cpp`):** Added `DSGB10_RING_TC` (`traffic_class` + `sl`) so RoCEv2 QPs run on DSCP 26 / Priority 3 (`DSGB10_RING_TC=106`) instead of lossy Priority 0, eliminating `rx_prio0_buf_discard`, `out_of_sequence`, and `packet_seq_err` on switched ConnectX-7 fabrics.

## Licenses

- All upstream `dsgx10` / `pico-dgx-ds4` code and all `spark-max` engine additions, recipe scripts, networking tools, training scripts, and docs in this repository are **MIT licensed** ([LICENSE](LICENSE)).
- Third-party material inherited from `dsgx10` is detailed in [NOTICE](NOTICE).
- Model weights, Docker base images, and CUDA toolkits remain governed by their respective upstream licenses.

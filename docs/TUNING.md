# Tuning Profiles & Flag Matrix

`start.sh` exposes two tested presets via `PROFILE` in `.env`:

- **`PROFILE=max-speed`** *(default)* — Maximum prefill (`16.3–16.5K tok/s` cold, `14.6K` @ 961K, `0.273 s` cached `3.52M eff tok/s`) and decode (`253.8` std / `266.4–284.1` code / `274.5` 4K / `277.9` 8K / `213.1` @ 961K / `702.2–725.7` 32-user OFF / `698.8` 32-user ON, all Goodput SLO PASS), verified across the full 5-section + IQ benchmark (`83.0%` MMLU-Pro 200, `97.5%` GSM8K 200, `95.1%` HumanEval 164, `100%` RULER MN & QA 16K–256K, `0.0241` nats prefill KL / `0.1800` nats matched KL, `0.0 MiB` swap).
- **`PROFILE=lossless`** — Strictly exact FP16/BF16 attention & decode (`0.0000` KL, `1.1184` perplexity vs reference) while keeping all 100% lossless wins (`DSGB10_RING_DIRECT=3` hairpin, `DSGB10_PF_DP=1`, `DSGB10_PF_SH=1`, `DSGB10_PF_ATTN32=1`, `DSGB10_DRAFT_FP4=1`, `--slots 32`, `DSGB10_WIDE=128` w/ single-pass 32-entry `draft_batch_wide`, `DSGB10_BATCH_PREFILL=512,4` w/ `kFlagNoHead`, external `--draft-weights`, and `12.00 GiB` session store).

## Flag Comparison

| Subsystem | Flag | `max-speed` | `lossless` | Notes |
|---|---|---|---|---|
| **Interconnect** | `DSGB10_RING_DIRECT` / `RING_RSBAL` | `3` / `1` | `3` / `1` | 100% lossless ConnectX-7 ASIC hairpin (`USE_HAIRPIN=1`) |
| **Prefill DP** | `DSGB10_PF_DP` / `PF_SH` | `1` / `1` | `1` / `1` | 100% lossless row-sharded DP=4 attention + overlapped shared expert |
| **Prefill QK** | `DSGB10_PF_ATTN32` | `3` | `1` | `3` = Blackwell 488-TFLOPS NVFP4 sparse QK + FP8 window QK; `1` = exact FP16 |
| **Prefill `wo_a`** | `DSGB10_PF_WOA_FP8` | `1` | unset | `1` = fused MXFP8 attn out + 244-TFLOPS FP8 `wo_a` w/ vectorized FP4 epilogue (`36.5 → 17.5 ms/chunk`) |
| **Prefill `wo_b` FP4** | `DSGB10_PF_DENSE_FP4` | `4` | unset | `4` = 488-TFLOPS zero-spill MXFP4 `wo_b` prefill (L2..19, `23.5 → 17.5 ms/chunk`, frees `~0.4 GiB`/rank FP8 `wob_all`) |
| **Prefill MoE FP4** | `DSGB10_PF_MOE_FP4` | `1` | unset | `1` = 488-TFLOPS MXFP4 MoE prefill w/ `sO`-coalesced 128 B L2 atomics + half-size MXFP4 `agF` |
| **Prefill MoE** | `DSGB10_PF_MOE_AT` / `AT_BF16` / `BF16RS` | `10` / `1` / `1` | `0` / unset / unset | L2-resident ping-pong BF16 atomic strip combine + BF16 RS wire |
| **Prefill mHC** | `DSGB10_PF_MHC_PARTS` | `1` | unset | 1-part mHC boundary |
| **Decode Dense FP4** | `DSGB10_DEC_FP4` / `DEC_FP4_SKIP` | `15` / `2` | unset | Startup GPU MSE-optimal MXFP4 L3 dense decode (`sh+wob+woa+wqb`, layers `0,1,39` exact FP8; `-3.9 ms`/8-row verify step) |
| **Decode Gate FP8** | `DSGB10_DEC_GATE` | `1` | unset | Startup GPU FP8-L1 decode router gate (L2..38, keeping L0/L1/L39 exact BF16, `-73 MB`/step) |
| **Drafter FP4** | `DSGB10_DRAFT_FP4` | `1` | `1` | **100% output-lossless:** MXFP4 DSpark shared experts (keeps `main_proj`/`wq_b`/`wo_a`/`wo_b` FP8 for peak chat acceptance) |
| **Slots & Batch Prefill** | `--slots` / `DSGB10_WIDE` / `BATCH_PREFILL` | `32` / `128` / `512,4` | `32` / `128` / `512,4` | **100% lossless:** 4× 1M + 28× 128K slots, single-pass 32-entry `draft_batch_wide`, `kFlagNoHead` parallel short prefill |
| **Copy-Mode Guard** | `DSGB10_COPY` | `0` | `0` | Disables solo copy-step graph (saves `~1.5 GiB` cluster VRAM, avoids prompt-echo graph switch hang, lifts throughput) |
| **Confidence Gate** | `DSGB10_CF_MLP` | `cfmlp_wave3.bin` | `cfmlp_cml.bin` | Wave-3 recalibrated MLP (`Val BCE 0.371`) vs upstream gate |
| **Draft Depth** | `DSGB10_DRAFT_MAX` / `DRAFT_DYN` | `7` / `3` | `7` / `5` | Speculative tree depth & dynamic cutoff |
| **Relaxed Spec** | `DSGB10_RELAX_P` / `THRESH` / `MAXT` / `TGAP` | `0.005` / `0.05` / `0.25` / `1.8` | unset | High-probability relaxed draft acceptance under `CERT=1` |
| **Anti-Repetition** | `DSGB10_RELAX_NOREP` | `2048` | unset | Device-side 2048-tok trigram + 32-tok bigram guard (`0.00%` 8K loop) |
| **Solo MoE Prune** | `DSGB10_MOE_PRUNE` | `0.14,4,1.0,1,0` | unset | Row 0 protected (`0.14,4`); draft rows keep shared experts + top-1 singleton |
| **Wide Batch OEA** | `DSGB10_OEA` / `MOE_PRUNE_WIDE` | `1,24,9` / `0.0,2,1` | unset | Compact `k0=1` core with `top-24` pool and guaranteed `min-2` experts/tok |
| **Drafter Weights** | `--draft-weights` | optional | optional | 100% lossless external self-distilled `.mtp.dsw` (`DRAFT_WEIGHTS_TEMPLATE`) |

## One-Off Experiments

Use `PICO_EXTRA` without editing scripts:

```bash
PICO_EXTRA="--setenv DSGB10_PF_PROF=1" ./start.sh
```

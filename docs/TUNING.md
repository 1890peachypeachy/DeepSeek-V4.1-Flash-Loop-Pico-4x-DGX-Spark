# Tuning Profiles & Flag Matrix

`start.sh` exposes two tested presets via `PROFILE` in `.env`:

- **`PROFILE=max-speed`** *(default)* — Maximum prefill (`14.5K tok/s`) and decode (`147.6 chat / 224.7–258.5 code / 544.4 16-user`), verified across the full 5-section benchmark (`95%` Thinking-ON hard quality, `91.4%` RULER 16K–256K, `95%` tool schema, `3/3` CLEAN @ 8K+, `0.036` nats prefill KL).
- **`PROFILE=lossless`** — Strictly exact FP16/BF16 attention & decode (`0.0000` KL, `1.1184` perplexity vs reference) while keeping all 100% lossless wins (`DSGB10_RING_DIRECT=3` hairpin, `DSGB10_PF_DP=1`, `DSGB10_PF_SH=1`, `DSGB10_PF_ATTN32=1`, external `--draft-weights`, and `12.00 GiB` session store).

## Flag Comparison

| Subsystem | Flag | `max-speed` | `lossless` | Notes |
|---|---|---|---|---|
| **Interconnect** | `DSGB10_RING_DIRECT` / `RING_RSBAL` | `3` / `1` | `3` / `1` | 100% lossless ConnectX-7 ASIC hairpin (`USE_HAIRPIN=1`) |
| **Prefill DP** | `DSGB10_PF_DP` / `PF_SH` | `1` / `1` | `1` / `1` | 100% lossless row-sharded DP=4 attention + overlapped shared expert |
| **Prefill QK** | `DSGB10_PF_ATTN32` | `3` | `1` | `3` = Blackwell 488-TFLOPS NVFP4 sparse QK + FP8 window QK (`0.036` nats KL); `1` = exact FP16 |
| **Prefill `wo_a`** | `DSGB10_PF_WOA_FP8` | `1` | unset | `1` = fused MXFP8 attn out + 244-TFLOPS FP8 `wo_a` (`36.5 → 17.8 ms/chunk`) |
| **Prefill MoE** | `DSGB10_PF_MOE_AT` / `AT_BF16` / `BF16RS` | `10` / `1` / `1` | `0` / unset / unset | L2-resident BF16 atomic strip combine + BF16 RS wire |
| **Prefill mHC** | `DSGB10_PF_MHC_PARTS` | `1` | unset | 1-part mHC boundary |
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

#!/usr/bin/env python3
"""Pack a dsv41-loop adapter (R5-A@300 sushi export or trainer checkpoint) into FP32 r5a_loop.bin for Pico v2.

Usage:
    python3 tools/pack_loop_adapter.py \
        --adapter /path/to/adapters/r5a-000300 \
        --out /var/tmp/dsv41-loop/r5a_loop.bin

Binary layout (little-endian, matches ds41f-4xgx10-switchless/engine/model/loop.cu):
  BinHeader (48 bytes): <11if
    magic      = 0x504F4F4C ("LOOP")
    version    = 1
    core_start = 24
    core_end   = 36
    passes     = 3 (trained passes; entries stored for pass 1..passes-1)
    hidden     = 5120
    hc_mult    = 4
    entry_rank = 128
    lora_rank  = 16
    n_layers   = 16 (layers 24..39)
    reserved   = 0
    lora_scale = 2.0f

  Payload (all float32 C-contiguous):
    For q in 1 .. passes - 1:
      entry.gs [4, 5120], entry.gm [4, 5120], entry.a [10240, entry_rank], entry.b [entry_rank, 5120]
    For L in 24 .. 39 (core 24..35, coda 36..39):
      wq_a: A [5120, r], B [r, 1280]
      wkv : A [5120, r], B [r, 512]
      wq_b: A [1280, r], B [r, 32768]
      wo_a: A [8, 4096, r], B [8, r, 1024]
      wo_b: A [8192, r], B [r, 5120]
      w1  : A [5120, r], B [r, 2304]
      w3  : A [5120, r], B [r, 2304]
      w2  : A [2304, r], B [r, 5120]
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file


def _extract_from_sushi_adapter(adapter_dir: Path) -> dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    tensors = load_file(str(adapter_dir / "adapter.safetensors"), device="cpu")
    layer_ids = [int(x) for x in cfg["adapter_layers"]]
    n_groups = int(cfg.get("wo_a_groups", 8))

    out: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    for layer_id in layer_ids:
        prefix_candidates = (
            f"blocks.{layer_id}.",
            f"layers.{layer_id}.",
            f"model.layers.{layer_id}.",
        )
        layer_keys = {k: v for k, v in tensors.items() if any(k.startswith(p) for p in prefix_candidates)}
        if not layer_keys:
            raise ValueError(f"no LoRA tensors found for layer {layer_id} in {adapter_dir}")

        def find_pair(patterns: tuple[str, ...]) -> tuple[torch.Tensor, torch.Tensor] | None:
            for pat in patterns:
                ka = next(
                    (k for k in layer_keys if k.endswith(f"{pat}.lora_A.weight") or k.endswith(f"{pat}.lora_a")),
                    None,
                )
                kb = next(
                    (k for k in layer_keys if k.endswith(f"{pat}.lora_B.weight") or k.endswith(f"{pat}.lora_b")),
                    None,
                )
                if ka is not None and kb is not None:
                    a, b = layer_keys[ka].to(torch.float32), layer_keys[kb].to(torch.float32)
                    if ka.endswith(".lora_A.weight"):
                        a = a.t().contiguous()
                        b = b.t().contiguous()
                    return (a, b)
            return None

        ll = {
            "wq_a": find_pair(("attn.linears.wq_a", "attn.wq_a", "self_attn.wq_a")),
            "wq_b": find_pair(("attn.linears.wq_b", "attn.wq_b", "self_attn.wq_b")),
            "wkv": find_pair(("attn.linears.wkv", "attn.wkv", "self_attn.wkv")),
            "wo_b": find_pair(("attn.linears.wo_b", "attn.wo_b", "self_attn.wo_b")),
            "w1": find_pair(("ffn.shared_experts.w1", "mlp.shared_experts.gate_proj", "ffn.shexp_w1")),
            "w3": find_pair(("ffn.shared_experts.w3", "mlp.shared_experts.up_proj", "ffn.shexp_w3")),
            "w2": find_pair(("ffn.shared_experts.w2", "mlp.shared_experts.down_proj", "ffn.shexp_w2")),
        }

        a_list, b_list = [], []
        for g in range(n_groups):
            gp = find_pair((f"attn.linears.wo_a.g{g}", f"attn.wo_a.g{g}", f"attn.wo_a_{g}"))
            if gp is None:
                raise ValueError(f"missing wo_a group {g} for layer {layer_id} in {adapter_dir}")
            a_list.append(gp[0])
            b_list.append(gp[1])
        ll["wo_a"] = (torch.stack(a_list, dim=0), torch.stack(b_list, dim=0))

        for name, val in ll.items():
            if val is None:
                raise ValueError(f"missing target {name!r} for layer {layer_id} in {adapter_dir}")
        out[layer_id] = ll  # type: ignore[assignment]
    return out


def _extract_from_trainer_tensors(
    tensors: dict[str, torch.Tensor], section: str, layer_ids: list[int]
) -> dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    out: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    for layer_id in layer_ids:
        pfx = f"loop.{section}.blocks.{layer_id}."
        ll = {}
        for tgt in ("wq_a", "wkv", "wq_b", "wo_a", "wo_b", "w1", "w3", "w2"):
            ka = f"{pfx}{tgt}.lora_a"
            kb = f"{pfx}{tgt}.lora_b"
            if ka not in tensors or kb not in tensors:
                raise ValueError(f"missing {ka}/{kb} in trainer checkpoint")
            ll[tgt] = (tensors[ka].to(torch.float32), tensors[kb].to(torch.float32))
        out[layer_id] = ll
    return out


def load_bundle_standalone(path: Path) -> dict:
    if (path / "loop.json").is_file():
        meta = json.loads((path / "loop.json").read_text())
        et = load_file(str(path / "entry.safetensors"), device="cpu")
        core_start, core_end = int(meta["core"][0]), int(meta["core"][1])
        passes = int(meta["passes"])
        entries = {}
        for q in range(1, passes):
            entries[q] = (
                et[f"entry.p{q}.gs"].to(torch.float32),
                et[f"entry.p{q}.gm"].to(torch.float32),
                et[f"entry.p{q}.a"].to(torch.float32),
                et[f"entry.p{q}.b"].to(torch.float32),
            )
        core_lora = _extract_from_sushi_adapter(path / "core")
        coda_lora = _extract_from_sushi_adapter(path / "coda")
        return {
            "core_start": core_start,
            "core_end": core_end,
            "passes": passes,
            "hidden": int(meta["hidden"]),
            "hc_mult": int(meta["hc_mult"]),
            "entry_rank": int(meta["entry_rank"]),
            "lora_rank": int(meta["lora_rank"]),
            "lora_scale": float(meta["lora_scale"]),
            "entries": entries,
            "layers": {**core_lora, **coda_lora},
        }

    loop_dir = path / "loop" if (path / "loop" / "loop_config.json").is_file() else path
    if (loop_dir / "loop_config.json").is_file():
        cfg = json.loads((loop_dir / "loop_config.json").read_text())
        spec = cfg["spec"]
        tensors = load_file(str(loop_dir / "loop.safetensors"), device="cpu")
        core_start, core_end = int(spec["core_start"]), int(spec["core_end"])
        passes = int(spec["passes"])
        entries = {}
        for q in range(1, passes):
            entries[q] = (
                tensors[f"loop.entry.p{q}.gs"].to(torch.float32),
                tensors[f"loop.entry.p{q}.gm"].to(torch.float32),
                tensors[f"loop.entry.p{q}.a"].to(torch.float32),
                tensors[f"loop.entry.p{q}.b"].to(torch.float32),
            )
        hc_mult, hidden = entries[1][0].shape
        entry_rank = int(entries[1][2].shape[1])
        core_layers = sorted({int(k.split(".")[3]) for k in tensors if k.startswith("loop.core.blocks.")})
        coda_layers = sorted({int(k.split(".")[3]) for k in tensors if k.startswith("loop.coda.blocks.")})
        core_lora = _extract_from_trainer_tensors(tensors, "core", core_layers)
        coda_lora = _extract_from_trainer_tensors(tensors, "coda", coda_layers)
        tcfg = (cfg.get("training") or {}).get("cfg") or {}
        return {
            "core_start": core_start,
            "core_end": core_end,
            "passes": passes,
            "hidden": int(hidden),
            "hc_mult": int(hc_mult),
            "entry_rank": entry_rank,
            "lora_rank": int(spec["lora_rank"]),
            "lora_scale": float(tcfg.get("scale", 2.0)),
            "entries": entries,
            "layers": {**core_lora, **coda_lora},
        }

    raise FileNotFoundError(f"{path}: expected loop.json (sushi export) or loop_config.json (trainer checkpoint)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack R5-A@300 loop adapter for Pico v2 C++/CUDA engine")
    ap.add_argument("--adapter", required=True, help="Path to r5a-000300 adapter directory")
    ap.add_argument("--out", required=True, help="Output .bin path (e.g. /var/tmp/dsv41-loop/r5a_loop.bin)")
    args = ap.parse_args()

    b = load_bundle_standalone(Path(args.adapter))
    if (b["core_start"], b["core_end"]) != (24, 36):
        raise ValueError(f"unexpected core range: {b['core_start']}..{b['core_end']}")
    if (b["hidden"], b["hc_mult"]) != (5120, 4):
        raise ValueError(f"unexpected hidden/hc_mult: {b['hidden']} x {b['hc_mult']}")

    n_layers = 40 - b["core_start"]  # 16 layers: 24..39
    r = b["lora_rank"]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    hdr = struct.pack(
        "<11if",
        0x504F4F4C,
        1,
        b["core_start"],
        b["core_end"],
        b["passes"],
        b["hidden"],
        b["hc_mult"],
        b["entry_rank"],
        r,
        n_layers,
        0,
        float(b["lora_scale"]),
    )

    def write_arr(f, t: torch.Tensor, expected_shape: tuple[int, ...]) -> int:
        arr = np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32)
        if arr.shape != expected_shape:
            raise ValueError(f"shape mismatch: {arr.shape} != {expected_shape}")
        f.write(arr.tobytes())
        return arr.nbytes

    total_bytes = len(hdr)
    with open(out_path, "wb") as f:
        f.write(hdr)
        for q in range(1, b["passes"]):
            gs, gm, ea, eb = b["entries"][q]
            total_bytes += write_arr(f, gs, (4, 5120))
            total_bytes += write_arr(f, gm, (4, 5120))
            total_bytes += write_arr(f, ea, (10240, b["entry_rank"]))
            total_bytes += write_arr(f, eb, (b["entry_rank"], 5120))

        for L in range(b["core_start"], 40):
            ll = b["layers"][L]
            total_bytes += write_arr(f, ll["wq_a"][0], (5120, r))
            total_bytes += write_arr(f, ll["wq_a"][1], (r, 1280))
            total_bytes += write_arr(f, ll["wkv"][0], (5120, r))
            total_bytes += write_arr(f, ll["wkv"][1], (r, 512))
            total_bytes += write_arr(f, ll["wq_b"][0], (1280, r))
            total_bytes += write_arr(f, ll["wq_b"][1], (r, 32768))
            total_bytes += write_arr(f, ll["wo_a"][0], (8, 4096, r))
            total_bytes += write_arr(f, ll["wo_a"][1], (8, r, 1024))
            total_bytes += write_arr(f, ll["wo_b"][0], (8192, r))
            total_bytes += write_arr(f, ll["wo_b"][1], (r, 5120))
            total_bytes += write_arr(f, ll["w1"][0], (5120, r))
            total_bytes += write_arr(f, ll["w1"][1], (r, 2304))
            total_bytes += write_arr(f, ll["w3"][0], (5120, r))
            total_bytes += write_arr(f, ll["w3"][1], (r, 2304))
            total_bytes += write_arr(f, ll["w2"][0], (2304, r))
            total_bytes += write_arr(f, ll["w2"][1], (r, 5120))

    print(f"Wrote {out_path} ({total_bytes / 1e6:.2f} MB, exact {total_bytes} bytes)")


if __name__ == "__main__":
    main()

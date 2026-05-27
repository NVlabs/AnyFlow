#!/usr/bin/env python3
"""Extract a PEFT LoRA and embed AnyFlow-only conditioning weights."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

from extract_adapter_common import resolve_tensor_source
from extract_peft_lora import build_parser as build_peft_parser
from extract_peft_lora import extract as extract_peft


def build_parser() -> argparse.ArgumentParser:
    parser = build_peft_parser()
    parser.description = (
        "Extract a PEFT LoRA from a base Wan Diffusers model to an AnyFlow target and store the "
        "AnyFlow-only delta_embedder tensors in the same safetensors file."
    )
    parser.add_argument(
        "--anyflow-sidecar",
        action="store_true",
        help="Append target condition_embedder.delta_embedder tensors for AnyFlow time conditioning.",
    )
    parser.add_argument("--anyflow-gate-value", type=float, default=0.25, help="AnyFlow delta embedding gate value.")
    parser.add_argument(
        "--anyflow-deltatime-type",
        choices=("r", "t-r"),
        default="r",
        help="AnyFlow delta timestep mode.",
    )
    return parser


def append_anyflow_sidecar(args: argparse.Namespace, output_path: Path) -> None:
    state = {}
    with safe_open(output_path, framework="pt", device="cpu") as handle:
        metadata = dict(handle.metadata() or {})
        for key in handle.keys():
            state[key] = handle.get_tensor(key)

    target_subfolder = args.target_subfolder or args.component_subfolder
    target = resolve_tensor_source(
        args.target_model,
        label="target",
        subfolder=target_subfolder,
        revision=args.target_revision,
        cache_dir=args.cache_dir,
    )

    sidecar_keys = []
    prefix = f"{args.prefix}." if args.prefix else ""
    with target:
        for key in sorted(target.keys):
            if not key.startswith("condition_embedder.delta_embedder."):
                continue
            out_key = f"{prefix}{key}"
            state[out_key] = target.get_tensor(key)
            sidecar_keys.append(out_key)

    if not sidecar_keys:
        raise ValueError(
            f"No condition_embedder.delta_embedder tensors found in target model `{args.target_model}`. "
            "Use an AnyFlow target checkpoint when --anyflow-sidecar is set."
        )

    metadata.update(
        {
            "simpletuner_anyflow_sidecar": "true",
            "anyflow_gate_value": str(args.anyflow_gate_value),
            "anyflow_deltatime_type": args.anyflow_deltatime_type,
            "anyflow_sidecar_keys": ",".join(sidecar_keys),
            "anyflow_sidecar_source": args.target_model,
        }
    )
    save_file(state, str(output_path), metadata=metadata)
    print(f"Appended {len(sidecar_keys)} AnyFlow sidecar tensors to {output_path}.")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    output_path = extract_peft(args)
    if args.anyflow_sidecar:
        append_anyflow_sidecar(args, output_path)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()

"""小さな Qwen4 MoE で各層の経路を観察する。"""

import argparse

import torch

from qwen4_demo.device import parse_device
from qwen4_demo.tiny import build_model


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, choices=range(1, 5), default=2)
    args = parse_device(parser)
    model = build_model(16, top_k=args.top_k).to(args.device).eval()
    ids = torch.arange(1, 15, device=args.device).unsqueeze(0)
    output = model(ids, output_router_logits=True)
    print(
        "device", args.device, "parameters", sum(p.numel() for p in model.parameters())
    )
    print("input_ids", tuple(ids.shape), "→ logits", tuple(output.logits.shape))
    config = model.config
    for layer, (kind, scores) in enumerate(
        zip(config.layer_types, output.router_logits, strict=True), start=1
    ):
        # softmax は大小関係を保つため、logits の上位から選択数を数えられる。
        chosen = scores.cpu().topk(args.top_k, dim=-1).indices
        counts = chosen.flatten().bincount(minlength=config.num_experts)
        ple = "+ PLE" if layer in config.ple_layer_ids else ""
        print(f"第{layer}層 {kind} {ple} | expert 選択回数 {counts.tolist()}")


if __name__ == "__main__":
    main()

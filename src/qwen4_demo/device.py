"""PyTorch の実行先を選ぶ。"""

import argparse

import torch


def parse_device(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    args = parser.parse_args()
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if args.device == "auto":
        args.device = next(name for name, ok in available.items() if ok)
    elif not available[args.device]:
        parser.error(
            f"{args.device} が利用できません。00_env_check の手順を確認してください。"
        )
    if args.device == "cpu":
        # 小さな行列の実験ではスレッド間の同期時間が支配的になる。
        torch.set_num_threads(1)
    return args

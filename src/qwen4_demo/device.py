"""PyTorch の実行先を選ぶ。"""

import argparse

import torch


def parse_device(parser: argparse.ArgumentParser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--device",
        metavar="{auto,cpu,mps,cuda,cuda:N}",
        default="auto",
        help="実行先を指定（既定は auto）。CUDA GPU は cuda:0、cuda:1 など",
    )
    group.add_argument(
        "--list-gpus", action="store_true", help="CUDA GPU の番号と名前を表示して終了"
    )
    args = parser.parse_args()
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if args.list_gpus:
        if not available["cuda"]:
            print("利用できる CUDA GPU はありません。")
        else:
            for index in range(torch.cuda.device_count()):
                print(f"cuda:{index}  {torch.cuda.get_device_name(index)}")
        parser.exit()

    if args.device == "auto":
        args.device = next(name for name, ok in available.items() if ok)
    elif args.device.startswith("cuda:"):
        count = torch.cuda.device_count() if available["cuda"] else 0
        if args.device not in {f"cuda:{i}" for i in range(count)}:
            parser.error(
                f"{args.device} が利用できません。--list-gpus で番号を確認してください。"
            )
    elif not available.get(args.device):
        parser.error(
            f"{args.device} が利用できません。00_env_check の手順を確認してください。"
        )
    if args.device == "cpu":
        # 小さな行列の実験ではスレッド間の同期時間が支配的になる。
        torch.set_num_threads(1)
    return args

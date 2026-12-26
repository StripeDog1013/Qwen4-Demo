"""選んだデバイスで行列積と勾配を確認する。"""

import argparse
import platform

import torch
import transformers

from qwen4_demo.device import parse_device


def main():
    print(platform.platform(), "Python", platform.python_version())
    print("torch", torch.__version__, "transformers", transformers.__version__)
    print(
        "CUDA build",
        torch.version.cuda,
        "CUDA available",
        torch.cuda.is_available(),
        "MPS available",
        torch.backends.mps.is_available(),
    )
    args = parse_device(argparse.ArgumentParser(description=__doc__))
    x = torch.ones(2, 2, device=args.device, requires_grad=True)
    if x.is_cuda:
        gpu = torch.cuda.get_device_properties(x.device)
        print(
            f"{x.device}  {gpu.name} / {gpu.total_memory / 2**30:.1f} GiB / sm_{gpu.major}{gpu.minor}"
        )
    (x @ x).sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 4))
    print(args.device.upper(), "tensor OK")


if __name__ == "__main__":
    main()

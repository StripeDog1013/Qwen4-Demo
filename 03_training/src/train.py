"""4文の最後の色を予測するように小型 Qwen4 の全層を学習する。"""

import argparse

import torch

from qwen4_demo.device import parse_device
from qwen4_demo.tiny import build_model

SAMPLES = ["空の色は青", "雪の色は白", "炭の色は黒", "血の色は赤"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=40)
    args = parse_device(parser)
    if args.steps < 1:
        parser.error("--steps は1以上を指定してください")

    # この実験だけの文字単位の語彙。ID 0 は文末用に予約する。
    vocab = ["<eos>", *sorted(set("".join(SAMPLES)))]
    rows = [[vocab.index(c) for c in text] for text in SAMPLES]
    ids = torch.tensor(rows, device=args.device)
    labels = torch.full_like(ids, -100)
    labels[:, -1] = ids[:, -1]  # モデル内部で1位置ずらして損失を計算する
    model = build_model(len(vocab)).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    print("device", args.device)

    @torch.no_grad()
    def predict():
        model.eval()
        logits = model(ids[:, :-1]).logits[:, -1]
        guesses = logits.argmax(dim=-1).tolist()
        for text, guess in zip(SAMPLES, guesses, strict=True):
            print(text[:-1], "→", vocab[guess], f"（正解 {text[-1]}）")

    print("学習前")
    predict()
    model.train()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = model(ids, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(f"step={step:3} loss={loss.item():.4f}")
    print("学習後")
    predict()


if __name__ == "__main__":
    main()

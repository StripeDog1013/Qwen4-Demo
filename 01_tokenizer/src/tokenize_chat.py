"""公式の互換トークナイザーで会話の整形とトークン数を調べる。"""

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", default="東京の空は青い。")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    path = snapshot_download(
        REPO,
        revision=REVISION,
        allow_patterns=["config.json", "tokenizer-compat/*"],
        local_files_only=args.offline,
    )
    root = Path(path)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))[
        "text_config"
    ]
    print(
        f"{REPO} / {config['num_hidden_layers']} 層 / "
        f"各トークンで {config['num_experts_per_tok']} / {config['num_experts']} experts"
    )
    tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer-compat")
    ids = tokenizer.encode(args.text, add_special_tokens=False)
    print(f"本文 {len(args.text)} 文字 → {len(ids)} tokens", ids)
    print("復元", tokenizer.decode(ids))
    for effort in ["off", "high"]:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.text}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=effort,
        )
        count = len(tokenizer.encode(prompt, add_special_tokens=False))
        print(f"\n{effort} / {count} tokens\n{prompt}")


if __name__ == "__main__":
    main()

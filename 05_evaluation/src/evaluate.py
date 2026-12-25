"""同じ算数問題を異なる推論設定で解き、正答数と生成量を比べる。"""

import json
from pathlib import Path
from time import perf_counter

from qwen4_demo.chat import EFFORTS, chat, parser_for

TASKS = [
    ("17と23の積は？", "391"),
    ("1200円の商品を25%引きで購入し、100円の送料を払った。合計何円？", "1000"),
    ("1から100までの整数のうち、3の倍数か5の倍数である整数は何個？", "47"),
]
OUTPUT = Path(__file__).resolve().parents[1] / "outputs" / "results.jsonl"


def main():
    parser = parser_for(__doc__)
    parser.add_argument("--efforts", nargs="+", choices=EFFORTS, default=["off", "low"])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    records = []
    for effort in args.efforts:
        correct = 0
        for question, expected in TASKS:
            prompt = question + " 半角数字だけで回答してください。"
            start = perf_counter()
            result = chat([{"role": "user", "content": prompt}], args, effort=effort)
            if not result:
                continue
            message, usage = result
            answer = message["content"].strip()
            correct += answer == expected
            row = {
                "effort": effort,
                "question": question,
                "expected": expected,
                "answer": answer,
                "correct": answer == expected,
                "tokens": usage.get("completion_tokens"),
                "seconds": round(perf_counter() - start, 3),
            }
            print(row)
            records.append(json.dumps(row, ensure_ascii=False))
        if not args.preview:
            print(f"{effort} 正答数 {correct}/{len(TASKS)}")
    if records:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("\n".join(records) + "\n", encoding="utf-8")
        print(args.output)


if __name__ == "__main__":
    main()

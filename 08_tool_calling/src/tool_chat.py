"""Qwen4 の依頼を検証し、在庫表を一度だけ参照して結果を返す。"""

import json

from qwen4_demo.chat import chat, parser_for

STOCK = {"カメラ": 3, "三脚": 5}
TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_stock",
        "description": "機材名から現在の在庫数を取得する",
        "parameters": {
            "type": "object",
            "properties": {"item": {"type": "string", "enum": list(STOCK)}},
            "required": ["item"],
            "additionalProperties": False,
        },
    },
}


def lookup(call):
    function = call["function"]
    if function["name"] != "lookup_stock":
        raise ValueError("未知の関数")
    args = json.loads(function["arguments"])
    if (
        not isinstance(args, dict)
        or args.keys() != {"item"}
        or args["item"] not in STOCK
    ):
        raise ValueError("無効な引数")
    return {"item": args["item"], "count": STOCK[args["item"]]}


def main():
    parser = parser_for(__doc__)
    parser.add_argument("question", nargs="?", default="カメラを4台借りられますか？")
    args = parser.parse_args()
    messages = [
        {
            "role": "system",
            "content": "在庫は必ずツールで1品だけ確認し、日本語で回答してください。",
        },
        {"role": "user", "content": args.question},
    ]
    result = chat(messages, args, tools=[TOOL])
    if not result:
        return
    calls = result[0].get("tool_calls") or []
    if len(calls) != 1:
        raise SystemExit(
            "ツール呼び出しが1件ではありません。質問を1品に絞ってください。"
        )
    try:
        call_id = calls[0]["id"]
        stock = lookup(calls[0])
    except (KeyError, TypeError, ValueError):
        raise SystemExit("不正なツール呼び出しを拒否しました。") from None
    print("ツールの結果", stock)
    messages.append({"role": "assistant", "content": "", "tool_calls": calls})
    messages.append(
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps(stock, ensure_ascii=False),
        }
    )
    answer, _ = chat(messages, args)
    print(answer["content"])


if __name__ == "__main__":
    main()

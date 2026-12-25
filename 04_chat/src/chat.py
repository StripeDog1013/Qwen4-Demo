"""一問一答、または履歴を保持して複数ターンの対話を行う。"""

from qwen4_demo.chat import EFFORTS, chat, parser_for


def main():
    parser = parser_for(__doc__)
    parser.add_argument(
        "question", nargs="?", default="MoEを料理にたとえて、2文で説明して。"
    )
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--effort", choices=EFFORTS, default="off")
    args = parser.parse_args()
    messages = [{"role": "system", "content": "日本語で簡潔に回答してください。"}]
    question = args.question
    while question.strip():
        messages.append({"role": "user", "content": question})
        result = chat(messages, args, effort=args.effort)
        if not result:
            break
        message, usage = result
        print(message["content"])
        print("usage", usage)
        if not args.interactive:
            break
        messages.append({"role": "assistant", "content": message["content"]})
        try:
            question = input("次の質問（空行で終了）> ")
        except EOFError:
            break


if __name__ == "__main__":
    main()

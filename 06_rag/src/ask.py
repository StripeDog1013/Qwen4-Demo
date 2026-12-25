"""日本語の文字2-gramで検索し、上位の資料をQwen4に渡す。"""

from itertools import pairwise
from pathlib import Path

from qwen4_demo.chat import chat, parser_for

GUIDE = Path(__file__).resolve().parents[1] / "data" / "guide.txt"


def bigrams(text):
    return set(pairwise(text))


def search(question, documents):
    query = bigrams(question)
    scores = []
    for index, text in enumerate(documents, 1):
        score = len(query & bigrams(text))
        if score:
            scores.append((score, f"[{index}] {text}"))
    return sorted(scores, key=lambda item: item[0], reverse=True)


def main():
    parser = parser_for(__doc__)
    parser.add_argument("question", nargs="?", default="カメラの返却期限はいつ？")
    parser.add_argument("--limit", type=int, default=1)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit は1以上を指定してください")
    hits = search(args.question, GUIDE.read_text(encoding="utf-8").splitlines())
    if not hits:
        print("一致する資料がありません。")
        return
    context = "\n".join(text for _, text in hits[: args.limit])
    print("検索結果", context)
    result = chat(
        [
            {
                "role": "system",
                "content": "資料だけを使い、出典番号を添えて答えてください。記載がなければ不明と答えてください。",
            },
            {"role": "user", "content": f"資料\n{context}\n質問\n{args.question}"},
        ],
        args,
    )
    if result:
        print(result[0]["content"])


if __name__ == "__main__":
    main()

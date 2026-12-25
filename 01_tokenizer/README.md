# 01 日本語の文字数とトークン数を比べる

```sh
uv run --locked python 01_tokenizer/src/tokenize_chat.py
uv run --locked python 01_tokenizer/src/tokenize_chat.py "東京 Tokyo 東京" --offline
```

[tokenize_chat.py](src/tokenize_chat.py) は初回に [公式リポジトリ](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main/tokenizer-compat) の `config.json` と `tokenizer-compat/` だけを取得します。取得元のコミットは固定しています。2回目は `--offline` でキャッシュを利用できます。

既定の「東京の空は青い。」は8文字で7トークンです。本文の ID 列を復元した結果と元の文を比較してください。次に会話用の制御トークンやシステムメッセージが加わった入力を読み、off と high で末尾の違いを探します。表示するのは生成開始前の入力です。

**実験**　空白や改行を加え、文字数とトークン数が同じだけ増えるか確認しましょう。互換版と公式の参照実装では、制御文字列などの扱いによって ID が異なる場合があります。

# 04 履歴を渡して会話する

```sh
uv run --locked python 04_chat/src/chat.py --preview
uv run --locked python 04_chat/src/chat.py "私は青が好きです。覚えてください。" --interactive
uv run --locked python 04_chat/src/chat.py "月までの距離を光は何秒で進む？" --effort low
```

1行目で送信内容を確認し、2行目以降は [推論サーバー](../README.md) を用意して実行します。[chat.py](src/chat.py) は質問と回答を履歴に追加し、次のリクエストで送り直します。履歴はメモリ内だけにあり、空行で対話を終了すると消えます。

**実験**　2行目の続きで「私が好きな色は？」と入力し、新しく起動した場合の回答と比較します。サーバーが usage を返す場合、会話を重ねて prompt_tokens がどう変わるかも確認しましょう。

[共通クライアント](../src/qwen4_demo/chat.py) は比較しやすいように temperature を 0 に設定しています。`--effort` は off、low、high、xhigh から選べます。回答が途中で切れる場合は `--max-tokens 2048` を試します。長い対話ではサーバーの文脈長にも注意してください。

Qwen4 のテンプレートでは、`reasoning_effort` と `enable_thinking` が矛盾すると `Conflicting thinking settings` エラーになります。04〜08 の共通クライアントは、既定の `off` では `enable_thinking: false`、それ以外では `true` を明示します。`--preview` で両方の値を確認できます。

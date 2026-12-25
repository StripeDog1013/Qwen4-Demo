# 07 図形の色と位置を読み取る

```sh
uv run --locked python 07_vision/src/describe.py --preview
uv run --locked python 07_vision/src/describe.py
uv run --locked python 07_vision/src/describe.py --question "円の右に何がありますか？"
```

[describe.py](src/describe.py) は白い背景に、左に赤い円、右に青い正方形を描きます。PNG を Base64 に変換し、画像と質問を1件のメッセージにまとめます。プレビューは画像データも表示します。実際の回答には [画像対応の推論サーバー](../README.md) が必要です。

**実験**　2行目の回答で色、形、位置がそれぞれ正しいかを判定します。3行目では、正方形を円との相対位置から特定できるか確認しましょう。

手元の画像は `--image ./sample.jpg` で指定します。縦横比を保ち、長辺を最大1024ピクセルに縮小します。設定した接続先に画像が送信されるため、共有できる画像を使用してください。

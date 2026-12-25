# 08 モデルから在庫照会を呼び出す

```sh
uv run --locked python 08_tool_calling/src/tool_chat.py --preview
uv run --locked python 08_tool_calling/src/tool_chat.py
uv run --locked python 08_tool_calling/src/tool_chat.py "三脚を5本借りられますか？"
```

[tool_chat.py](src/tool_chat.py) にカメラ3台、三脚5本の在庫表があります。プレビューでは最初にモデルに渡す関数の定義を確認できます。2行目以降はツール呼び出しに対応した [推論サーバー](../README.md) が必要です。

1. 質問と `lookup_stock` の引数の定義を送ります。在庫数はまだ渡しません。
2. モデルが返す関数名と JSON 引数を Python 側で検証します。未知の関数や品名、余分な引数、複数の呼び出しは拒否します。
3. 在庫表を引き、元の呼び出し ID を付けて結果を返します。2回目のリクエストには関数定義を付けず、最終回答を求めます。

**実験**　既定の質問はカメラ4台の貸し出しです。「1台不足」と回答できるか、表示された在庫と照合します。次に在庫表のカメラを4台に変更し、同じ質問で回答が変わるか確認します。在庫数は照会するだけで、予約や更新は行いません。

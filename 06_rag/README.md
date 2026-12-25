# 06 検索結果を根拠に回答する

```sh
uv run --locked python 06_rag/src/ask.py --preview
uv run --locked python 06_rag/src/ask.py "工作室の利用料金は？" --limit 2
uv run --locked python 06_rag/src/ask.py "駐車場" --preview
```

[ask.py](src/ask.py) は [架空の施設案内](data/guide.txt) を1行1資料として扱い、質問と共通する連続2文字の種類を数えます。既定の質問では「カメ」「メラ」「返却」などを含む2行目が最上位です。検索した資料を質問と一緒に [推論サーバー](../README.md) に送り、回答に出典番号を付けさせます。

**実験**　「駐車場」のように一致がない場合は推論を行いません。「青空工房の駐車場は？」に変えると施設名で一致します。検索に成功しても、資料に答えがあるとは限りません。モデルが不明と答えられるか、出典の行を確認しましょう。

# 05 推論設定と正答数を比較する

```sh
uv run --locked python 05_evaluation/src/evaluate.py --preview
uv run --locked python 05_evaluation/src/evaluate.py
uv run --locked python 05_evaluation/src/evaluate.py --efforts low high --max-tokens 4096 --output 05_evaluation/outputs/high.jsonl
```

[推論サーバー](../README.md) を使い、[evaluate.py](src/evaluate.py) の3問を既定では off と low の計6回送ります。各問題は独立した会話です。結果は `05_evaluation/outputs/results.jsonl` に上書きします。プレビューは通信も保存もしません。

| 項目 | 読み方 |
| --- | --- |
| expected / answer / correct | 前後の空白を除いた回答と正解の完全一致。「47個」は「47」と不一致 |
| tokens | サーバーが返した completion_tokens。値がなければ null |
| seconds | 通信を含む1問の経過秒数 |

**実験**　不正解を計算ミスと書式違反に分類します。生成トークン数と所要時間も比較してください。初回の読み込みやキャッシュが影響するため、順序を逆にして再測定しましょう。3問の結果だけでモデル全体の性能を判断することはできません。

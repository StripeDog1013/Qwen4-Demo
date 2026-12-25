# 02 Qwen4 の層と専門家を観察する

```sh
uv run --locked python 02_architecture/src/inspect_model.py --top-k 1
uv run --locked python 02_architecture/src/inspect_model.py --top-k 4
```

[小型モデルの定義](../src/qwen4_demo/tiny.py) と [観察用スクリプト](src/inspect_model.py) を並べて読みます。Transformer の各層で、過去の情報を読む処理と専門家を選ぶ処理に注目します。

| 構成 | [公開モデルの設定](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) | この実験 |
| --- | ---: | ---: |
| テキストの層数 | 40 | 4 |
| 隠れ状態の次元 | 2048 | 32 |
| 選択対象の専門家数 | 256 | 4 |
| トークンごとの選択数 | 8 | 2（既定） |

- 第1〜3層の Gated DeltaNet は読み取った情報を状態に蓄積します。
- 第2層には PLE もあり、隣り合うトークンの組み合わせを埋め込み表で参照します。
- 第4層の Qwen Sparse Attention（QSA）は、トークンをまとめたブロックの重要度に基づき参照先を絞ります。表示名は `indexed_attention` です。
- 各層の MoE ルーターはトークンごとに上位 k 個の専門家を選びます。共有の専門家は表示する回数に含みません。

**実験**　入力は14トークンです。各層の選択回数を足すと 14 × k になります。k=4 では全専門家が14回ずつ選ばれます。k を変えてもパラメータ数が変わらない理由を考えてみてください。ランダム初期化のため、回数から専門分野は判断できません。

# 00 実行環境を確認する

[セットアップ](../README.md) を済ませ、ルートで実行します。

```sh
uv run --locked python 00_env_check/src/env_check.py
uv run --locked python 00_env_check/src/env_check.py --device cpu
```

[env_check.py](src/env_check.py) は全要素が1の 2×2 行列 X を作り、X @ X の全要素の和を微分します。X は積の両辺に現れるので、勾配の各要素は 2 + 2 = 4 です。この値まで確認できると `tensor OK` と表示します。

自動選択の優先順は CUDA → MPS → CPU です。Mac で GPU を必ず使いたいときは `--device mps`、CUDA 版を同期済みなら `uv run --no-sync python 00_env_check/src/env_check.py --device cuda` で確認します。明示したデバイスが利用できないときは終了します。

CUDA build が None なら CPU 版など CUDA を含まない PyTorch が入っています。Ubuntu では [CUDA 用の同期手順](../README.md) を確認してください。Mac では MPS available を確認します。

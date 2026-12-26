# 00 実行環境を確認する

[セットアップ](../README.md) を済ませ、ルートで実行します。以下は Mac と CPU 版用です。Windows・Ubuntu で CUDA 版を同期済みなら、下の CUDA 用コマンドを使ってください。

```sh
uv run --locked python 00_env_check/src/env_check.py
uv run --locked python 00_env_check/src/env_check.py --device cpu
```

[env_check.py](src/env_check.py) は全要素が1の 2×2 行列 X を作り、X @ X の全要素の和を微分します。X は積の両辺に現れるので、勾配の各要素は 2 + 2 = 4 です。この値まで確認できると `tensor OK` と表示します。

自動選択の優先順は CUDA → MPS → CPU です。Mac で GPU を必ず使いたいときは `--device mps`、CUDA 版を同期済みなら `uv run --no-sync python 00_env_check/src/env_check.py --device cuda` で確認します。明示したデバイスが利用できないときは終了します。

## Windows・Ubuntu（WSL 2 を含む）で CUDA を確認する

```powershell
nvidia-smi
uv run --no-sync python 00_env_check/src/env_check.py --list-gpus
uv run --no-sync python 00_env_check/src/env_check.py --device cuda
```

GPU が複数ある場合は `--list-gpus` に表示された番号で実行先を選べます。たとえば2枚目を確認するには次を実行します。

```sh
uv run --no-sync python 00_env_check/src/env_check.py --device cuda:1
```

出力には実際に計算した GPU の番号、機種名、メモリ容量が表示されます。02・03 でも同じオプションを使えます。

| 表示 | 確認すること |
| --- | --- |
| `CUDA build None` | CUDA を含まない PyTorch が入っています。[ルートの手順](../README.md) で `cu126` か `cu130` を同期し直します。 |
| `CUDA build 12.6` または `13.0` で `CUDA available False` | NVIDIA ドライバーが GPU を認識しているか、選択した CUDA 版に対応するか確認します。 |
| `no kernel image is available` | 表示された GPU 名と計算能力（`sm_...`）を確認し、対応する PyTorch 版を選び直します。 |
| `CUDA tensor OK` や `CUDA:1 tensor OK` | 選択した GPU 上で行列積と逆伝播が完了しています。 |

Mac では `MPS available` を確認します。

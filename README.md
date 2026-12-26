# Qwen4-Demo

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) を題材に、文章がトークンになり、モデルが次のトークンを予測し、その予測がアプリで使われるまでを追う日本語の実験集です。

**Mac・Ubuntu・Windows のいずれでも、00 → 02 → 03 の順がおすすめです。** 依存パッケージを入れた後はオフラインで実行できます。02・03では Transformers の Qwen4 MoE 実装を4層に縮小し、ランダムな重みから始めます。公開済みの学習済みモデルで回答を生成するのは04以降です。

## まず動かす

[uv](https://docs.astral.sh/uv/getting-started/installation/) を用意し、リポジトリのルートで実行します。Python 3.12 と全章共通の環境を uv が用意します。

### Apple Silicon Mac / Ubuntu・Windows x64 の CPU

```sh
uv sync --locked
uv run --locked python 00_env_check/src/env_check.py
uv run --locked python 02_architecture/src/inspect_model.py
uv run --locked python 03_training/src/train.py
```

Mac は MPS が利用できる場合に自動選択します。00 で `MPS tensor OK` または `CPU tensor OK`、02 で4層の選択回数、03 で「空の色は → 青」などの予測を確認します。02・03 で高速化用のカーネルがないと表示されても、PyTorch の標準実装で続行できます。

### Windows x64 / Ubuntu x86_64（WSL 2 を含む）で NVIDIA GPU を使う

Windows と WSL で同じフォルダーを開く場合は、WSL のシェルを開くたびに **最初の uv コマンドより前に** 次を実行します。Windows の `.venv` を維持したまま、WSL 専用の仮想環境を使えます。初回は各環境で下の同期コマンドを実行してください。

```sh
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/qwen4-demo"
```

Windows は WSL を使わず PowerShell で実行できます。まず `nvidia-smi` で GPU 名とドライバーを確認します。以下の [PyTorch 2.12 の CUDA 版](https://dev-discuss.pytorch.org/t/introducing-cuda-13-2-and-deprecating-cuda-12-8-release-2-12/3337) から環境に合うものを **1つだけ** 選びます。

| GPU とドライバー | 同期コマンド |
| --- | --- |
| CUDA 13.0 対応環境（GeForce RTX 50 シリーズなど） | `uv sync --locked --no-group cpu --group cu130` |
| CUDA 12.6 対応環境（従来の GPU など） | `uv sync --locked --no-group cpu --group cu126` |

同期後、以下のコマンドは PowerShell と Ubuntu で共通です。Windows で日本語をファイルにリダイレクトする場合は、先に PowerShell で `$env:PYTHONUTF8 = "1"` を設定してください。

```powershell
uv run --no-sync python 00_env_check/src/env_check.py --list-gpus
uv run --no-sync python 00_env_check/src/env_check.py --device cuda:0
uv run --no-sync python 02_architecture/src/inspect_model.py --device cuda:0
uv run --no-sync python 03_training/src/train.py --device cuda:0
```

00・02・03 は `--device cuda:N` で GPU を1枚選べます。たとえば `--list-gpus` で `cuda:0` が RTX 4070 Ti、`cuda:1` が RTX 4000 Ada と表示されたら、後者には `--device cuda:1` を指定します。番号は環境ごとに確認してください。`--device cuda` は従来どおり既定の CUDA GPU を使います。

00 で GPU 名と `CUDA:0 tensor OK` を確認します。失敗したら [環境確認の手順](00_env_check/README.md) を参照してください。**CUDA 環境のまま各章を実行するときは、以降の `uv run --locked` を `uv run --no-sync` に置き換えてください。** 通常の `uv sync --locked` や `uv run --locked` は Windows・Ubuntu では CPU 版に戻ります。

## 教材一覧

各章の README には実行例と結果の見方があります。コマンドはすべてリポジトリのルートから実行します。

| 章 | 実験 | 必要なもの |
| --- | --- | --- |
| [00 環境確認](00_env_check/README.md) | 行列積と逆伝播で実行デバイスを確認 | 共通環境 |
| [01 トークナイザー](01_tokenizer/README.md) | 日本語の分割と会話テンプレートを比較 | 初回のみ設定と語彙をダウンロード |
| [02 モデル構造](02_architecture/README.md) | Gated DeltaNet、QSA、PLE と MoE の経路を観察 | 共通環境 |
| [03 学習](03_training/README.md) | 4文を使い、最後の1文字を予測 | 共通環境 |
| [04 チャット](04_chat/README.md) | 履歴を使う対話と推論設定 | テキスト推論 |
| [05 評価](05_evaluation/README.md) | 正答数・生成量・所要時間を JSONL で比較 | テキスト推論 |
| [06 RAG](06_rag/README.md) | 同梱の施設案内を検索して出典付きで回答 | テキスト推論 |
| [07 画像理解](07_vision/README.md) | 図形の色・位置を質問 | 画像対応の推論 |
| [08 ツール呼び出し](08_tool_calling/README.md) | 在庫照会を検証して結果をモデルに返す | 関数呼び出し対応の推論 |

04〜08 は **`--preview` を付けるとサーバーなしで実行** できます。送信予定の JSON を表示するだけで、回答は生成しません。

```sh
uv run --locked python 01_tokenizer/src/tokenize_chat.py
uv run --locked python 04_chat/src/chat.py --preview
uv run --locked python 06_rag/src/ask.py --preview
```

## 04〜08 で学習済み Qwen4 を使う

クライアントは OpenAI 互換の Chat Completions API を使います。既定の宛先は `http://127.0.0.1:8080/v1`、モデル名は `qwen4` です。以下のいずれかでサーバーを準備します。

### 手元で llama.cpp を起動する

[GGUF 配布ファイル](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/main) の Q4_K_M は分割ファイルの合計で約33 GB です。画像用の投影モデル、推論用のメモリやキャッシュも必要です。MoE で毎回使う専門家が一部でも、重み全体を保持するための容量は別に必要です。24 GB 前後の Mac ではまず小型実験か別マシンのサーバーを利用してください。

Qwen4 対応の [llama.cpp](https://github.com/ggml-org/llama.cpp) を用意します。Mac では Homebrew でインストールできます。

```sh
brew install llama.cpp
```

Ubuntu では別の作業ディレクトリでビルドできます。CUDA 版には nvcc を含む CUDA Toolkit も必要です。CPU だけで動かす場合は `-DGGML_CUDA=OFF` に変更します。

```sh
sudo apt-get install -y build-essential cmake git libcurl4-openssl-dev
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -S . -B build -DGGML_CUDA=ON
cmake --build build --config Release -j 4 --target llama-server
export PATH="$PWD/build/bin:$PATH"
```

### Mac・Ubuntu で 04〜08 のサーバーを起動する

サーバー用のターミナルでこのリポジトリのルートに戻り、[共通の起動スクリプト](scripts/start-qwen4.sh) を実行します。初回は llama.cpp が Q4_K_M と画像用の mmproj（合計約33.5 GB）を取得します。すでに GGUF を保存している場合は、初回から下の `--model-dir` を指定すると再ダウンロードを避けられます。

```sh
./scripts/start-qwen4.sh
```

既定では llama.cpp が利用できる GPU（Mac では Metal、Ubuntu の NVIDIA GPU では CUDA）に合わせてモデルを配置します。PyTorch の CUDA グループとは独立です。GPU を指定する場合は `llama-server --list-devices` の名前を使います。

| 目的 | 起動例 |
| --- | --- |
| 2枚目の NVIDIA GPU のみ使う | `./scripts/start-qwen4.sh --device CUDA1` |
| CPU のみ使う | `./scripts/start-qwen4.sh --device none` |
| 保存済みの Q4_K_M 3分割ファイルと mmproj を使う | `./scripts/start-qwen4.sh --model-dir "$HOME/Models/Qwen4-35B-A3B-GGUF"` |
| PATH にない実行ファイルを使う | `./scripts/start-qwen4.sh --server-path "$HOME/llama.cpp/build/bin/llama-server"` |

オプションは組み合わせられます。WSL から Windows 版と同じモデルを使う場合は、`--model-dir "/mnt/c/Users/ユーザー名/Models/Qwen4-35B-A3B-GGUF"` のユーザー名を置き換えて指定します。

起動後は別のターミナルで [接続を試します](#接続を試す)。サーバーは `127.0.0.1:8080` で待ち受け、5分間リクエストがないとモデルを解放します。次のリクエストで再読み込みします。終了するには起動したターミナルで Ctrl+C を押します。

### Windows で 04〜08 のサーバーを起動する

セットアップ済みなら、リポジトリのルートで PowerShell を開き、[起動スクリプト](scripts/Start-Qwen4.ps1) を実行します。ローカルに保存した Qwen4 と画像用モデルを読み込みます。

```powershell
.\scripts\Start-Qwen4.ps1
```

既定では利用可能な GPU に合わせてモデルを配置し、残りをメインメモリに置きます。1枚に限定する例は `.\scripts\Start-Qwen4.ps1 -Device CUDA1` です。GPU 名は `llama-server.exe --list-devices` で確認できます。モデルの読み込みが終わったら、別の PowerShell で接続を試します。

```powershell
curl.exe -fsS http://127.0.0.1:8080/health
uv run --no-sync python 04_chat/src/chat.py "日本語で一言、自己紹介してください。"
uv run --no-sync python 07_vision/src/describe.py
```

サーバーは `127.0.0.1:8080` で待ち受けます。5分間リクエストがないとモデルを解放し、次のリクエスト時に再読み込みします。終了するにはサーバー側で Ctrl+C を押します。

#### Windows の初回セットアップ

1. [llama.cpp b13368](https://github.com/ggml-org/llama.cpp/releases/tag/b13368) の `llama-b13368-bin-win-cuda-13.5-x64.zip` と `cudart-llama-bin-win-cuda-13.5-x64.zip` を取得し、両方を `$env:LOCALAPPDATA\Programs\llama.cpp\b13368` に展開します。CUDA 13.5 に対応していない場合はドライバーに合わせて同じリリースの CUDA 12.4 版と対応 DLL を選びます。
2. 共通の Python 環境を同期した後、下記を実行します。[GGUF 配布元](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/main) から Q4_K_M の3分割ファイルと画像用の mmproj（合計約33.5 GB）を取得します。

```powershell
& "$env:LOCALAPPDATA\Programs\llama.cpp\b13368\llama-server.exe" --list-devices
.\.venv\Scripts\hf.exe download ggml-org/Qwen4-35B-A3B-GGUF --include "Qwen4-35B-A3B-Q4_K_M-*.gguf" --include "mmproj-Qwen4-35B-A3B-Q8_0.gguf" --local-dir "$HOME\Models\Qwen4-35B-A3B-GGUF"
```

保存先を変更した場合は、起動スクリプトの `-ServerPath` に `llama-server.exe` のパス、`-ModelDir` に GGUF が入ったフォルダーを指定します。

### llama-server を直接起動する場合

Windows でモデルを自動取得する場合は、`llama-server.exe` と対応する CUDA DLL を同じフォルダーに展開し、そこで次を実行します。上の手順で取得済みの場合は、二重ダウンロードを避けるため起動スクリプトを使ってください。

```powershell
.\llama-server.exe --list-devices
.\llama-server.exe -hf ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M --alias qwen4 --host 127.0.0.1 --port 8080 --cors-origins localhost --jinja -c 8192 -ngl auto
```

04〜08 の GPU は [llama-server の起動引数](https://github.com/ggml-org/llama.cpp/tree/master/tools/server) で選びます。`--list-devices` で使用したい GPU が `CUDA1` と表示されたら、起動コマンドに `--device CUDA1` を追加します。WSL では `llama-server --list-devices` で確認できます。

CPU のみなら `-ngl 0` を指定します。起動ログで Metal / CUDA への配置と、07 を使う場合は画像用の mmproj の読み込みを確認します。自動取得されない場合は配布ページの `mmproj-Qwen4-35B-A3B-Q8_0.gguf` を取得し、起動引数に `--mmproj ファイルのパス` を追加してください。

### 別のサーバーを使う

たとえば Ubuntu の GPU マシンで上のサーバーを起動し、Mac から SSH ポート転送で接続できます。`user@gpu-host` は接続先に変更し、このターミナルは開いたままにします。

```sh
ssh -N -L 8080:127.0.0.1:8080 user@gpu-host
```

別の OpenAI 互換環境に合わせる場合は環境変数 `QWEN_BASE_URL`（末尾に `/v1` を含める）、`QWEN_MODEL`、必要に応じて `QWEN_API_KEY` を設定します。質問・資料・画像はその宛先に送信されます。モデル名、画像やツールの対応状況、`chat_template_kwargs.reasoning_effort` の扱いはサーバーごとに確認してください。

### 接続を試す

別のターミナルでリポジトリのルートに移動します。既定のローカル接続なら次でモデル名と回答を確認できます。Windows PowerShell では `curl` を `curl.exe` に置き換えます。

```sh
curl -fsS http://127.0.0.1:8080/v1/models
uv run --locked python 04_chat/src/chat.py "日本語で一言、自己紹介してください。"
```

## テストと実装

```sh
uv run --locked python -m unittest discover -s tests -v
```

CUDA 版を同期済みなら `uv run --no-sync python -m unittest discover -s tests -v` でテストします。GPU を認識すると CPU と模擬 HTTP 応答のテストに加えて、CUDA 上で 00・02・03 を実行し、学習で損失が下がることを確認します。GPU を認識しない場合は CUDA テストだけがスキップされます。

[GitHub Actions](.github/workflows/tests.yml) には macOS・Ubuntu・Windows の CPU テストと、Ubuntu・Windows の CUDA 版2種類の依存解決チェックを設定しています。Apple Silicon の CPU・MPS で 00・02・03、同じ Mac で 01 の取得と再利用を確認しました。04 はローカルの llama.cpp で Qwen4 の4段階の推論設定のテンプレート展開と、既定の off での回答生成を確認しました。Windows・Ubuntu 向けは uv の dry-run で CPU・CUDA 12.6・13.0 の選択を確認しました。

Windows 11 と WSL 2（Ubuntu 24.04）では CUDA 12.6 版の PyTorch で RTX 4070 Ti と RTX 4000 Ada を切り替え、両方の GPU で 00・02・03 の動作を確認しました。

Windows 11 では llama.cpp b13368（CUDA 13.5 版）で両 GPU を使い、Qwen4-35B-A3B Q4_K_M と画像用 mmproj を読み込んで 04〜08 を実行しました。05 は `off` で2問、`low` で3問正解し、07 では左右の図形と色、08 ではカメラ3台の在庫照会を確認しました。

共通処理は [デバイス選択](src/qwen4_demo/device.py)、[小型モデルの構成](src/qwen4_demo/tiny.py)、[推論リクエスト](src/qwen4_demo/chat.py) に分けています。章立てと環境管理は [hf-learning](https://github.com/StripeDog1013/hf-learning) と [pointcloud-llm-learning](https://github.com/StripeDog1013/pointcloud-llm-learning) を参考にしました。

モデルの詳細は [Qwen4 MoE の実装資料](https://huggingface.co/docs/transformers/model_doc/qwen4_moe)、[アーキテクチャ解説](https://huggingface.co/blog/qwen4)、[llama.cpp のサーバー設定](https://github.com/ggml-org/llama.cpp/tree/master/tools/server) を参照してください。

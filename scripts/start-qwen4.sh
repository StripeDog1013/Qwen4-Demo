#!/bin/sh
set -eu

usage() {
    cat <<'EOF'
使い方: ./scripts/start-qwen4.sh [オプション]
  --device 名前       llama-server --list-devices の名前（例: CUDA1、CPU のみは none）
  --model-dir パス    Q4_K_M の分割ファイルと mmproj があるディレクトリ
  --server-path パス  llama-server の実行ファイル（既定は PATH から検索）
  -h, --help          このヘルプを表示
EOF
}

server=llama-server
device=
model_dir=
while [ "$#" -gt 0 ]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --device|--server-path|--model-dir)
            case "${2-}" in
                ''|--*) printf '%s に値を指定してください。\n' "$1" >&2; exit 2 ;;
            esac
            case "$1" in
                --device) device=$2 ;;
                --server-path) server=$2 ;;
                --model-dir) model_dir=$2 ;;
            esac
            shift 2 ;;
        *) usage >&2; exit 2 ;;
    esac
done

if ! command -v "$server" >/dev/null 2>&1; then
    printf '%s が見つかりません。README.md のセットアップ手順を確認してください。\n' "$server" >&2
    exit 1
fi

set -- --alias qwen4 --host 127.0.0.1 --port 8080 --cors-origins localhost \
    --jinja --ctx-size 8192 --parallel 1 --sleep-idle-seconds 300
if [ -n "$model_dir" ]; then
    prefix=$model_dir/Qwen4-35B-A3B-Q4_K_M
    projector=$model_dir/mmproj-Qwen4-35B-A3B-Q8_0.gguf
    for file in "$prefix"-00001-of-00003.gguf "$prefix"-00002-of-00003.gguf \
        "$prefix"-00003-of-00003.gguf "$projector"; do
        if [ ! -f "$file" ] || [ ! -r "$file" ]; then
            printf 'ファイルを読み込めません: %s\n' "$file" >&2
            exit 1
        fi
    done
    set -- "$@" --model "$prefix"-00001-of-00003.gguf --mmproj "$projector"
else
    set -- "$@" -hf ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M
fi

case "$device" in
    '') set -- "$@" --gpu-layers auto ;;
    none) set -- "$@" --device none --gpu-layers 0 --no-mmproj-offload ;;
    *) set -- "$@" --device "$device" --gpu-layers auto ;;
esac

exec "$server" "$@"

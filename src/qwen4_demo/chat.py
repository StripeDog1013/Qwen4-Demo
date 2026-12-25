"""Qwen4 の Chat Completions リクエストと共通オプション。"""

import argparse
import json
import os

import httpx

EFFORTS = ("off", "low", "high", "xhigh")


def parser_for(description: str):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--preview", action="store_true", help="通信せずリクエストを表示"
    )
    parser.add_argument("--max-tokens", type=int, default=1024)
    return parser


def chat(messages, args, *, effort="off", tools=None):
    """成功時は (assistant メッセージ, 使用量) を返す。"""
    if args.max_tokens < 1:
        raise SystemExit("--max-tokens は1以上を指定してください")
    payload = {
        "model": os.getenv("QWEN_MODEL", "qwen4"),
        "messages": messages.copy(),
        "max_tokens": args.max_tokens,
        # llama.cpp が補う enable_thinking の既定値と Qwen4 の off が衝突するのを防ぐ。
        "chat_template_kwargs": {
            "reasoning_effort": effort,
            "enable_thinking": effort != "off",
        },
        "temperature": 0,
        "stream": False,
    }
    if tools:
        payload["tools"] = tools
    if args.preview:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return None

    base = os.getenv("QWEN_BASE_URL", "http://127.0.0.1:8080/v1")
    key = os.getenv("QWEN_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        response = httpx.post(
            base.rstrip("/") + "/chat/completions",
            json=payload,
            headers=headers,
            timeout=300,
        )
        response.raise_for_status()
        body = response.json()
        choice = body["choices"][0]
        if choice.get("finish_reason") == "length":
            raise SystemExit(
                "生成が途中で終了しました。--max-tokens やサーバーの -c を増やしてください。"
            )
        message = choice["message"]
        if message.get("tool_calls") and not tools:
            raise SystemExit("想定外のツール呼び出しです。")
        if not message.get("tool_calls") and not (message.get("content") or "").strip():
            raise SystemExit(
                "回答が空です。推論設定と生成トークンの上限を確認してください。"
            )
        return message, body.get("usage") or {}
    except httpx.HTTPStatusError as exc:
        raise SystemExit(
            f"推論サーバー HTTP {exc.response.status_code}: {exc.response.text[:400]}"
        ) from None
    except httpx.RequestError as exc:
        raise SystemExit(
            f"推論サーバーへの通信に失敗しました。README の起動手順と QWEN_BASE_URL を確認してください。{exc}"
        ) from None
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        raise SystemExit("Chat Completions の応答形式を確認してください。") from None

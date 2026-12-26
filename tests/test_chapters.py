"""全章を学習済み重みやサーバーなしで検証する。"""

import argparse
import base64
import io
import json
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import httpx
import torch
from PIL import Image

from qwen4_demo.device import parse_device

ROOT = Path(__file__).resolve().parents[1]


def run_chapter(number, *args):
    (script,) = ROOT.glob(f"{number:02}_*/src/*.py")
    output = io.StringIO()
    with patch.object(sys, "argv", [str(script), *args]), redirect_stdout(output):
        runpy.run_path(str(script), run_name="__main__")
    return output.getvalue()


def response(content="", *, calls=None, finish="stop"):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return httpx.Response(
        200,
        request=httpx.Request("POST", "http://test/v1/chat/completions"),
        json={
            "choices": [{"message": message, "finish_reason": finish}],
            "usage": {"completion_tokens": 10},
        },
    )


class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("torch.cuda.is_available", return_value=True))
        self.enterContext(patch("torch.cuda.device_count", return_value=2))

    def test_list_gpus(self):
        output = io.StringIO()
        with (
            patch.object(sys, "argv", ["demo", "--list-gpus"]),
            patch("torch.cuda.get_device_name", side_effect=["GPU A", "GPU B"]),
            redirect_stdout(output),
            self.assertRaises(SystemExit) as exit_code,
        ):
            parse_device(argparse.ArgumentParser())
        self.assertEqual(exit_code.exception.code, 0)
        self.assertIn("cuda:0  GPU A", output.getvalue())
        self.assertIn("cuda:1  GPU B", output.getvalue())

    def test_cuda_index(self):
        with patch.object(sys, "argv", ["demo", "--device", "cuda:1"]):
            self.assertEqual(parse_device(argparse.ArgumentParser()).device, "cuda:1")

    def test_invalid_cuda_index(self):
        for device in ("cuda:2", "cuda:-1", "cuda:x"):
            with self.subTest(device=device):
                with (
                    patch.object(sys, "argv", ["demo", "--device", device]),
                    redirect_stderr(io.StringIO()) as error,
                    self.assertRaises(SystemExit) as exit_code,
                ):
                    parse_device(argparse.ArgumentParser())
                self.assertEqual(exit_code.exception.code, 2)
                self.assertIn("--list-gpus", error.getvalue())


class LocalTests(unittest.TestCase):
    def test_cpu(self):
        self.assertIn("CPU tensor OK", run_chapter(0, "--device", "cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU が必要です")
    def test_cuda(self):
        self.assertIn("CUDA tensor OK", run_chapter(0, "--device", "cuda"))
        self.assertIn("device cuda", run_chapter(2, "--device", "cuda"))
        self.check_training("cuda")

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "CUDA GPU が2枚必要です")
    def test_second_gpu(self):
        out = run_chapter(0, "--device", "cuda:1")
        self.assertIn(f"cuda:1  {torch.cuda.get_device_name(1)}", out)
        self.assertIn("CUDA:1 tensor OK", out)
        self.assertIn("device cuda:1", run_chapter(2, "--device", "cuda:1"))
        self.check_training("cuda:1")

    def test_tokenizer_download_scope(self):
        with (
            patch(
                "huggingface_hub.snapshot_download", side_effect=FileNotFoundError
            ) as download,
            self.assertRaises(FileNotFoundError),
        ):
            run_chapter(1, "--offline")
        self.assertTrue(download.call_args.kwargs["local_files_only"])
        self.assertEqual(
            download.call_args.kwargs["allow_patterns"],
            ["config.json", "tokenizer-compat/*"],
        )

    def test_routing(self):
        out = run_chapter(2, "--device", "cpu", "--top-k", "4")
        self.assertEqual(out.count("[14, 14, 14, 14]"), 4)
        self.assertEqual(out.count("linear_attention"), 3)
        self.assertIn("indexed_attention", out)
        self.assertIn("PLE", out)

    def test_loss_decreases(self):
        self.check_training("cpu")

    def check_training(self, device):
        out = run_chapter(3, "--device", device, "--steps", "10")
        self.assertIn(f"device {device}", out)
        losses = [
            float(line.split("=")[-1]) for line in out.splitlines() if "loss=" in line
        ]
        self.assertLess(losses[-1], losses[0])


@patch("qwen4_demo.chat.httpx.post")
class ChatTests(unittest.TestCase):
    def test_thinking_settings(self, post):
        post.return_value = response("回答")
        for effort in ("off", "low", "high", "xhigh"):
            with self.subTest(effort=effort):
                args = [] if effort == "off" else ["--effort", effort]
                run_chapter(4, *args)
                settings = post.call_args.kwargs["json"]["chat_template_kwargs"]
                self.assertEqual(settings["reasoning_effort"], effort)
                self.assertIs(settings["enable_thinking"], effort != "off")

    def test_previews(self, post):
        for chapter in range(4, 9):
            with self.subTest(chapter=chapter):
                self.assertIn('"messages"', run_chapter(chapter, "--preview"))
        post.assert_not_called()

    def test_history(self, post):
        post.side_effect = [response("1回目"), response("2回目")]
        with patch("builtins.input", side_effect=["続けて", ""]):
            run_chapter(4, "--interactive", "--effort", "low")
        body = post.call_args.kwargs["json"]
        self.assertEqual(body["chat_template_kwargs"]["reasoning_effort"], "low")
        self.assertEqual(
            body["messages"][-2], {"role": "assistant", "content": "1回目"}
        )

    def test_truncation(self, post):
        post.return_value = response(finish="length")
        with self.assertRaisesRegex(SystemExit, "max-tokens"):
            run_chapter(4)

    def test_evaluation(self, post):
        post.side_effect = [response(x) for x in ("391", "1000", "47個")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "日本語 データ" / "結果.jsonl"
            run_chapter(5, "--efforts", "off", "--output", str(path))
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(rows[2]["answer"], "47個")
            self.assertEqual([row["correct"] for row in rows], [True, True, False])
            self.assertEqual(rows[0]["tokens"], 10)

    def test_retrieval(self, post):
        post.return_value = response("翌日 [2]")
        self.assertIn("[2]", run_chapter(6))
        prompt = post.call_args.kwargs["json"]["messages"][-1]["content"]
        self.assertIn("貸出日の翌日", prompt)
        self.assertNotIn("開館時間", prompt)
        self.assertIn("一致する資料がありません", run_chapter(6, "XYZ"))
        self.assertEqual(post.call_count, 1)

    def test_vision(self, post):
        body = json.loads(run_chapter(7, "--preview"))
        url = body["messages"][0]["content"][0]["image_url"]["url"]
        with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as image:
            self.assertEqual(image.getpixel((128, 128)), (255, 0, 0))
            self.assertEqual(image.getpixel((384, 128)), (0, 0, 255))

    def test_tool_round_trip(self, post):
        call = {
            "id": "abc",
            "type": "function",
            "function": {"name": "lookup_stock", "arguments": '{"item":"カメラ"}'},
        }
        post.side_effect = [response(calls=[call]), response("1台足りません")]
        self.assertIn("1台足りません", run_chapter(8))
        body = post.call_args.kwargs["json"]
        self.assertNotIn("tools", body)
        result = body["messages"][-1]
        self.assertEqual(result["tool_call_id"], "abc")
        self.assertEqual(json.loads(result["content"])["count"], 3)

    def test_unknown_tool(self, post):
        post.return_value = response(
            calls=[{"id": "abc", "function": {"name": "unknown"}}]
        )
        with self.assertRaisesRegex(SystemExit, "拒否"):
            run_chapter(8)
        self.assertEqual(post.call_count, 1)

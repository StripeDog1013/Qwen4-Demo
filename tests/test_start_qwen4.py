"""Mac・Ubuntu の起動引数をモデルの取得なしで検証する。"""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "start-qwen4.sh"


@unittest.skipUnless(os.name == "posix", "Mac・Ubuntu 用のシェルスクリプト")
class LauncherTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.server = root / "mock server"
        self.server.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', encoding="utf-8")
        self.server.chmod(0o700)
        self.models = root / "モデル GGUF"
        self.models.mkdir()

    def launch(self, *args, check=True):
        return subprocess.run(
            [SCRIPT, "--server-path", self.server, *args],
            capture_output=True, text=True, check=check,
        )

    def test_defaults(self):
        args = self.launch().stdout.splitlines()
        for flag, value in (
            ("-hf", "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M"),
            ("--host", "127.0.0.1"),
            ("--port", "8080"),
            ("--alias", "qwen4"),
            ("--gpu-layers", "auto"),
        ):
            self.assertEqual(args[args.index(flag) + 1], value)

    def test_local_files_and_device(self):
        shards = [
            self.models / f"Qwen4-35B-A3B-Q4_K_M-{n:05}-of-00003.gguf"
            for n in range(1, 4)
        ]
        projector = self.models / "mmproj-Qwen4-35B-A3B-Q8_0.gguf"
        for file in shards:
            file.touch()
        options = ("--device", "CUDA1", "--model-dir", self.models)
        missing = self.launch(*options, check=False)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn(projector.name, missing.stderr)
        projector.touch()
        args = self.launch(*options).stdout.splitlines()
        self.assertNotIn("-hf", args)
        self.assertEqual(args[args.index("--model") + 1], str(shards[0]))
        self.assertEqual(args[args.index("--mmproj") + 1], str(projector))
        self.assertEqual(args[args.index("--device") + 1], "CUDA1")

    def test_cpu(self):
        args = self.launch("--device", "none").stdout.splitlines()
        self.assertEqual(args[args.index("--gpu-layers") + 1], "0")
        self.assertIn("--no-mmproj-offload", args)

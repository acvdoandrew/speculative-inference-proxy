from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from experiments import run_corpus


class RunCorpusTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.prompts = self.root / "prompts.jsonl"
        self.prompts.write_text(
            json.dumps(
                {
                    "id": "prompt-1",
                    "category": "short",
                    "prompt": "Say hello.",
                    "max_tokens": 32,
                    "future_field": True,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        self.bench = self.root / "spec-proxy-bench"
        self.bench.write_text("fixture", encoding="utf-8")
        self.output = self.root / "results" / "raw-samples.jsonl"
        self.config = run_corpus.RunConfig(
            prompts=self.prompts,
            bench=self.bench,
            url="http://127.0.0.1:3000",
            model="fixture-model",
            requests=1,
            warmup=0,
            max_tokens=64,
            seed=42,
            run_id="fixture-run",
            output=self.output,
        )

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def write_fixture_output(self, command: list[str]) -> None:
        output = Path(command[command.index("--jsonl") + 1])
        records = []
        for order, mode in enumerate(("baseline", "speculative")):
            records.append(
                {
                    "schema_version": 1,
                    "run_id": "fixture-run",
                    "seed": 42,
                    "sequence": 0,
                    "prompt_id": "prompt-1",
                    "category": "short",
                    "round": 0,
                    "order": order,
                    "mode": mode,
                    "status": "success",
                }
            )
        output.write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )

    def test_validates_the_complete_corpus(self) -> None:
        records = run_corpus.validate_prompt_corpus(self.prompts)
        self.assertEqual(len(records), 1)

        self.prompts.write_text(
            '{"id":"same","category":"short","prompt":"one"}\n'
            '{"id":"same","category":"short","prompt":"two"}\n',
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "duplicate id"):
            run_corpus.validate_prompt_corpus(self.prompts)

    def test_rejects_invalid_optional_max_tokens(self) -> None:
        self.prompts.write_text(
            '{"id":"one","category":"short","prompt":"hello","max_tokens":false}\n',
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "positive integer"):
            run_corpus.validate_prompt_corpus(self.prompts)

    def test_delegates_to_rust_without_putting_the_api_key_in_arguments(self) -> None:
        observed: dict[str, object] = {}

        def fake_runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
            observed["command"] = command
            observed["env"] = kwargs["env"]
            self.write_fixture_output(command)
            return subprocess.CompletedProcess(command, 0)

        with mock.patch.dict(os.environ, {"BENCH_API_KEY": "do-not-print"}):
            return_code = run_corpus.run_corpus(self.config, runner=fake_runner)

        self.assertEqual(return_code, 0)
        self.assertTrue(self.output.is_file())
        command = observed["command"]
        self.assertIsInstance(command, list)
        self.assertNotIn("do-not-print", command)
        self.assertEqual(observed["env"]["BENCH_API_KEY"], "do-not-print")
        self.assertIn("--jsonl", command)

    def test_preserves_valid_records_when_the_subprocess_reports_failure(self) -> None:
        def failing_runner(
            command: list[str], **_kwargs: object
        ) -> subprocess.CompletedProcess[bytes]:
            self.write_fixture_output(command)
            return subprocess.CompletedProcess(command, 7)

        return_code = run_corpus.run_corpus(self.config, runner=failing_runner)
        self.assertEqual(return_code, 7)
        self.assertTrue(self.output.is_file())
        self.assertEqual(len(self.output.read_text(encoding="utf-8").splitlines()), 2)

    def test_success_without_raw_records_is_an_error(self) -> None:
        def empty_runner(
            command: list[str], **_kwargs: object
        ) -> subprocess.CompletedProcess[bytes]:
            return subprocess.CompletedProcess(command, 0)

        with self.assertRaisesRegex(ValueError, "without a complete valid raw output"):
            run_corpus.run_corpus(self.config, runner=empty_runner)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from experiments import analyze


def record(
    sequence: int,
    mode: str,
    first_output_ms: float | None,
    *,
    category: str = "short",
    status: str = "success",
    completion_tokens: int | None = 32,
) -> analyze.Record:
    return analyze.Record(
        run_id="fixture-run",
        seed=42,
        sequence=sequence,
        prompt_id=f"prompt-{sequence}",
        category=category,
        round=0,
        order=0 if mode == "baseline" else 1,
        mode=mode,
        status=status,
        error_kind="upstream_reset" if status != "success" else None,
        http_status=200,
        requested_max_tokens=64,
        time_to_headers_ms=1.0 if status == "success" else None,
        time_to_first_byte_ms=2.0 if status == "success" else None,
        time_to_first_output_delta_ms=first_output_ms,
        total_ms=(first_output_ms or 10.0) + 100.0,
        completion_tokens=completion_tokens,
        output_chars=100 if status == "success" else 12,
    )


class AnalyzeTests(unittest.TestCase):
    def fixture_records(self, *, with_usage: bool = True) -> list[analyze.Record]:
        tokens = 32 if with_usage else None
        return [
            record(0, "baseline", 100.0, completion_tokens=tokens),
            record(0, "speculative", 80.0, completion_tokens=tokens),
            record(1, "baseline", 120.0, completion_tokens=tokens),
            record(1, "speculative", 90.0, completion_tokens=tokens),
            record(2, "baseline", 100.0, category="code", completion_tokens=tokens),
            record(2, "speculative", 130.0, category="code", completion_tokens=tokens),
            record(3, "baseline", 110.0, category="code", completion_tokens=tokens),
            record(3, "speculative", 140.0, category="code", completion_tokens=tokens),
            record(4, "baseline", 105.0, category="code", completion_tokens=tokens),
            record(
                4,
                "speculative",
                95.0,
                category="code",
                status="stream_error",
                completion_tokens=None,
            ),
        ]

    def test_pairs_failures_and_bootstrap_are_deterministic(self) -> None:
        records = self.fixture_records()
        first = analyze.analyze(records, bootstrap_iterations=500, seed=7)
        repeated = analyze.analyze(records, bootstrap_iterations=500, seed=7)

        self.assertEqual(first["excluded_pairs"], 1)
        self.assertEqual(first["paired"]["pairs"], 4)
        self.assertEqual(
            first["paired"]["total_difference_median_bootstrap_95_ci"],
            repeated["paired"]["total_difference_median_bootstrap_95_ci"],
        )
        self.assertEqual(first["paired"]["total_wins"], 2)
        self.assertEqual(first["paired"]["total_losses"], 2)
        self.assertEqual(first["paired"]["completion_token_count_matches"], 4)
        self.assertEqual(first["paired"]["output_char_count_matches"], 4)
        speculative = first["modes"][1]
        self.assertEqual(speculative["failures"], 1)
        self.assertEqual(speculative["failure_counts"], {"stream_error": 1})
        conclusion, _ = analyze._conclusion(first)
        self.assertEqual(conclusion, "workload-dependent")

    def test_load_records_validates_success_metrics_and_uniqueness(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.jsonl"
            raw = {
                "schema_version": 1,
                "run_id": "run",
                "seed": 42,
                "sequence": 0,
                "prompt_id": "prompt",
                "category": "short",
                "round": 0,
                "order": 0,
                "mode": "baseline",
                "status": "success",
                "error_kind": None,
                "http_status": 200,
                "requested_max_tokens": 32,
                "time_to_headers_ms": 1.0,
                "time_to_first_byte_ms": 2.0,
                "time_to_first_output_delta_ms": 3.0,
                "total_ms": 4.0,
                "completion_tokens": 1,
                "output_chars": 2,
            }
            path.write_text(json.dumps(raw) + "\n", encoding="utf-8")
            loaded = analyze.load_records(path)
            self.assertEqual(loaded[0].time_to_first_output_delta_ms, 3.0)

            path.write_text(
                json.dumps(raw) + "\n" + json.dumps(raw) + "\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "duplicate mode"):
                analyze.load_records(path)

    def test_generates_supported_charts_and_full_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            manifest = {
                "schema_version": 1,
                "evidence_kind": "synthetic_fixture",
                "target_model": "fixture",
                "seed": 42,
                "commands": {"benchmark": "fixture command"},
                "limitations": ["Fixture data only."],
            }
            result = analyze.generate_artifacts(
                self.fixture_records(),
                manifest,
                output,
                bootstrap_iterations=200,
                seed=9,
            )

            self.assertEqual(result["paired"]["pairs"], 4)
            for name in (
                "report.md",
                "ttft-distribution.svg",
                "latency-by-output-length.svg",
                "crossover.svg",
            ):
                self.assertTrue((output / name).is_file(), name)
            report = (output / "report.md").read_text(encoding="utf-8")
            for heading in range(1, 16):
                self.assertIn(f"## {heading}.", report)
            self.assertIn("synthetic_fixture", report)
            self.assertIn("first non-empty generated-output SSE delta", report)

    def test_omits_output_length_chart_without_usage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            analyze.generate_artifacts(
                self.fixture_records(with_usage=False),
                {},
                output,
                bootstrap_iterations=50,
            )
            self.assertFalse((output / "latency-by-output-length.svg").exists())
            report = (output / "report.md").read_text(encoding="utf-8")
            self.assertIn("were omitted", report)


if __name__ == "__main__":
    unittest.main()
